"""
Baselines 2 and 3: published anomaly-detection methods, taken from the
anomalib library (pip install -r requirements-baselines.txt).

PatchCore (Roth et al., CVPR 2022)
    Trains on good crops only and has no training loop. A pretrained network
    turns every good crop into a grid of feature vectors, a representative
    tenth of them is kept as a "memory bank", and a new crop is scored by how
    far its features lie from the nearest ones in the bank. It is the usual
    strong reference for industrial anomaly detection.

DRAEM (Zavrtanik et al., ICCV 2021)
    Trains on good crops to which GENERIC anomalies are added: random blobs
    filled with unrelated textures (the DTD texture dataset, about 600 MB,
    downloaded once). One network repaints the crop without the anomaly and a
    second marks where the two differ. It is the closest published method to
    ours: same idea of training on made-up defects, but the defects know
    nothing about printing.

    python -m baselines.anomaly --method patchcore
    python -m baselines.anomaly --method draem

Only anomalib's network definitions are used. Data loading, training and
scoring are done here, so every method sees the same crops at the same
448 x 224 size and is scored by baselines.common.
"""
from __future__ import annotations

import argparse
import random
import time
import warnings

import cv2
import numpy as np
import torch

# anomalib asks torch.compiler.is_exporting(), which older PyTorch versions do
# not have. Nothing is being exported here, so the answer is always no.
if not hasattr(torch.compiler, "is_exporting"):
    torch.compiler.is_exporting = lambda: False

from baselines.common import evaluate_scorer, load_eval_data
from config import DATA_DIR, DEVICE, WEIGHTS_DIR, require_gpu
from inspector.dataset import crop_paths
from inspector.model import to_tensor

DTD_DIR = DATA_DIR / "dtd"


def _need_anomalib():
    try:
        import anomalib  # noqa: F401
    except ImportError:
        raise SystemExit("anomalib is not installed. Run:  pip install -r requirements-baselines.txt\n"
                         "Then run  python -m check_gpu  to make sure PyTorch still sees the GPU.")
    warnings.filterwarnings("ignore")


def plain_tensor(crop_bgr: np.ndarray) -> torch.Tensor:
    """uint8 BGR crop -> RGB float tensor in 0..1 (DRAEM uses no ImageNet normalisation)."""
    return torch.from_numpy(np.ascontiguousarray(crop_bgr[:, :, ::-1])).permute(2, 0, 1).float() / 255.0


def make_scorer(net, to_input, batch: int):
    @torch.no_grad()
    def scorer(images):
        scores, maps = [], []
        for i in range(0, len(images), batch):
            x = torch.stack([to_input(im) for im in images[i:i + batch]]).to(DEVICE)
            out = net(x)
            scores += out.pred_score.float().reshape(-1).cpu().tolist()
            maps += list(out.anomaly_map.float().reshape(len(x), x.shape[-2], x.shape[-1]).cpu().numpy())
        return np.array(scores), maps
    return scorer


# ------------------------------------------------------------------ PatchCore
def run_patchcore(seed: int, backbone: str, train_crops: int, coreset_ratio: float, pretrained: bool = True):
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    torch.manual_seed(seed)
    np.random.seed(seed)
    paths = crop_paths("train_ok", limit=train_crops, seed=seed)
    net = PatchcoreModel(layers=("layer2", "layer3"), backbone=backbone, pre_trained=pretrained).to(DEVICE)
    print(f"\n=== PatchCore | {backbone} | seed {seed} | memory bank from {len(paths)} good training crops | {DEVICE} ===")
    start = time.time()
    net.train()                                    # "training" = collecting the features of good crops
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            net(torch.stack([to_tensor(cv2.imread(str(p))) for p in paths[i:i + 16]]).to(DEVICE))
    print("  features collected; selecting the coreset (this is the slow step) ...")
    net.subsample_embedding(coreset_ratio)
    net.eval()
    print(f"  memory bank: {net.memory_bank.shape[0]:,} vectors of {net.memory_bank.shape[1]} values | built in {(time.time() - start) / 60:.1f} min")
    params = sum(p.numel() for p in net.feature_extractor.parameters()) / 1e6
    note = f"{backbone}, memory bank of {net.memory_bank.shape[0]:,} vectors from {len(paths)} good crops, no synthetic defects"
    return make_scorer(net, to_tensor, batch=8), note, params


# ------------------------------------------------------------------ DRAEM
def run_draem(seed: int, epochs: int, batch: int, samples_per_epoch: int, dtd_dir=DTD_DIR):
    from anomalib.data.utils import download_and_extract
    from anomalib.data.utils.generators.perlin import PerlinAnomalyGenerator
    from anomalib.models.image.draem.lightning_model import DTD_DOWNLOAD_INFO
    from anomalib.models.image.draem.loss import DraemLoss
    from anomalib.models.image.draem.torch_model import DraemModel
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not dtd_dir.is_dir():
        print(f"Downloading the DTD texture dataset to {dtd_dir} (about 600 MB, once) ...")
        download_and_extract(dtd_dir, DTD_DOWNLOAD_INFO)
    weights = WEIGHTS_DIR / f"draem_seed{seed}.pt"
    net = DraemModel().to(DEVICE)
    params = sum(p.numel() for p in net.parameters()) / 1e6
    note = f"generic synthetic anomalies (Perlin masks + DTD textures), {epochs} epochs x {samples_per_epoch} good crops"
    if epochs > 0:
        augmenter = PerlinAnomalyGenerator(anomaly_source_path=dtd_dir, blend_factor=(0.1, 1.0))
        loss_fn = DraemLoss()
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[int(epochs * 4 / 7), int(epochs * 6 / 7)], gamma=0.1)
        paths = crop_paths("train_ok")
        rng = np.random.default_rng(seed)
        steps = samples_per_epoch // batch
        use_amp = DEVICE == "cuda"
        scaler = torch.amp.GradScaler(enabled=use_amp)
        print(f"\n=== DRAEM | seed {seed} | {params:.1f}M parameters | {DEVICE} | {len(paths)} good training crops, "
              f"{steps * batch} samples per epoch ===")
        start = time.time()
        for epoch in range(1, epochs + 1):
            net.train()
            running = 0.0
            for step in range(steps):
                if epoch == 1 and step in (10, 50):        # an early sign of life and of the speed
                    per_step = (time.time() - start) / step
                    print(f"  {step} steps done, {per_step:.2f} s each: about {per_step * steps / 60:.1f} min per epoch, "
                          f"{per_step * steps * epochs / 60:.0f} min in all", flush=True)
                x = torch.stack([plain_tensor(cv2.imread(str(paths[int(j)]))) for j in rng.integers(len(paths), size=batch)]).to(DEVICE)
                with torch.no_grad():
                    corrupted, mask = augmenter(x)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE, enabled=use_amp):
                    reconstruction, prediction = net(corrupted)
                loss = loss_fn(x, reconstruction.float(), mask, prediction.float())
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running += loss.item()
            scheduler.step()
            print(f"  epoch {epoch:3d}/{epochs} | train loss {running / steps:.4f}")
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), weights)
        print(f"  done in {(time.time() - start) / 60:.1f} min | {weights}")
    else:
        net.load_state_dict(torch.load(weights, map_location=DEVICE))
    net.eval()
    return make_scorer(net, plain_tensor, batch=8), note, params


def main() -> None:
    p = argparse.ArgumentParser(description="Baselines from anomalib: PatchCore and DRAEM.")
    p.add_argument("--method", required=True, choices=["patchcore", "draem"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--backbone", default="wide_resnet50_2", help="PatchCore feature network (the published default)")
    p.add_argument("--train-crops", type=int, default=300, help="PatchCore: good crops in the memory bank; lower it if the GPU runs out of memory")
    p.add_argument("--coreset-ratio", type=float, default=0.1, help="PatchCore: share of feature vectors kept")
    p.add_argument("--epochs", type=int, default=40, help="DRAEM: training epochs; 0 = load saved weights and only score")
    p.add_argument("--batch", type=int, default=8, help="DRAEM: batch size")
    p.add_argument("--samples-per-epoch", type=int, default=1500, help="DRAEM: random good crops per epoch (same budget as our model)")
    p.add_argument("--no-pretrained", action="store_true", help="PatchCore: random feature network (for testing the script only)")
    a = p.parse_args()
    require_gpu()
    _need_anomalib()
    data = load_eval_data()
    for seed in a.seeds:
        if a.method == "patchcore":
            scorer, note, params = run_patchcore(seed, a.backbone, a.train_crops, a.coreset_ratio, not a.no_pretrained)
            name = "patchcore"
        else:
            scorer, note, params = run_draem(seed, a.epochs, a.batch, a.samples_per_epoch)
            name = "draem"
        evaluate_scorer(name, seed, scorer, data, note=note, parameters_m=params)
        del scorer
        if DEVICE == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
