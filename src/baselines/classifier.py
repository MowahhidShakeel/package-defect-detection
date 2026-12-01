"""
Baseline 1: a plain OK / NOT OK classifier.

The same ResNet-34 encoder as the inspector, but with a single output: "is
there a defect in this crop?". It is trained on exactly the same samples
(good crops, synthetic defects, retouched and redrawn controls), using only
the label and ignoring the pixel mask. It gives a verdict and no defect map.

The comparison with the inspector answers one question: does predicting
WHERE the defect is make the verdict better, or is a yes/no network enough?

    python -m baselines.classifier                train seeds 0 1 2, then score them
    python -m baselines.classifier --seeds 0
    python -m baselines.classifier --skip-training
"""
from __future__ import annotations

import argparse
import random
import time

import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from baselines.common import evaluate_scorer, load_eval_data
from config import DEVICE, WEIGHTS_DIR, require_gpu
from inspector.dataset import ListSet, TrainSet, build_validation_set, default_workers, make_train_loader
from inspector.model import to_tensor


def weights_path(encoder: str, seed: int):
    return WEIGHTS_DIR / f"classifier_{encoder}_seed{seed}.pt"


@torch.no_grad()
def validate(model, loader):
    model.eval()
    losses, labels, scores = [], [], []
    for x, _, y in loader:
        logit = model(x.to(DEVICE)).float().squeeze(1)
        losses.append(F.binary_cross_entropy_with_logits(logit, y.float().to(DEVICE), reduction="sum").item())
        labels += y.tolist()
        scores += torch.sigmoid(logit).cpu().tolist()
    return sum(losses) / len(labels), roc_auc_score(labels, scores)


def train_one(encoder: str, seed: int, epochs: int, batch: int, samples_per_epoch: int, pretrained: bool = True, workers: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    use_amp = DEVICE == "cuda"
    train_loader = make_train_loader(TrainSet(seed=seed, samples_per_epoch=samples_per_epoch), batch, workers)
    val_loader = DataLoader(ListSet(build_validation_set()), batch_size=batch, shuffle=False, num_workers=0)
    model = timm.create_model(encoder, pretrained=pretrained, num_classes=1).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-4, total_steps=epochs * len(train_loader), pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"\n=== classifier {encoder} | seed {seed} | {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters | {DEVICE} ===")
    best, start = float("inf"), time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for x, _, y in train_loader:
            x, y = x.to(DEVICE), y.float().to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE, enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(x).float().squeeze(1), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * len(x)
            seen += len(x)
        val_loss, val_auroc = validate(model, val_loader)
        saved = val_loss < best
        if saved:
            best = val_loss
            WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
            torch.save({"encoder": encoder, "state_dict": model.state_dict(), "epoch": epoch, "val_loss": val_loss}, weights_path(encoder, seed))
        print(f"  epoch {epoch:3d}/{epochs} | train loss {running / seen:.4f} | val loss {val_loss:.4f} | val AUROC {val_auroc:.4f}{' | saved' if saved else ''}")
    print(f"  done in {(time.time() - start) / 60:.1f} min | best val loss {best:.4f} | {weights_path(encoder, seed)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Baseline: plain OK / NOT OK classifier.")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--samples-per-epoch", type=int, default=1500)
    p.add_argument("--workers", type=int, default=default_workers(), help="CPU processes that make training samples in parallel")
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--no-pretrained", action="store_true", help="start from random weights instead of ImageNet")
    a = p.parse_args()
    require_gpu()
    if not a.skip_training:
        for seed in a.seeds:
            train_one(a.encoder, seed, a.epochs, a.batch, a.samples_per_epoch, not a.no_pretrained, a.workers)
    data = load_eval_data()
    for seed in a.seeds:
        if not weights_path(a.encoder, seed).exists():
            print(f"No weights {weights_path(a.encoder, seed)}. Skipping seed {seed}.")
            continue
        ck = torch.load(weights_path(a.encoder, seed), map_location=DEVICE)
        model = timm.create_model(ck["encoder"], pretrained=False, num_classes=1).to(DEVICE)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        @torch.no_grad()
        def scorer(images, model=model):
            out = []
            for i in range(0, len(images), 32):
                x = torch.stack([to_tensor(im) for im in images[i:i + 32]]).to(DEVICE)
                out += torch.sigmoid(model(x).float().squeeze(1)).cpu().tolist()
            return np.array(out), None

        evaluate_scorer(f"classifier_{a.encoder}", seed, scorer, data,
                        note="yes/no classifier, same training samples as ours, no defect map",
                        parameters_m=sum(p.numel() for p in model.parameters()) / 1e6)


if __name__ == "__main__":
    main()
