"""
Scores the trained defect-map inspector under the comparison protocol, so it
appears in the same table as the baselines.

    python -m baselines.inspector                       ResNet-34, seeds 0 1 2
    python -m baselines.inspector --encoder resnet18

The models must already be trained (python -m inspector.train [--encoder ...]).
"""
from __future__ import annotations

import argparse

from baselines.common import evaluate_scorer, load_eval_data
from config import DEVICE, require_gpu
from evaluation.evaluate import run
from inspector.model import count_parameters, load_checkpoint
from inspector.train import checkpoint_path, run_name


def main() -> None:
    p = argparse.ArgumentParser(description="Score the defect-map inspector under the comparison protocol.")
    p.add_argument("--encoder", default="resnet34")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--tag", default="")
    a = p.parse_args()
    require_gpu()
    data = load_eval_data()
    for seed in a.seeds:
        path = checkpoint_path(a.encoder, seed, a.tag)
        if not path.exists():
            print(f"No checkpoint {path}. Skipping seed {seed}.")
            continue
        model, _ = load_checkpoint(path, DEVICE)

        def scorer(images):
            scores, maps = run(model, images, DEVICE)
            return scores, maps

        evaluate_scorer("ours_" + run_name(a.encoder, a.tag), seed, scorer, data,
                        note="defect-map network, trained on good crops + print-specific synthetic defects",
                        parameters_m=count_parameters(model) / 1e6)


if __name__ == "__main__":
    main()
