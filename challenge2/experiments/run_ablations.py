"""Run the Challenge 2 focused hyperparameter and augmentation ablations."""

import json
import subprocess
import sys
from pathlib import Path


SEEDS = list(range(10))
EPOCHS = 10
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "c2_ablations.json"


def run_one(label, method, lr_head, lr_backbone, augment):
    temporary = ROOT / "results" / f".{label}.json"
    command = [
        sys.executable,
        "-m",
        "experiments.run_experiments",
        "--methods",
        method,
        "--seeds",
        *(str(seed) for seed in SEEDS),
        "--epochs",
        str(EPOCHS),
        "--lr-head",
        str(lr_head),
        "--lr-backbone",
        str(lr_backbone),
        "--run-name",
        label,
        "--output",
        str(temporary),
    ]
    if augment:
        command.append("--augment")
    subprocess.run(command, cwd=ROOT, check=True)
    payload = json.loads(temporary.read_text())
    temporary.unlink()
    return payload


def main():
    configs = [
        ("vit_linear_lr_3e-4", "vit_linear_probe", 3e-4, 1e-4, False),
        ("vit_linear_lr_1e-3", "vit_linear_probe", 1e-3, 1e-4, False),
        ("vit_partial_backbone_lr_1e-5", "vit_partial_ft", 1e-3, 1e-5, False),
        ("vit_partial_backbone_lr_1e-4", "vit_partial_ft", 1e-3, 1e-4, False),
        ("vit_partial_no_augment", "vit_partial_ft", 1e-3, 1e-4, False),
        ("vit_partial_augment", "vit_partial_ft", 1e-3, 1e-4, True),
    ]

    all_results = []
    for index, config in enumerate(configs, start=1):
        label, method, lr_head, lr_backbone, augment = config
        print(
            f"\nAblation {index}/{len(configs)}: "
            f"{label} ({method}, 10 seeds)"
        )
        payload = run_one(
            label, method, lr_head, lr_backbone, augment
        )
        all_results.extend(payload["results"])

    summary = {}
    import numpy as np

    labels = list(dict.fromkeys(
        row["experiment"] for row in all_results
    ))
    metrics = (
        "accuracy_pct",
        "training_seconds",
        "inference_seconds",
        "inference_ms_per_image",
    )
    for label in labels:
        rows = [row for row in all_results if row["experiment"] == label]
        summary[label] = {}
        for metric in metrics:
            values = [row[metric] for row in rows]
            summary[label][metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    temporary.write_text(json.dumps({
        "config": {
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "configs": [
                {
                    "experiment": label,
                    "method": method,
                    "lr_head": lr_head,
                    "lr_backbone": lr_backbone,
                    "augment": augment,
                }
                for label, method, lr_head, lr_backbone, augment in configs
            ],
        },
        "results": all_results,
        "summary": summary,
    }, indent=2) + "\n")
    temporary.replace(OUTPUT)
    print(f"\nWrote ablations to {OUTPUT}")


if __name__ == "__main__":
    main()
