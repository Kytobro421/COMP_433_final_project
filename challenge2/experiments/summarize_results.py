"""Create Markdown and plot summaries from Challenge 2 JSON results."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def load(name):
    path = RESULTS_DIR / name
    return json.loads(path.read_text()), path


def plot_accuracy(payload, title, output, summary_order=None):
    summary = payload["summary"]
    labels = summary_order or list(summary)
    labels = [label for label in labels if label in summary]
    means = [summary[label]["accuracy_pct"]["mean"] for label in labels]
    stds = [summary[label]["accuracy_pct"]["std"] for label in labels]

    fig, ax = plt.subplots(figsize=(11, 6))
    positions = np.arange(len(labels))
    ax.bar(
        positions,
        means,
        yerr=stds,
        capsize=5,
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.6,
    )
    ax.set_xticks(positions, labels, rotation=25, ha="right")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_tradeoff(payload, title, output):
    summary = payload["summary"]
    labels = list(summary)
    fig, ax = plt.subplots(figsize=(10, 7))
    for label in labels:
        accuracy = summary[label]["accuracy_pct"]["mean"]
        train = summary[label]["training_seconds"]["mean"]
        inference = summary[label]["inference_ms_per_image"]["mean"]
        ax.scatter(train, accuracy, s=110)
        ax.annotate(
            label,
            (train, accuracy),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8,
        )
        ax.scatter(
            [train],
            [accuracy],
            s=0,
            label=f"{label}: {inference:.2f} ms/image",
        )
    ax.set_xlabel("Mean training time per seed (seconds)")
    ax.set_ylabel("Mean validation accuracy (%)")
    ax.set_title(title)
    ax.grid(linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def markdown_table(payload, title):
    lines = [
        f"## {title}",
        "",
        "| Configuration | Accuracy mean (%) | Accuracy std (%) | Training mean (s) | Training std (s) | Inference mean (ms/image) | Inference std (ms/image) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, summary in payload["summary"].items():
        lines.append(
            "| {label} | {accuracy:.2f} | {accuracy_std:.2f} | "
            "{train:.2f} | {train_std:.2f} | "
            "{inference:.2f} | {inference_std:.2f} |".format(
                label=label,
                accuracy=summary["accuracy_pct"]["mean"],
                accuracy_std=summary["accuracy_pct"]["std"],
                train=summary["training_seconds"]["mean"],
                train_std=summary["training_seconds"]["std"],
                inference=summary["inference_ms_per_image"]["mean"],
                inference_std=summary["inference_ms_per_image"]["std"],
            )
        )
    return "\n".join(lines) + "\n"


def main():
    full, _ = load("c2_full_10seeds.json")
    ablations, _ = load("c2_ablations.json")

    plot_accuracy(
        full,
        "Challenge 2: 10-seed validation accuracy",
        RESULTS_DIR / "c2_full_accuracy.png",
        ["vit_linear_probe", "vit_partial_ft", "convnext_linear_probe"],
    )
    plot_tradeoff(
        full,
        "Challenge 2: accuracy vs. runtime",
        RESULTS_DIR / "c2_full_tradeoff.png",
    )
    plot_accuracy(
        ablations,
        "Challenge 2: focused ablations",
        RESULTS_DIR / "c2_ablations_accuracy.png",
    )
    plot_tradeoff(
        ablations,
        "Challenge 2: ablations vs. runtime",
        RESULTS_DIR / "c2_ablations_tradeoff.png",
    )

    table = (
        "# Challenge 2 comparison\n\n"
        + markdown_table(full, "Full 10-seed comparison")
        + "\n"
        + markdown_table(ablations, "Focused ablations")
    )
    (RESULTS_DIR / "c2_comparison.md").write_text(table)

    comparison = {
        "full_10_seeds": full["summary"],
        "ablations": ablations["summary"],
    }
    (RESULTS_DIR / "c2_comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n"
    )
    print("Wrote Challenge 2 plots and comparison tables")


if __name__ == "__main__":
    main()
