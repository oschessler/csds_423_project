import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ("naive_ft", "CBFT")
METHOD_NAMES = {
    "naive_ft": "Ordinary fine-tuning",
    "CBFT": "CBFT",
}
BUDGETS = (2500, 5000, 10000, 20000)
RATES = (0.001, 0.01, 0.1)
CONDITIONS = ("NC", "C", "RC", "RI")
CONDITION_NAMES = {
    "NC": "No cue",
    "C": "With cue",
    "RC": "Randomized cue",
    "RI": "Randomized image",
}
METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro-F1",
}


def save_figure(fig, destination):
    fig.savefig(str(destination) + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default="runs/split0/test_results_seed0_full_grid",
    )
    parser.add_argument("--run-root", default="runs/split0/seed0")
    parser.add_argument(
        "--confusion-budgets",
        type=int,
        nargs="+",
        choices=BUDGETS,
        default=[2500, 20000],
    )
    args = parser.parse_args()

    results_dir = Path(args.results)
    run_root = Path(args.run_root)
    output = results_dir / "plots"
    output.mkdir(parents=True, exist_ok=True)

    results = json.loads(
        (results_dir / "all_metrics.json").read_text()
    )
    settings = json.loads(
        (results_dir / "settings.json").read_text()
    )
    class_names = settings["class_names"]

    lookup = {}
    for result in results:
        key = (
            result["method"],
            int(result["n_clean"]),
            float(result["lr"]),
        )
        if key in lookup:
            raise ValueError(f"Duplicate configuration: {key}")
        lookup[key] = result

    expected = {
        (method, budget, lr)
        for method in METHODS
        for budget in BUDGETS
        for lr in RATES
    }
    if set(lookup) != expected:
        raise ValueError("Expected exactly the complete 24-model grid.")

    # Check confusion matrices against saved accuracy.
    for result in results:
        for condition in CONDITIONS:
            metrics = result["conditions"][condition]
            matrix = np.asarray(metrics["confusion_matrix"])
            assert matrix.shape == (10, 10)
            assert matrix.sum() == metrics["n_images"] == 10000
            assert np.isclose(
                100.0 * np.trace(matrix) / matrix.sum(),
                metrics["accuracy"],
            )

    colors = {
        0.001: "tab:blue",
        0.01: "tab:orange",
        0.1: "tab:green",
    }
    styles = {
        "naive_ft": ("--", "o"),
        "CBFT": ("-", "s"),
    }

    # Plot every learning rate; no test-based selection.
    for metric, metric_name in METRICS.items():
        fig, axes = plt.subplots(
            2, 2, figsize=(12, 9), sharex=True, sharey=True
        )

        for ax, condition in zip(axes.flat, CONDITIONS):
            for method in METHODS:
                linestyle, marker = styles[method]

                for lr in RATES:
                    values = [
                        lookup[(method, budget, lr)]["conditions"]
                        [condition][metric]
                        for budget in BUDGETS
                    ]

                    ax.plot(
                        BUDGETS,
                        values,
                        color=colors[lr],
                        linestyle=linestyle,
                        marker=marker,
                        label=f"{METHOD_NAMES[method]}, LR={lr:g}",
                    )

            ax.set_title(
                f"{condition}: {CONDITION_NAMES[condition]}"
            )
            ax.set_xticks(BUDGETS)
            ax.set_xticklabels(["2,500", "5,000", "10,000", "20,000"])
            ax.set_ylim(0, 100)
            ax.set_xlabel("Clean fine-tuning images")
            ax.set_ylabel(f"{metric_name} (%)")
            ax.grid(alpha=0.25)

            if condition == "RI" and metric == "accuracy":
                ax.axhline(
                    10, color="gray", linestyle=":", linewidth=1
                )
                ax.text(
                    0.02, 0.13, "10% chance accuracy",
                    transform=ax.transAxes,
                    fontsize=8,
                )

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles, labels,
            loc="lower center",
            ncol=2,
            fontsize=9,
        )
        fig.suptitle(
            f"Test {metric_name} — single training seed\n"
            "Color: learning rate; dashed: ordinary FT; solid: CBFT"
        )
        fig.tight_layout(rect=(0, 0.12, 1, 0.92))
        save_figure(fig, output / f"budget_{metric}")

    # Plot every learning rate, without selecting a subset.
    confusion_output = output / "confusion_all"
    confusion_output.mkdir(parents=True, exist_ok=True)
    figure_count = 0

    for budget in args.confusion_budgets:
        for method in METHODS:
            for lr in RATES:
                result = lookup[(method, budget, lr)]

                fig, axes = plt.subplots(
                    2, 2,
                    figsize=(14, 12),
                    constrained_layout=True,
                )

                for ax, condition in zip(axes.flat, CONDITIONS):
                    metrics = result["conditions"][condition]
                    counts = np.asarray(
                        metrics["confusion_matrix"], dtype=float
                    )
                    totals = counts.sum(axis=1, keepdims=True)
                    percentages = np.divide(
                        100.0 * counts,
                        totals,
                        out=np.zeros_like(counts),
                        where=totals != 0,
                    )

                    image = ax.imshow(
                        percentages,
                        cmap="Blues",
                        vmin=0,
                        vmax=100,
                    )

                    ax.set_xticks(range(10))
                    ax.set_yticks(range(10))
                    ax.set_xticklabels(
                        class_names,
                        rotation=45,
                        ha="right",
                        fontsize=8,
                    )
                    ax.set_yticklabels(class_names, fontsize=8)
                    ax.set_xlabel("Predicted class")
                    ax.set_ylabel("Actual target class")
                    ax.set_title(
                        f"{condition}: {CONDITION_NAMES[condition]}\n"
                        f"Accuracy {metrics['accuracy']:.2f}% | "
                        f"Macro-F1 {metrics['macro_f1']:.2f}%"
                    )

                    for row in range(10):
                        for col in range(10):
                            if counts[row, col] > 0:
                                value = percentages[row, col]
                                ax.text(
                                    col,
                                    row,
                                    f"{value:.1f}",
                                    ha="center",
                                    va="center",
                                    fontsize=6,
                                    color=(
                                        "white" if value > 50 else "black"
                                    ),
                                )

                fig.colorbar(
                    image,
                    ax=axes.ravel().tolist(),
                    label="Percentage within actual target class",
                    shrink=0.8,
                )
                fig.suptitle(
                    f"{METHOD_NAMES[method]} | "
                    f"{budget:,} clean images | LR {lr:g}\n"
                    f"Validation-selected checkpoint: "
                    f"epoch {result['selected_epoch']} | Test results"
                )

                name = f"confusion_{method}_n{budget}_lr{lr:g}"
                save_figure(fig, confusion_output / name)
                figure_count += 1
                print(f"Saved: {name}.png")

    print(
        f"\nGenerated {figure_count} confusion-matrix figures "
        f"({figure_count * len(CONDITIONS)} matrices)."
    )


if __name__ == "__main__":
    main()