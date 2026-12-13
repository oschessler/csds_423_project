import csv
import json
from pathlib import Path
from itertools import product

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


# ============================================================
# 1. Experiment configuration
# ============================================================

root = Path("runs/split0")

large = root / "test_results_seed0_full_grid"
small = root / "draws_seed0/test"

out = Path("analysis_seed0")

sizes = [
    250, 500, 1000, 2500,
    5000, 10000, 20000
]

methods = {
    "naive_ft": "Ordinary FT",
    "CBFT": "CBFT",
}

rates = {
    0.001: "#2166ac",
    0.01: "#c3550b",
    0.1: "#10816a",
}

conds = {
    "NC": "No cue",
    "C": "Correct cue",
    "RC": "Randomized cue",
    "RI": "Randomized image",
}

metrics = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro precision",
    "macro_recall": "Macro recall",
    "macro_f1": "Macro-F1",
}


def read(path):
    return json.loads(path.read_text())


# ============================================================
# 2. Load and verify all evaluation results
# ============================================================

ref = read(large / "settings.json")
classes = ref["class_names"]

runs = {}
hashes = set()

for draw in ["original", *"ABCDEFGHIJ"]:

    folder = (
        large if draw == "original"
        else small / draw
    )

    budgets = (
        sizes[3:] if draw == "original"
        else sizes[:3]
    )

    settings = read(folder / "settings.json")

    assert settings["class_names"] == classes, folder
    assert settings["condition_seed"] == 0, folder
    assert settings["cue_proportion"] == 0.9, folder

    assert (
        settings["source_partition"] == "official_test"
    ), folder

    expected = set(
        product(methods, budgets, rates)
    )

    results = read(folder / "all_metrics.json")

    for r in results:

        k = (
            r["method"],
            r["n_clean"],
            r["lr"],
        )

        # Check for missing or duplicate configurations.
        assert k in expected, (folder, k)
        assert r["training_seed"] == 0, (folder, k)

        expected.remove(k)

        assert r.get("draw", draw) == draw
        assert set(r["conditions"]) == set(conds)

        hashes.add(r["split_sha256"])

        for c, v in r["conditions"].items():

            a = np.asarray(v["confusion_matrix"])

            assert a.shape == (10, 10)
            assert np.all(a >= 0)

            # CIFAR-10 test set has 1,000 images per class.
            assert np.all(a.sum(axis=1) == 1000)
            assert v["n_images"] == 10000

            # Confirm confusion matrix matches saved accuracy.
            assert np.isclose(
                a.trace() / 100,
                v["accuracy"],
            )

            assert all(
                0 <= v[m] <= 100
                for m in metrics
            )

            runs.setdefault((*k, c), []).append(v)

    assert not expected, (folder, expected)

    print(
        f"PASS: {draw} | "
        f"{len(results)} models verified"
    )

# Verify identical underlying data partitions.
assert len(hashes) == 1

# 2 methods × 7 budgets × 3 rates × 4 conditions.
assert len(runs) == 168

print("\nVerified 204 models and 816 test evaluations.")


# ============================================================
# 3. Aggregate metrics across draws
# ============================================================

cm_dir = out / "confusion"
cm_dir.mkdir(parents=True, exist_ok=True)

stats = {}
matrices = {}

with (out / "summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "method",
            "n_clean",
            "lr",
            "condition",
            "n_runs",
        ]
        + [
            m + suffix
            for m in metrics
            for suffix in ("_mean", "_sd")
        ]
    )

    for k in product(
        methods, sizes, rates, conds
    ):

        values = runs[k]
        count = len(values)

        expected_count = 10 if k[1] <= 1000 else 1

        assert count == expected_count

        row = [*k, count]

        for m in metrics:

            x = [v[m] for v in values]

            mean = float(np.mean(x))

            # Sample standard deviation across draws.
            sd = (
                float(np.std(x, ddof=1))
                if count > 1
                else None
            )

            stats[k, m] = mean, sd

            row.extend([mean, sd])

        writer.writerow(row)

        # Sum raw confusion-matrix counts.
        matrices[k] = np.sum(
            [
                v["confusion_matrix"]
                for v in values
            ],
            axis=0,
        )

print("Saved summary.csv")


# ============================================================
# 4. Save aggregated confusion-matrix counts and percentages
# ============================================================

def percent(a):
    return 100 * a / a.sum(
        axis=1,
        keepdims=True,
    )


with (out / "confusion_counts.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "method",
        "n_clean",
        "lr",
        "condition",
        "actual",
        "predicted",
        "sum_count",
        "row_pct",
    ])

    for k, a in matrices.items():

        pct = percent(a)

        for i, j in np.ndindex(a.shape):

            writer.writerow([
                *k,
                classes[i],
                classes[j],
                a[i, j],
                pct[i, j],
            ])

print("Saved confusion_counts.csv")


# ============================================================
# 5. Plot performance metrics across all seven budgets
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

for m, title in metrics.items():

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 9),
        sharex=True,
    )

    for ax, (c, label) in zip(
        axes.flat, conds.items()
    ):

        for method, lr in product(methods, rates):

            points = [
                stats[(method, n, lr, c), m]
                for n in sizes
            ]

            y, sd = zip(*points)

            style = (
                "--o" if method == "naive_ft"
                else "-s"
            )

            ax.plot(
                sizes,
                y,
                style,
                color=rates[lr],
                ms=5,
                lw=1.7,
                markerfacecolor=(
                    "white" if method == "naive_ft"
                    else rates[lr]
                ),
                label=(
                    f"{methods[method]}   LR {lr:g}"
                ),
            )

            # Error bars only for repeated subsets.
            ax.errorbar(
                sizes[:3],
                y[:3],
                yerr=sd[:3],
                fmt="none",
                ecolor=rates[lr],
                capsize=3,
                alpha=0.8,
            )

        # CIFAR-10 chance accuracy.
        if c == "RI" and m == "accuracy":
            ax.axhline(
                10,
                color="0.4",
                ls=":",
                lw=1.3,
            )

        ax.set_title(
            f"{c}   {label}",
            loc="left",
        )

        # Log scale separates the smaller budgets.
        ax.set_xscale("log")

        ax.set_xticks(
            sizes,
            [f"{n:,}" for n in sizes],
        )

        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(200, 25000)

        ax.set_ylabel(title + " (%)")

        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)

    for ax in axes[1]:
        ax.set_xlabel(
            "Clean fine-tuning images (log scale)"
        )

    fig.suptitle(
        f"CIFAR-10   /   Seed 0      •      "
        f"Test {title.lower()}",
        fontsize=17,
        y=0.985,
    )

    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.951),
        frameon=False,
    )

    note = (
        "250–1,000: mean ± 1 sample SD across 10 draws.    "
        "2,500–20,000: one run per point.    "
        "Panel scales vary."
    )

    if m == "accuracy":
        note += "    RI dotted line: 10% chance."

    fig.text(
        0.5, 0.017,
        note,
        ha="center",
    )

    fig.tight_layout(
        rect=[0, 0.05, 1, 0.88],
        h_pad=2,
    )

    fig.savefig(
        out / f"{m}.png",
        dpi=200,
    )

    plt.close(fig)

    print(f"Saved {m}.png")


# ============================================================
# 6. Generate all confusion-matrix figures
# ============================================================

figure_count = 0

for method, n, lr in product(
    methods, sizes, rates
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 13),
        constrained_layout=True,
    )

    for ax, (c, label) in zip(
        axes.flat, conds.items()
    ):

        k = method, n, lr, c
        a = percent(matrices[k])

        image = ax.imshow(
            a,
            cmap="Blues",
            vmin=0,
            vmax=100,
        )

        ax.set_xticks(
            range(10),
            classes,
            rotation=40,
            ha="right",
        )

        ax.set_yticks(
            range(10),
            classes,
        )

        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Original target class")

        accuracy = stats[k, "accuracy"][0]

        ax.set_title(
            f"{c}   {label}   •   "
            f"Accuracy {accuracy:.2f}%"
        )

        # Display row-normalized percentages.
        for i, j in np.ndindex(a.shape):

            ax.text(
                j,
                i,
                f"{a[i, j]:.1f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if a[i, j] > 55
                    else "#152739"
                ),
            )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        shrink=0.72,
        label="Within target class (%)",
    )

    desc = (
        "Pooled counts across 10 draws"
        if n <= 1000
        else "Single run"
    )

    fig.suptitle(
        f"{methods[method]}   •   "
        f"{n:,} clean images   •   LR {lr:g}\n"
        f"Seed 0   /   {desc}",
        fontsize=15,
    )

    filename = f"{method}_n{n}_lr{lr:g}.png"

    fig.savefig(
        cm_dir / filename,
        dpi=180,
    )

    plt.close(fig)

    figure_count += 1

    print(f"Saved {filename}")


print("\nAnalysis complete.")
print("Models analyzed: 204")
print("Test evaluations: 816")
print("Performance figures: 4")
print(f"Confusion figures: {figure_count}")
print(f"Confusion matrices: {figure_count * 4}")
print(f"Results saved to: {out}")