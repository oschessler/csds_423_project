import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument(
    "--prefix",
    default="results/CIFAR10/test/VGG-13_lmc_proportion_0.8_seed_0",
)
parser.add_argument("--cbft", required=True)
args = parser.parse_args()

out = Path("plots")
out.mkdir(exist_ok=True)

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def vector(value):
    # Handles both plain lists and lists of single-element lists.
    return np.asarray(value, dtype=float).reshape(-1)

conditions = [
    (("cue_type", "nocue"), "NC: No cue"),
    (("cue_type", "box"), "C: With cue"),
    (("randomize_cue", True), "RC: Randomized cue"),
    (("randomize_img", True), "RI: Randomized image"),
]

# Step 3: accuracy and loss along the linear path.
accs = load(args.prefix + "_accs.pkl")
losses = load(args.prefix + "_loss.pkl")

fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)

for col, (key, label) in enumerate(conditions):
    accuracy = vector(accs[key])
    loss = vector(losses[key])
    if len(accuracy) != len(loss):
        raise ValueError(f"Accuracy/loss lengths differ for {label}")

    alpha = np.linspace(0, 1, len(accuracy))

    axes[0, col].plot(alpha, accuracy, "o-", color="tab:blue")
    axes[1, col].plot(alpha, loss, "o-", color="tab:orange")
    axes[0, col].set_title(label)
    axes[0, col].set_ylim(0, 100)

    for row in (0, 1):
        axes[row, col].grid(alpha=0.25)
        axes[row, col].set_xticks([0, 0.5, 1])
    axes[1, col].set_xlabel("alpha: no-cue model → cue model")

axes[0, 0].set_ylabel("Test accuracy (%)")
axes[1, 0].set_ylabel("Test loss")
fig.suptitle(Path(args.prefix).name)
fig.tight_layout()
fig.savefig(out / "linear_path.png", dpi=200)
plt.close(fig)

# Step 5: final CBFT test accuracies.
cbft = load(args.cbft)
keys = ["nocue", "cue", "randcue", "randimg"]
labels = ["NC", "C", "RC", "RI"]
values = []

for key in keys:
    value = vector(cbft[key])
    if value.size != 1:
        raise ValueError(f"Expected one final accuracy for {key}: {value}")
    values.append(float(value[0]))

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(
    labels, values,
    color=["tab:blue", "tab:orange", "tab:green", "tab:red"],
)
for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}",
        ha="center",
    )
ax.axhline(10, color="gray", linestyle="--", label="CIFAR-10 chance level")
ax.set_ylim(0, 105)
ax.set_ylabel("Test accuracy (%)")
ax.set_title("Your CBFT run: final counterfactual accuracies")
ax.legend()
fig.tight_layout()
fig.savefig(out / "cbft_accuracy.png", dpi=200)
plt.close(fig)

print("\nCBFT final test accuracy:")
for label, value in zip(labels, values):
    print(f"  {label:>2}: {value:.2f}%")

print("\nSaved plots/linear_path.png and plots/cbft_accuracy.png")