import argparse
import os
import hashlib
import json
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np


DRAWS = "ABCDEFGHIJ"
SIZES = (250, 500, 1000)
METHODS = ("naive_ft", "CBFT")
RATES = ("0.001", "0.01", "0.1")

# Propagate the same seed to the subprocess importing clean_loader.
SEED = int(os.environ["SUBSET_SEED"])
SPLIT = Path(f"splits/cifar10_split_seed{SEED}.npz")
ROOT = Path(f"runs/split{SEED}/draws_seed{SEED}")
MODEL = Path(f"runs/split{SEED}/pretrain/seed{SEED}/final.pth")


def draw_file(d):
    return Path(f"splits/draws_seed{SEED}/{d}.npz")


def prepare():
    # Verify that the original split matches pretraining.
    digest = hashlib.sha256(SPLIT.read_bytes()).hexdigest()

    config = json.loads(
        MODEL.with_name("config.json").read_text()
    )

    if config["seed"] != SEED or config["pretrain_images"] != 25000:
        raise ValueError("Wrong pretraining seed or budget")
    if config["split_sha256"] != digest:
        raise ValueError(
            "Original split differs from pretraining."
        )

    # Load the original 2,500 clean images.
    with np.load(SPLIT) as s:
        assert int(s["split_seed"]) == SEED
        ids = s["finetune_2500"]
        y = s["train_labels"]

        assert len(ids) == len(set(ids)) == 2500
        assert not np.intersect1d(ids, s["validation"]).size
        assert not np.intersect1d(ids, s["pretrain"]).size

    # Group the original images by class.
    groups = [
        ids[y[ids] == c]
        for c in range(10)
    ]

    assert all(len(g) == 250 for g in groups)

    seen = {n: set() for n in SIZES}

    # Ten independent, reproducible random streams.
    seeds = np.random.SeedSequence(SEED).spawn(10)

    for d, seed in zip(DRAWS, seeds):
        rng = np.random.default_rng(seed)

        # Independently shuffle each class.
        order = np.stack([
            rng.permutation(g)
            for g in groups
        ])

        data = {
            "train_labels": y,
            "split_sha256": digest,
            "draw": d,
            "order": order,
        }

        previous = set()

        for n in SIZES:
            # First 25, 50, or 100 images per class.
            x = order[:, :n // 10].reshape(-1)

            # Verify uniqueness and nesting.
            assert len(set(x)) == n
            assert previous < set(x) < set(ids)

            # Verify class balance.
            counts = np.bincount(y[x], minlength=10)
            assert np.all(counts == n // 10)

            seen[n].add(frozenset(x))
            data[f"draw_{n}"] = x
            previous = set(x)

        path = draw_file(d)
        path.parent.mkdir(parents=True, exist_ok=True)

        # Never overwrite an existing draw.
        if not path.exists():
            with path.open("xb") as f:
                np.savez_compressed(f, **data)

        # Verify that existing files are reproducible.
        with np.load(path) as recorded:
            for key, value in data.items():
                np.testing.assert_array_equal(
                    recorded[key], value
                )

        print(
            f"PASS: Draw {d} | "
            "250 ⊂ 500 ⊂ 1000 ⊂ 2500"
        )

    # Ensure that all ten draws differ at each budget.
    assert all(len(v) == 10 for v in seen.values())

    print("\nVerified 10 draws, 30 nested subsets.")


def clean_loader(d, n, **common):
    from split_data import VALID_SPLITS, get_split_loader

    key = f"draw_{n}"
    VALID_SPLITS.add(key)

    # Only the clean fine-tuning loader uses the draw file.
    common["split_file"] = str(draw_file(d))

    return get_split_loader(
        key,
        condition="NC",
        **common,
    )


def jobs(d):
    for method, n, lr in product(
        METHODS, SIZES, RATES
    ):
        path = (
            ROOT / d / method / f"n{n}" / f"lr{lr}"
        )

        yield method, n, lr, path


def complete(d, method, n, lr, path):
    if not (path / "summary.json").is_file():
        return False

    cfg = json.loads(
        (path / "config.json").read_text()
    )

    if (
        cfg["draw"],
        cfg["method"],
        cfg["n_clean"],
        cfg["lr"],
        cfg["seed"],
        cfg["condition_seed"],
        cfg["n_epochs"],
    ) != (
        d, method, n, float(lr), SEED, 0, 20
    ):
        raise ValueError(
            f"Unexpected configuration in {path}"
        )

    return (path / "best.pth").is_file()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action",
        choices=["prepare", "train", "evaluate"],
    )

    parser.add_argument(
        "--draw",
        choices=list(DRAWS),
    )

    args = parser.parse_args()

    prepare()

    draws = args.draw or DRAWS

    if args.action == "train":
        for d in draws:
            for method, n, lr, path in jobs(d):

                if complete(d, method, n, lr, path):
                    print("Skipping completed run:", path)
                    continue

                print("Training:", path, flush=True)

                subprocess.run([
                    sys.executable,
                    str(Path(__file__).with_name("finetune_draws.py")),
                    "--draw", d,
                    "--method", method,
                    "--n-clean", str(n),
                    "--lr", lr,
                    "--output-dir", str(path),
                    "--checkpoint", str(MODEL),
                    "--split-file", str(SPLIT),
                    "--seed", str(SEED),
                    "--condition-seed", "0",
                    "--n-epochs", "20",
                    "--batch-size", "256",
                    "--eval-cue-proportion", "0.9",
                ], check=True)

        print("\nRequested training grid completed.")

    if args.action == "evaluate":

        # Verify training completion before evaluation.
        for d in draws:
            for job in jobs(d):
                if not complete(d, *job):
                    raise RuntimeError(
                        f"Incomplete run: {job[-1]}"
                    )

        for d in draws:
            out = ROOT / "test" / d

            if not (out / "all_metrics.json").is_file():
                subprocess.run([
                    sys.executable,
                    str(Path(__file__).with_name("evaluate_draws.py")),
                    "--root", str(ROOT / d),
                    "--output-dir", str(out),
                    "--condition-seed", "0",
                    "--cue-proportion", "0.9",
                ], check=True)

        print("\nRequested evaluations completed.")
