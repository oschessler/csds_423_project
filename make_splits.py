import argparse
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10


BUDGETS = (2500, 5000, 10000, 20000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="./datasets/cifar10")
    parser.add_argument("--output", default="./splits/cifar10_split_seed0.npz")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(
            f"{output} already exists. Use another output path "
            "if you intentionally want a different split."
        )

    # Downloads only if the dataset is not already available.
    dataset = CIFAR10(
        root=args.data_dir,
        train=True,
        download=True,
    )
    labels = np.asarray(dataset.targets, dtype=np.int64)

    # Local RNG: independent of PyTorch/model initialization seeds.
    rng = np.random.default_rng(args.seed)

    pretrain_parts = []
    finetune_parts = []
    validation_parts = []
    budget_parts = {budget: [] for budget in BUDGETS}

    for class_id in range(10):
        class_indices = np.flatnonzero(labels == class_id)
        assert len(class_indices) == 5000

        shuffled = rng.permutation(class_indices)

        pretrain = shuffled[:2500]
        finetune = shuffled[2500:4500]
        validation = shuffled[4500:]

        pretrain_parts.append(pretrain)
        finetune_parts.append(finetune)
        validation_parts.append(validation)

        # Prefixes of the SAME ordering produce nested subsets.
        for budget in BUDGETS:
            budget_parts[budget].append(finetune[:budget // 10])

    splits = {
        "pretrain": np.concatenate(pretrain_parts),
        "finetune_pool": np.concatenate(finetune_parts),
        "validation": np.concatenate(validation_parts),
    }

    for budget in BUDGETS:
        splits[f"finetune_{budget}"] = np.concatenate(
            budget_parts[budget]
        )

    # Verify sizes, uniqueness, and class balance.
    expected_sizes = {
        "pretrain": 25000,
        "finetune_pool": 20000,
        "validation": 5000,
        **{f"finetune_{n}": n for n in BUDGETS},
    }

    for name, indices in splits.items():
        expected = expected_sizes[name]
        assert len(indices) == expected
        assert len(np.unique(indices)) == expected
        assert np.all((indices >= 0) & (indices < len(labels)))
        counts = np.bincount(labels[indices], minlength=10)
        assert np.all(counts == expected // 10)

    # Verify the three main partitions are disjoint and exhaustive.
    combined = np.concatenate([
        splits["pretrain"],
        splits["finetune_pool"],
        splits["validation"],
    ])
    assert len(combined) == 50000
    assert np.array_equal(
        np.sort(combined),
        np.arange(50000),
    )

    # Verify nesting and membership in the fine-tuning pool.
    pool = set(splits["finetune_pool"].tolist())
    previous = set()

    for budget in BUDGETS:
        current = set(splits[f"finetune_{budget}"].tolist())
        assert previous.issubset(current)
        assert current.issubset(pool)
        previous = current

    assert previous == pool

    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        **splits,
        train_labels=labels,
        split_seed=np.asarray(args.seed, dtype=np.int64),
        format_version=np.asarray(1, dtype=np.int64),
    )

    print(f"\nSaved: {output}")
    print(f"Split seed: {args.seed}\n")

    for name, indices in splits.items():
        counts = np.bincount(labels[indices], minlength=10)
        print(
            f"{name:18s} {len(indices):6d} images | "
            f"per class: {counts.tolist()}"
        )

    print("\nPASS: Main partitions are disjoint.")
    print("PASS: All 50,000 training images are assigned exactly once.")
    print("PASS: Fine-tuning subsets are nested and class-balanced.")
    print("The official 10,000-image test partition was not used.")


if __name__ == "__main__":
    main()