"""Build the disjoint CIFAR-10 split described in Appendix B.2."""
import argparse
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10


def make_split(labels, seed):
    rng = np.random.default_rng(seed)
    groups = np.stack([rng.permutation(np.flatnonzero(labels == k)) for k in range(10)])
    if groups.shape != (10, 5000):
        raise ValueError("Expected 5,000 training examples per class")
    return dict(train_labels=labels, seed=seed,
                pretrain=groups[:, :4750].flatten(),
                finetune_2500=groups[:, 4750:].flatten())


def verify(path, seed):
    with np.load(path, allow_pickle=False) as saved:
        expected = make_split(saved["train_labels"], seed)
        for key, value in expected.items():
            if not np.array_equal(value, saved[key]):
                raise ValueError(f"{path}: wrong replication split for seed {seed} ({key})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", default="./datasets/cifar10")
    args = parser.parse_args()
    labels = np.asarray(CIFAR10(args.data_dir, train=True, download=False).targets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.output.exists():
        with args.output.open("xb") as f:
            np.savez(f, **make_split(labels, args.seed))
    verify(args.output, args.seed)
    print(f"Verified {args.output}: 47,500 pretraining and 2,500 clean images")
