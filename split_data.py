from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

import syndata


VALID_SPLITS = {
    "pretrain",
    "finetune_pool",
    "finetune_2500",
    "finetune_5000",
    "finetune_10000",
    "finetune_20000",
    "validation",
    "test",
}
VALID_CONDITIONS = {"NC", "C", "RC", "RI"}


class FixedConditionDataset(syndata.boxDataset):
    """
    Uses the authors' box-rendering code with fixed evaluation conditions.

    Each item returns (image, original_target), keeping existing training
    loops compatible. Metadata arrays are aligned with dataset positions.
    """

    def __init__(
        self,
        dataset,
        image_indices,
        condition,
        cue_proportion,
        condition_seed,
    ):
        # Disable the parent's per-access randomization.
        # We create fixed assignments below instead.
        super().__init__(
            dataset,
            cue_proportion=cue_proportion,
            randomize_cue=False,
            randomize_img=False,
        )

        self.condition = condition
        self.image_indices = np.asarray(image_indices, dtype=np.int64)
        self.targets = np.asarray(dataset.targets, dtype=np.int64)
        size = len(dataset)

        # Separate random streams keep assignments comparable across
        # conditions when using the same condition_seed.
        mask_rng = np.random.default_rng(condition_seed)
        cue_rng = np.random.default_rng(condition_seed + 1)
        image_rng = np.random.default_rng(condition_seed + 2)

        self.cue_assigned = np.zeros(size, dtype=bool)

        if condition != "NC":
            # Assign the requested proportion separately within each class.
            for class_id in range(10):
                positions = np.flatnonzero(self.targets == class_id)
                positions = mask_rng.permutation(positions)
                count = int(round(cue_proportion * len(positions)))
                self.cue_assigned[positions[:count]] = True

        # -1 means no cue was assigned.
        self.cue_labels = np.full(size, -1, dtype=np.int64)
        self.cue_labels[self.cue_assigned] = (
            self.targets[self.cue_assigned]
        )

        if condition == "RC":
            randomized_labels = cue_rng.integers(0, 10, size=size)
            self.cue_labels[self.cue_assigned] = (
                randomized_labels[self.cue_assigned]
            )

        self.replacement_positions = np.arange(size, dtype=np.int64)
        if condition == "RI":
            # Replacement images come only from this selected partition.
            self.replacement_positions = image_rng.integers(
                0, size, size=size
            )

        # Original CIFAR-10 IDs of the actual source images.
        self.replacement_indices = self.image_indices[
            self.replacement_positions
        ]

    def __getitem__(self, position):
        source_position = int(self.replacement_positions[position])
        image, _ = self.dataset[source_position]

        # RI retains the original target, not the replacement image's label.
        target = int(self.targets[position])

        if self.cue_assigned[position]:
            cue_label = int(self.cue_labels[position])

            # Inherited from the authors' boxDataset.
            mask = self.get_box(torch.zeros_like(image), cue_label)
            image = mask + (mask == 0).all(dim=0) * image

        return image, target

    def prediction_metadata(self):
        """Arrays to save alongside predictions from an unshuffled loader."""
        return {
            "image_indices": self.image_indices.copy(),
            "y_true": self.targets.copy(),
            "cue_assigned": self.cue_assigned.copy(),
            "cue_labels": self.cue_labels.copy(),
            "replacement_indices": self.replacement_indices.copy(),
        }


def get_split_loader(
    split,
    condition="NC",
    cue_proportion=0.9,
    split_file="splits/cifar10_split_seed0.npz",
    data_dir="./datasets/cifar10",
    batch_size=256,
    num_workers=4,
    shuffle=None,
    condition_seed=0,
    loader_seed=0,
):
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split: {split}")
    if condition not in VALID_CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    if not 0 <= cue_proportion <= 1:
        raise ValueError("cue_proportion must be between 0 and 1")

    is_training_partition = split != "test"

    base = CIFAR10(
        root=data_dir,
        train=is_training_partition,
        download=True,
        transform=syndata.get_transform("nocue"),
    )

    if split == "test":
        image_indices = np.arange(len(base), dtype=np.int64)
    else:
        with np.load(Path(split_file), allow_pickle=False) as saved:
            original_labels = np.asarray(base.targets, dtype=np.int64)
            if not np.array_equal(saved["train_labels"], original_labels):
                raise ValueError("Split file does not match this dataset")
            image_indices = saved[split].astype(np.int64, copy=True)

    # Restrict the underlying dataset BEFORE creating cue conditions.
    # This preserves torchvision's .classes and .targets attributes.
    base.data = base.data[image_indices].copy()
    base.targets = np.asarray(base.targets)[image_indices].tolist()

    dataset = FixedConditionDataset(
        dataset=base,
        image_indices=image_indices,
        condition=condition,
        cue_proportion=cue_proportion,
        condition_seed=condition_seed,
    )
    dataset.source_partition = (
        "train" if is_training_partition else "test"
    )

    if shuffle is None:
        shuffle = split not in {"validation", "test"}

    if split in {"validation", "test"} and shuffle:
        raise ValueError(
            "Validation/test loaders must not shuffle: "
            "predictions must align with saved image indices."
        )

    generator = torch.Generator()
    generator.manual_seed(loader_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        generator=generator,
        drop_last=False,
    )