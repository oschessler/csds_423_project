import numpy as np
import torch

from split_data import get_split_loader


def main():
    common = {
        "num_workers": 0,
        "batch_size": 16,
        "condition_seed": 0,
    }

    pretrain = get_split_loader(
        "pretrain", condition="C", cue_proportion=0.9, **common
    )
    clean = get_split_loader(
        "finetune_2500", condition="NC", **common
    )
    val = get_split_loader(
        "validation", condition="RC", cue_proportion=0.9, **common
    )

    assert len(pretrain.dataset) == 25000
    assert len(clean.dataset) == 2500
    assert len(val.dataset) == 5000

    pretrain_ids = set(pretrain.dataset.image_indices.tolist())
    clean_ids = set(clean.dataset.image_indices.tolist())
    val_ids = set(val.dataset.image_indices.tolist())

    assert pretrain_ids.isdisjoint(clean_ids)
    assert pretrain_ids.isdisjoint(val_ids)
    assert clean_ids.isdisjoint(val_ids)
    assert not clean.dataset.cue_assigned.any()

    # Exactly 2,250 cue assignments among 2,500 images in each class.
    for class_id in range(10):
        positions = pretrain.dataset.targets == class_id
        count = pretrain.dataset.cue_assigned[positions].sum()
        assert count == 2250

    # Recreating a loader must reproduce randomized cue assignments.
    val_again = get_split_loader(
        "validation", condition="RC", cue_proportion=0.9, **common
    )
    assert np.array_equal(
        val.dataset.cue_labels,
        val_again.dataset.cue_labels,
    )
    assert torch.equal(val.dataset[0][0], val_again.dataset[0][0])

    images, labels = next(iter(val))
    assert images.shape == (16, 3, 32, 32)
    assert torch.equal(
        labels,
        torch.as_tensor(val.dataset.targets[:16]),
    )

    metadata = val.dataset.prediction_metadata()
    assert all(len(values) == 5000 for values in metadata.values())

    print("PASS: Loader sizes match saved splits.")
    print("PASS: Pretraining, fine-tuning, and validation are disjoint.")
    print("PASS: Clean fine-tuning images have no assigned cues.")
    print("PASS: Pretraining has 90% cue assignment in every class.")
    print("PASS: Randomized validation cues are reproducible.")
    print("PASS: Validation labels align with prediction metadata.")
    print("Batch shape:", tuple(images.shape))


if __name__ == "__main__":
    main()