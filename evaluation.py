from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import SequentialSampler


@torch.no_grad()
def evaluate(model, loader, device, prediction_path=None):
    if prediction_path is not None:
        if not isinstance(loader.sampler, SequentialSampler):
            raise ValueError("Prediction saving requires an unshuffled loader.")

    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    targets_saved = []
    predictions_saved = []
    probabilities_saved = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        logits = model(images)
        predictions = logits.argmax(dim=1)

        total_loss += F.cross_entropy(
            logits, targets, reduction="sum"
        ).item()
        correct += (predictions == targets).sum().item()
        total += targets.numel()

        if prediction_path is not None:
            targets_saved.append(targets.cpu().numpy())
            predictions_saved.append(predictions.cpu().numpy())
            probabilities_saved.append(
                logits.softmax(dim=1).cpu().numpy()
            )

    if total == 0:
        raise ValueError("Evaluation loader is empty.")

    metrics = {
        "loss": total_loss / total,
        "accuracy": 100.0 * correct / total,
        "n_images": total,
    }

    if prediction_path is not None:
        metadata = loader.dataset.prediction_metadata()
        y_true = np.concatenate(targets_saved)

        if not np.array_equal(y_true, metadata["y_true"]):
            raise ValueError("Predictions do not align with image metadata.")

        path = Path(prediction_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            path,
            **metadata,
            y_pred=np.concatenate(predictions_saved),
            probabilities=np.concatenate(probabilities_saved),
            source_partition=np.asarray(
                loader.dataset.source_partition
            ),
            condition=np.asarray(loader.dataset.condition),
        )

    return metrics