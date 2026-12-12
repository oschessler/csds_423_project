import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluation import evaluate
from models import create_model
from split_data import get_split_loader


def classification_metrics(y_true, y_pred, num_classes=10):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.shape != y_pred.shape or y_true.ndim != 1:
        raise ValueError("Labels and predictions must be aligned vectors.")
    if not (
        np.all((0 <= y_true) & (y_true < num_classes))
        and np.all((0 <= y_pred) & (y_pred < num_classes))
    ):
        raise ValueError("Invalid class labels.")

    # Rows = actual class; columns = predicted class.
    matrix = np.bincount(
        num_classes * y_true + y_pred,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    true_positive = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)

    precision = np.divide(
        true_positive,
        predicted_count,
        out=np.zeros(num_classes),
        where=predicted_count != 0,
    )
    recall = np.divide(
        true_positive,
        support,
        out=np.zeros(num_classes),
        where=support != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(num_classes),
        where=(precision + recall) != 0,
    )

    # All reported scores use percentages.
    return {
        "accuracy": 100.0 * true_positive.sum() / len(y_true),
        "macro_precision": 100.0 * precision.mean(),
        "macro_recall": 100.0 * recall.mean(),
        "macro_f1": 100.0 * f1.mean(),
        "per_class_precision": (100.0 * precision).tolist(),
        "per_class_recall": (100.0 * recall).tolist(),
        "per_class_f1": (100.0 * f1).tolist(),
        "support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
        "zero_division": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="runs/split0/seed0")
    parser.add_argument(
        "--output-dir", default="runs/split0/test_results_seed0"
    )
    parser.add_argument("--data-dir", default="./datasets/cifar10")
    parser.add_argument("--cue-proportion", type=float, default=0.9)
    parser.add_argument("--condition-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--replication", action="store_true",
                        help="Use the 47,500/2,500 split and final epoch checkpoints")
    args = parser.parse_args()

    root = Path(args.root)
    output = Path(args.output_dir)

    # Verify the whole grid before looking at any test results.
    budgets = (2500,) if args.replication else (2500, 5000, 10000, 20000)
    weights = "final.pth" if args.replication else "best.pth"
    epoch_key = "selected_epoch" if args.replication else "best_epoch"
    jobs = []
    missing = []

    for method in ("naive_ft", "CBFT"):
        rates = ("0.001", "0.01", "0.1")

        for budget in budgets:
            for lr in rates:
                relative = Path(method) / f"n{budget}" / f"lr{lr}"
                run = root / relative

                for filename in (weights, "config.json", "summary.json"):
                    if not (run / filename).is_file():
                        missing.append(str(run / filename))

                jobs.append((method, budget, lr, relative, run))

    if missing:
        raise FileNotFoundError(
            "Incomplete trial grid:\n" + "\n".join(missing)
        )

    pairs = set()
    for method, budget, lr, _, run in jobs:
        config = json.loads((run / "config.json").read_text())
        summary = json.loads((run / "summary.json").read_text())

        if (
            config["method"] != method
            or config["n_clean"] != budget
            or not np.isclose(config["lr"], float(lr))
            or config["model"] != "res18"
            or config["n_epochs"] != 20
        ):
            raise ValueError(f"Unexpected configuration: {run}")

        if args.replication:
            pairs.add((config["seed"], config["split_sha256"], config["pretrained_checkpoint_sha256"]))
            if len(pairs) != 1 or summary[epoch_key] != 20 or not config.get("replication"):
                raise ValueError(f"Unmatched replication trial: {run}")

        if not 1 <= summary[epoch_key] <= 20:
            raise ValueError(f"Invalid selected epoch: {run}")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} is not empty. Choose a new output directory "
            "to avoid overwriting results."
        )

    print(f"Verified all {len(jobs)} trial configurations.")

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Device:", device)

    # Construct once and reuse across every model.
    loaders = {
        condition: get_split_loader(
            "test",
            condition=condition,
            cue_proportion=args.cue_proportion,
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            condition_seed=args.condition_seed,
            loader_seed=0,
            shuffle=False,
        )
        for condition in ("NC", "C", "RC", "RI")
    }

    for loader in loaders.values():
        assert len(loader.dataset) == 10000
        assert loader.dataset.source_partition == "test"

    class_names = list(loaders["NC"].dataset.classes)

    output.mkdir(parents=True, exist_ok=True)
    settings = {
        **vars(args),
        "source_partition": "official_test",
        "n_images_per_condition": 10000,
        "conditions": ["NC", "C", "RC", "RI"],
        "class_names": class_names,
        "score_units": "percent",
        "confusion_matrix_orientation": "rows=true, columns=predicted",
        "checkpoint_selection": "final epoch" if args.replication else "previously selected on validation",
        "torch_version": str(torch.__version__),
    }
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )

    all_results = []

    for method, budget, lr, relative, run in jobs:
        checkpoint = run / weights
        summary = json.loads((run / "summary.json").read_text())
        config = json.loads((run / "config.json").read_text())

        model = create_model("res18", num_classes=10)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
        model.to(device)

        destination = output / relative
        destination.mkdir(parents=True, exist_ok=True)

        result = {
            "method": method,
            "n_clean": budget,
            "lr": float(lr),
            "training_seed": config["seed"],
            "selected_epoch": summary[epoch_key],
            "split_sha256": config["split_sha256"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest(),
            "conditions": {},
        }

        for condition, loader in loaders.items():
            prediction_path = destination / f"{condition}_predictions.npz"

            basic = evaluate(
                model,
                loader,
                device,
                prediction_path=prediction_path,
            )

            with np.load(prediction_path, allow_pickle=False) as saved:
                metrics = classification_metrics(
                    saved["y_true"], saved["y_pred"]
                )

            assert np.isclose(metrics["accuracy"], basic["accuracy"])
            metrics["loss"] = basic["loss"]
            metrics["n_images"] = basic["n_images"]
            result["conditions"][condition] = metrics

            print(
                f"{method:8s} n={budget:5d} lr={lr:5s} "
                f"{condition:2s} | "
                f"Accuracy={metrics['accuracy']:6.2f}% | "
                f"Macro-F1={metrics['macro_f1']:6.2f}%"
            )

        (destination / "metrics.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        all_results.append(result)

        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (output / "all_metrics.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )

    print(f"\nCompleted {len(all_results)} models × 4 conditions.")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()