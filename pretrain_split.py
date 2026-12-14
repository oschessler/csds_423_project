import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evaluation import evaluate
from models import create_model
from split_data import get_split_loader


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split-file",
        default="splits/cifar10_split_seed0.npz",
    )
    parser.add_argument("--data-dir", default="./datasets/cifar10")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--condition-seed", type=int, default=0)
    parser.add_argument("--n-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--cue-proportion", type=float, default=0.9)
    parser.add_argument("--eval-cue-proportion", type=float, default=0.9)
    parser.add_argument("--replication", action="store_true",
                        help="Use the 47,500/2,500 split and final epoch checkpoints")
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--author-loader", action="store_true",
                        help="Use the original box-cue assignment and shuffled loader on the replication split")
    diagnostic.add_argument("--author-component", choices=("cue", "shuffle"),
                            help="Use just one component of the original loader")
    args = parser.parse_args()
    if (args.author_loader or args.author_component) and not args.replication:
        parser.error("loader diagnostics require --replication")

    if args.n_epochs < 1:
        raise ValueError("n-epochs must be at least 1")

    if args.replication:
        from replication_split import verify
        verify(args.split_file, args.seed)

    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} is not empty. Use a new output directory."
        )
    output.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    common = {
        "split_file": args.split_file,
        "data_dir": args.data_dir,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "condition_seed": args.condition_seed,
        "loader_seed": args.seed,
    }

    if args.author_loader or args.author_component == "cue":
        from syndata import get_dataloader
        with np.load(args.split_file, allow_pickle=False) as split:
            indices = split["pretrain"]
        # Match the original CIFAR order before the authors' sampler shuffles it.
        train_loader = get_dataloader(
            load_type="train", base_dataset="CIFAR10", cue_type="box",
            cue_proportion=args.cue_proportion, batch_size=args.batch_size,
            data_dir=str(Path(args.data_dir).parent), subset_ids=np.sort(indices) if args.author_loader else indices,
        )
        if args.author_component == "cue":
            # Original replication order: saved split positions + dedicated RNG.
            train_loader = torch.utils.data.DataLoader(
                train_loader.dataset, batch_size=args.batch_size, shuffle=True,
                generator=torch.Generator().manual_seed(args.seed),
                num_workers=args.num_workers,
            )
    else:
        train_loader = get_split_loader(
            "pretrain",
            condition="C",
            cue_proportion=args.cue_proportion,
            **common,
        )
        if args.author_component == "shuffle":
            # Keep each image's replication cue, but expose images in CIFAR order
            # and shuffle via the global torch RNG, just as in diagnostic C.
            dataset = train_loader.dataset
            ordered = torch.utils.data.Subset(dataset, np.argsort(dataset.image_indices))
            train_loader = torch.utils.data.DataLoader(
                ordered, batch_size=args.batch_size, shuffle=True, num_workers=4,
            )
    val_loaders = {} if args.replication else {
        condition: get_split_loader(
            "validation",
            condition=condition,
            cue_proportion=args.eval_cue_proportion,
            **common,
        )
        for condition in ("NC", "RC")
    }

    assert len(train_loader.dataset) == (47500 if args.replication else 25000)
    assert all(len(loader.dataset) == 5000
               for loader in val_loaders.values())

    model = create_model("res18", num_classes=10).to(device)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.1,
        momentum=0.9,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=40,
        gamma=0.1,
    )

    config = {
        **vars(args),
        "model": "res18",
        "dataset": "CIFAR10",
        "pretrain_images": len(train_loader.dataset),
        "validation_images": 0 if args.replication else 5000,
        "checkpoint_rule": "final_epoch",
        "optimizer": "SGD",
        "initial_lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "lr_step_size": 40,
        "lr_gamma": 0.1,
        "torch_version": str(torch.__version__),
        "split_sha256": hashlib.sha256(
            Path(args.split_file).read_bytes()
        ).hexdigest(),
    }
    (output / "config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    for epoch in range(1, args.n_epochs + 1):
        model.train()
        loss_sum = 0.0
        correct = 0
        total = 0
        current_lr = optimizer.param_groups[0]["lr"]

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{args.n_epochs}",
        )
        for images, targets in progress:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

            count = targets.numel()
            loss_sum += loss.item() * count
            correct += (logits.argmax(dim=1) == targets).sum().item()
            total += count

            progress.set_postfix(
                loss=f"{loss_sum / total:.4f}",
                accuracy=f"{100.0 * correct / total:.2f}",
            )

        validation = {}
        for condition, loader in val_loaders.items():
            # Save per-example validation predictions only at the end.
            prediction_path = (
                output / "validation_predictions" / f"{condition}.npz"
                if epoch == args.n_epochs else None
            )
            validation[condition] = evaluate(
                model,
                loader,
                device,
                prediction_path=prediction_path,
            )

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": loss_sum / total,
            "train_accuracy": 100.0 * correct / total,
            "validation": validation,
        }
        with (output / "history.jsonl").open(
            "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(record) + "\n")

        if validation:
            print(
                f"Validation NC: {validation['NC']['accuracy']:.2f}% | "
                f"RC: {validation['RC']['accuracy']:.2f}%"
            )
        scheduler.step()

    # Plain state_dict remains compatible with the authors' loading code.
    torch.save(model.state_dict(), output / "final.pth")
    print(f"\nSaved final checkpoint: {output / 'final.pth'}")
    print("No test-set evaluation was performed.")


if __name__ == "__main__":
    main()