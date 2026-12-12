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

import copy
import mech_fine_tuning as authors_ft

class NoOpScheduler:
    def step(self):
        pass

class OptimizerWithSchedule:
    def __init__(self, optimizer, scheduler):
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.update_count = 0

    @property
    def param_groups(self):
        return self.optimizer.param_groups

    def zero_grad(self, *args, **kwargs):
        return self.optimizer.zero_grad(*args, **kwargs)

    def step(self):
        result = self.optimizer.step()
        self.scheduler.step()
        self.update_count += 1
        return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="runs/split0/pretrain/seed0/final.pth",
    )
    parser.add_argument(
        "--split-file",
        default="splits/cifar10_split_seed0.npz",
    )
    parser.add_argument("--data-dir", default="./datasets/cifar10")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--n-clean",
        type=int,
        choices=[2500, 5000, 10000, 20000],
        default=2500,
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--n-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--condition-seed", type=int, default=0)
    parser.add_argument("--eval-cue-proportion", type=float, default=0.9)
    parser.add_argument(
        "--method",
        choices=["naive_ft", "CBFT"],
        default="naive_ft",
    )
    parser.add_argument("--replication", action="store_true",
                        help="Use the 47,500/2,500 split and final epoch checkpoints")
    args = parser.parse_args()

    if args.n_epochs < 1 or args.lr <= 0:
        raise ValueError("Epochs and learning rate must be positive.")

    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    split_hash = hashlib.sha256(
        Path(args.split_file).read_bytes()
    ).hexdigest()

    # Check that pretraining used the same partition file.
    pretrain_config = json.loads(
        (checkpoint.parent / "config.json").read_text(encoding="utf-8")
    )
    if pretrain_config["split_sha256"] != split_hash:
        raise ValueError("Pretraining and fine-tuning split files differ.")
    if pretrain_config["model"] != "res18":
        raise ValueError("This script expects a ResNet-18 checkpoint.")

    if args.replication:
        from replication_split import verify
        verify(args.split_file, args.seed)
        if args.n_clean != 2500 or not pretrain_config.get("replication"):
            raise ValueError("Replication requires 2,500 clean images and a replication checkpoint")

    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} is not empty. Choose a new output directory."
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

    common = {
        "split_file": args.split_file,
        "data_dir": args.data_dir,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "condition_seed": args.condition_seed,
        "loader_seed": args.seed,
    }

    train_loader = get_split_loader(
        f"finetune_{args.n_clean}",
        condition="NC",
        **common,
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

    assert len(train_loader.dataset) == args.n_clean
    assert not train_loader.dataset.cue_assigned.any()

    cue_loader = None

    if args.method == "CBFT":
        # Reproduce the cue assignment used during pretraining.
        cue_common = {
            **common,
            "condition_seed": pretrain_config["condition_seed"],
        }
        cue_loader = get_split_loader(
            "pretrain",
            condition="C",
            cue_proportion=pretrain_config["cue_proportion"],
            **cue_common,
        )

        clean_ids = set(train_loader.dataset.image_indices.tolist())
        cue_ids = set(cue_loader.dataset.image_indices.tolist())

        assert len(cue_loader.dataset) == (47500 if args.replication else 25000)
        assert clean_ids.isdisjoint(cue_ids)

        # The authors' CBFT uses zip(clean_loader, cue_loader).
        # Ensure it cannot truncate the clean-data epoch.
        assert len(cue_loader) >= len(train_loader)

        print(
            f"CBFT data: {len(train_loader.dataset)} clean images; "
            f"{len(cue_loader.dataset)} images in the cue pool"
        )

    model = create_model("res18", num_classes=10)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu")
    )
    model.to(device)

    # Fresh optimizer: do not reuse pretraining optimizer state.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=1e-4,
    )

    updates_per_batch = 2 if args.method == "CBFT" else 1
    total_steps = (
        args.n_epochs * len(train_loader) * updates_per_batch
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=0.0,
    )

    scheduled_optimizer = None

    if args.method == "CBFT":
        # The authors' CBFT function accesses these module-level objects.
        authors_ft.net_c = copy.deepcopy(model).eval()
        for parameter in authors_ft.net_c.parameters():
            parameter.requires_grad_(False)

        authors_ft.net_nc = model
        authors_ft.net_interpolated = copy.deepcopy(model).train()

        scheduled_optimizer = OptimizerWithSchedule(
            optimizer, scheduler
        )
        authors_ft.optimizer_nc = scheduled_optimizer

        # Our wrapper advances the schedule after each optimizer update.
        authors_ft.lr_scheduler = NoOpScheduler()

    config = {
        **vars(args),
        "method": args.method,
        "model": "res18",
        "dataset": "CIFAR10",
        "split_sha256": split_hash,
        "pretrained_checkpoint_sha256": hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest(),
        "selection_rule": "final_epoch" if args.replication else "mean_validation_NC_RC",
        "optimizer": "SGD",
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "schedule": "cosine_per_optimizer_step",
        "total_optimizer_steps": total_steps,
        "torch_version": str(torch.__version__),
                "updates_per_batch": updates_per_batch,
        "cue_pool_images": (
            len(cue_loader.dataset) if cue_loader is not None else 0
        ),
        "pretraining_cue_proportion": pretrain_config["cue_proportion"],
        "pretraining_condition_seed": pretrain_config["condition_seed"],
    }
    if args.method == "CBFT":
        config["cbft"] = {
            "invariance_weight": 1.0,
            "loss_margin": 1.0,
            "warmup_epochs": 1,
            "implementation": "mech_fine_tuning.CBFT",
            "scheduler_override": "cosine_after_each_optimizer_update",
        }
    (output / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    best_score = float("-inf")
    best_epoch = None

    for epoch in range(1, args.n_epochs + 1):
        starting_lr = optimizer.param_groups[0]["lr"]

        if args.method == "CBFT":
            previous_updates = scheduled_optimizer.update_count

            # The original function expects zero-based epoch numbering.
            _, clean_train_accuracy = authors_ft.CBFT(
                dataloader_cue=cue_loader,
                dataloader_nocue=train_loader,
                epoch=epoch - 1,
                lambd=1.0,
                warmup_epochs=1,
                loss_margin=1.0,
            )

            actual_updates = (
                scheduled_optimizer.update_count - previous_updates
            )
            expected_updates = 2 * len(train_loader)
            assert actual_updates == expected_updates, (
                f"Expected {expected_updates} optimizer updates, "
                f"got {actual_updates}"
            )

            # CBFT has multiple objectives, so don't label one of them
            # as a single cross-entropy training loss.
            train_loss = None
            train_accuracy = float(clean_train_accuracy)

        else:
            model.train()
            loss_sum = 0.0
            correct = 0
            total = 0

            progress = tqdm(
                train_loader,
                desc=f"Fine-tuning {epoch}/{args.n_epochs}",
            )

            for images, targets in progress:
                images = images.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                optimizer.step()
                scheduler.step()

                count = targets.numel()
                loss_sum += loss.item() * count
                correct += (
                    logits.argmax(dim=1) == targets
                ).sum().item()
                total += count

                progress.set_postfix(
                    loss=f"{loss_sum / total:.4f}",
                    accuracy=f"{100.0 * correct / total:.2f}",
                )

            train_loss = loss_sum / total
            train_accuracy = 100.0 * correct / total

        validation = {
            condition: evaluate(model, loader, device)
            for condition, loader in val_loaders.items()
        }
        score = (
            validation["NC"]["accuracy"]
            + validation["RC"]["accuracy"]
        ) / 2.0 if validation else None

        # Strict comparison resolves ties in favor of the earlier epoch.
        if score is not None and score > best_score:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), output / "best.pth")

        record = {
            "epoch": epoch,
            "starting_lr": starting_lr,
            "ending_lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation": validation,
            "selection_score": score,
        }
        with (output / "history.jsonl").open(
            "a", encoding="utf-8"
        ) as file:
            file.write(json.dumps(record) + "\n")

        if validation:
            print(
                f"Validation NC: {validation['NC']['accuracy']:.2f}% | "
                f"RC: {validation['RC']['accuracy']:.2f}% | "
                f"Best epoch: {best_epoch}"
            )

    torch.save(model.state_dict(), output / "final.pth")

    if args.replication:
        summary = {"selected_epoch": args.n_epochs, "test_evaluated": False}
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        return

    # Save predictions from the SELECTED checkpoint, not necessarily final.
    model.load_state_dict(
        torch.load(output / "best.pth", map_location=device)
    )
    selected_validation = {
        condition: evaluate(
            model,
            loader,
            device,
            prediction_path=(
                output / "validation_predictions" / f"{condition}.npz"
            ),
        )
        for condition, loader in val_loaders.items()
    }

    summary = {
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "selected_validation": selected_validation,
        "test_evaluated": False,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"\nSaved selected checkpoint: {output / 'best.pth'}")
    print(f"Selected epoch: {best_epoch}")
    print("No test-set evaluation was performed.")


if __name__ == "__main__":
    main()