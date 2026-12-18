from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from hybrid_net import HybridMNISTClassifier
from mnist_loader import get_mnist_loaders


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    try:
        from qiskit_machine_learning.utils import algorithm_globals

        algorithm_globals.random_seed = seed
    except Exception:
        pass


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == labels).float().mean().item())


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += float(loss.item()) * x.size(0)
            total_correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(x.size(0))
    return {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
        "count": total,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    do_grad_check: bool = False,
) -> dict:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    grad_check = None

    for batch_idx, (x, y) in enumerate(loader):
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()

        if do_grad_check and batch_idx == 0:
            grad = model.conv1.weight.grad
            assert grad is not None, "conv1.weight.grad is None (gradient did not flow back)"
            finite = bool(torch.isfinite(grad).all().item())
            nonzero = bool((grad.abs().sum().item() > 0.0))
            assert finite, "conv1.weight.grad contains non-finite values"
            assert nonzero, "conv1.weight.grad is all zeros (gradient did not flow back)"
            grad_check = {
                "exists": grad is not None,
                "finite": finite,
                "nonzero": nonzero,
                "l2_norm": float(grad.norm().item()),
                "max_abs": float(grad.abs().max().item()),
            }
            print(
                "first-batch conv1 grad check: "
                f"exists={grad_check['exists']} finite={grad_check['finite']} "
                f"nonzero={grad_check['nonzero']} l2_norm={grad_check['l2_norm']:.6f} "
                f"max_abs={grad_check['max_abs']:.6f}"
            )

        optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(x.size(0))

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
        "count": total,
        "grad_check": grad_check,
    }


def final_test_evaluation(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict:
    # Called exactly once after training ends.
    return evaluate(model, loader, criterion, device)


def plot_metrics(history: dict, out_path: Path) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="train_loss")
    axes[0].plot(epochs, history["val_loss"], label="val_loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["val_accuracy"], label="val_accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Validation Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_phase2(args: argparse.Namespace) -> dict:
    set_seeds(args.seed)
    device = torch.device("cpu")

    loaders = get_mnist_loaders(
        digits=(0, 1),
        n_train=args.n_train,
        n_val=100,
        n_test=200,
        batch_size=args.batch_size,
        seed=args.seed,
        quick=args.quick,
    )
    train_loader = loaders["train"]
    val_loader = loaders["val"]
    test_loader = loaders["test"]
    data_config = loaders["config"]

    model = HybridMNISTClassifier(n_qubits=2, qnn_seed=args.seed).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_seconds": [],
        "grad_check_first_batch": None,
    }

    print("Phase 2 config:")
    print(json.dumps({
        "mode": "quick" if args.quick else "full",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": data_config["batch_size"],
        "lr": args.lr,
        "n_train": data_config["n_train"],
        "n_val": data_config["n_val"],
        "n_test": data_config["n_test"],
        "digits": data_config["digits"],
    }, indent=2))

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device, do_grad_check=(epoch == 1)
        )
        val_stats = evaluate(model, val_loader, criterion, device)
        epoch_sec = time.perf_counter() - t0

        if epoch == 1:
            history["grad_check_first_batch"] = train_stats["grad_check"]

        history["train_loss"].append(train_stats["loss"])
        history["train_accuracy"].append(train_stats["accuracy"])
        history["val_loss"].append(val_stats["loss"])
        history["val_accuracy"].append(val_stats["accuracy"])
        history["epoch_seconds"].append(epoch_sec)

        print(
            f"epoch={epoch:02d}/{args.epochs} "
            f"train_loss={train_stats['loss']:.4f} "
            f"train_acc={train_stats['accuracy']:.4f} "
            f"val_loss={val_stats['loss']:.4f} "
            f"val_acc={val_stats['accuracy']:.4f} "
            f"time_s={epoch_sec:.2f}"
        )

    test_stats = final_test_evaluation(model, test_loader, criterion, device)
    print(
        "final_test (evaluated once): "
        f"loss={test_stats['loss']:.4f} acc={test_stats['accuracy']:.4f} count={test_stats['count']}"
    )

    results = {
        "phase": "phase2_binary_hybrid",
        "config": {
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": data_config["batch_size"],
            "lr": args.lr,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "digits": data_config["digits"],
            "n_train_total_pool": data_config["n_train_total_pool"],
            "n_train": data_config["n_train"],
            "n_val": data_config["n_val"],
            "n_test": data_config["n_test"],
            "quick": args.quick,
            "device": str(device),
            "model": "HybridMNISTClassifier(2-qubit ZZFeatureMap+RealAmplitudes+TorchConnector)",
        },
        "history": history,
        "final_test": test_stats,
    }

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    metrics_path = results_dir / f"phase2_metrics{suffix}.json"
    plot_path = results_dir / f"phase2_loss_accuracy{suffix}.png"
    save_json(results, metrics_path)
    plot_metrics(history, plot_path)
    print(f"saved_metrics={metrics_path}")
    print(f"saved_plot={plot_path}")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train/evaluate hybrid quantum-classical MNIST model")
    p.add_argument("--n-train", type=int, default=500)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--phase", choices=["phase2"], default="phase2")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.phase == "phase2":
        run_phase2(args)
    else:
        raise ValueError(f"Unsupported phase: {args.phase}")


if __name__ == "__main__":
    main()
