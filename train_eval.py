from __future__ import annotations

import argparse
import copy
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

from hybrid_net import (
    CNNBackbone,
    ClassicalTwinCNN,
    HybridMNISTClassifier,
    assert_backbones_equal,
)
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


def _get_grad_target(model: nn.Module) -> tuple[str, torch.Tensor]:
    if hasattr(model, "qnn"):
        return "qnn.weight", model.qnn.weight
    if hasattr(model, "twin_hidden"):
        return "twin_hidden.weight", model.twin_hidden.weight
    raise ValueError("Model has no known grad target")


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
    grad_norms: list[float] = []
    grad_name, grad_param = _get_grad_target(model)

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

        g = grad_param.grad
        if g is None:
            raise RuntimeError(f"{grad_name} grad is None during training")
        grad_norms.append(float(g.detach().norm().item()))

        optimizer.step()
        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total += int(x.size(0))

    return {
        "loss": total_loss / max(total, 1),
        "accuracy": total_correct / max(total, 1),
        "count": total,
        "grad_check": grad_check,
        "grad_norm_name": grad_name,
        "grad_norm_avg": float(sum(grad_norms) / max(len(grad_norms), 1)),
        "grad_norms_per_batch": grad_norms,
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
    p.add_argument("--phase", choices=["phase2", "phase3"], default="phase2")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.phase == "phase2":
        run_phase2(args)
    elif args.phase == "phase3":
        run_phase3(args)
    else:
        raise ValueError(f"Unsupported phase: {args.phase}")


def param_summary(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    quantum = 0
    if hasattr(model, "qnn") and hasattr(model.qnn, "weight"):
        quantum = int(model.qnn.weight.numel())
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "quantum_params": int(quantum),
        "classical_params": int(trainable - quantum),
    }


def run_single_model(
    model: nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    seed: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> dict:
    set_seeds(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    grad_name, _ = _get_grad_target(model)
    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "epoch_seconds": [],
        "grad_norm_avg_per_epoch": [],
        "grad_norm_name": grad_name,
        "grad_check_first_batch": None,
    }
    t0_total = time.perf_counter()
    for epoch in range(1, epochs + 1):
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
        history["grad_norm_avg_per_epoch"].append(train_stats["grad_norm_avg"])
        print(
            f"[{model_name} seed={seed}] epoch={epoch:02d}/{epochs} "
            f"train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} "
            f"val_acc={val_stats['accuracy']:.4f} grad_norm_avg({grad_name})={train_stats['grad_norm_avg']:.6f} "
            f"time_s={epoch_sec:.2f}"
        )
    test_stats = final_test_evaluation(model, test_loader, criterion, device)
    wall_seconds = time.perf_counter() - t0_total
    print(
        f"[{model_name} seed={seed}] final_test (once): loss={test_stats['loss']:.4f} "
        f"acc={test_stats['accuracy']:.4f} count={test_stats['count']} wall_s={wall_seconds:.2f}"
    )
    return {
        "model": model_name,
        "seed": seed,
        "param_summary": param_summary(model),
        "history": history,
        "final_test": test_stats,
        "wall_seconds": wall_seconds,
    }


def _mean_std(values: list[float]) -> dict:
    arr = np.array(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "values": [float(v) for v in values],
    }


def plot_phase3(results: dict, out_prefix: Path) -> None:
    seeds = results["config"]["seeds"]
    epochs = list(range(1, results["config"]["epochs"] + 1))

    # Val loss mean+/-std
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ["hybrid", "twin"]:
        runs = results["runs"][name]
        mat = np.array([r["history"]["val_loss"] for r in runs], dtype=float)
        mean = mat.mean(axis=0)
        std = mat.std(axis=0)
        ax.plot(epochs, mean, label=f"{name} mean")
        ax.fill_between(epochs, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Val loss")
    ax.set_title("Phase 3: Val loss (mean ± std across seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_val_loss_mean_std.png"), dpi=150)
    plt.close(fig)

    # Grad norm curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in ["hybrid", "twin"]:
        for run in results["runs"][name]:
            y = run["history"]["grad_norm_avg_per_epoch"]
            label = f"{name} seed={run['seed']}"
            ax.plot(epochs, y, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Avg grad L2 norm")
    ax.set_title("Phase 3: grad-norm curves (qnn.weight vs twin_hidden.weight)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_prefix.with_name(out_prefix.name + "_grad_norms.png"), dpi=150)
    plt.close(fig)


def run_phase3(args: argparse.Namespace) -> dict:
    seeds = [0, 1, 2]
    device = torch.device("cpu")
    epochs = 6 if args.quick else 12
    n_train = 64 if args.quick else args.n_train
    n_val = 16 if args.quick else 100
    n_test = 32 if args.quick else 200
    batch_size = 8 if args.quick else args.batch_size

    print("Phase 3 config:")
    print(json.dumps({
        "seeds": seeds,
        "epochs": epochs,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
        "batch_size": batch_size,
        "lr": args.lr,
        "quick": args.quick,
    }, indent=2))

    runs = {"hybrid": [], "twin": []}
    for seed in seeds:
        set_seeds(seed)
        loaders = get_mnist_loaders(
            digits=(0, 1),
            n_train=n_train,
            n_val=n_val,
            n_test=n_test,
            batch_size=batch_size,
            seed=seed,
            quick=False,  # we control sizes explicitly
        )
        train_loader, val_loader, test_loader = loaders["train"], loaders["val"], loaders["test"]
        data_config = loaders["config"]

        backbone = CNNBackbone(n_features=2)
        # build both models from identical backbone weights
        hybrid = HybridMNISTClassifier(n_qubits=2, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
        twin = ClassicalTwinCNN(n_features=2, backbone=copy.deepcopy(backbone)).to(device)
        # force-identical shared backbone check
        assert_backbones_equal(hybrid, twin)

        if seed == seeds[0]:
            h_params = param_summary(hybrid)
            t_params = param_summary(twin)
            print("param_counts:")
            print(json.dumps({"hybrid": h_params, "twin": t_params}, indent=2))
            print(f"quantum_weights_listed_separately: hybrid.qnn.weight numel={h_params['quantum_params']}")

        print(f"=== seed {seed} data config: n_train={data_config['n_train']} n_val={data_config['n_val']} n_test={data_config['n_test']} ===")
        hybrid_run = run_single_model(
            hybrid, "hybrid", train_loader, val_loader, test_loader,
            seed=seed, epochs=epochs, lr=args.lr, device=device,
        )
        # re-use same split/seed for twin
        twin_run = run_single_model(
            twin, "twin", train_loader, val_loader, test_loader,
            seed=seed, epochs=epochs, lr=args.lr, device=device,
        )
        runs["hybrid"].append(hybrid_run)
        runs["twin"].append(twin_run)

    summary = {}
    for name in ["hybrid", "twin"]:
        summary[name] = {
            "final_test_accuracy": _mean_std([r["final_test"]["accuracy"] for r in runs[name]]),
            "final_train_loss": _mean_std([r["history"]["train_loss"][-1] for r in runs[name]]),
            "final_val_loss": _mean_std([r["history"]["val_loss"][-1] for r in runs[name]]),
            "wall_seconds": _mean_std([r["wall_seconds"] for r in runs[name]]),
        }

    per_seed_table = []
    for i, seed in enumerate(seeds):
        per_seed_table.append({
            "seed": seed,
            "hybrid_test_acc": runs["hybrid"][i]["final_test"]["accuracy"],
            "twin_test_acc": runs["twin"][i]["final_test"]["accuracy"],
            "hybrid_final_train_loss": runs["hybrid"][i]["history"]["train_loss"][-1],
            "twin_final_train_loss": runs["twin"][i]["history"]["train_loss"][-1],
            "hybrid_final_val_loss": runs["hybrid"][i]["history"]["val_loss"][-1],
            "twin_final_val_loss": runs["twin"][i]["history"]["val_loss"][-1],
            "hybrid_wall_s": runs["hybrid"][i]["wall_seconds"],
            "twin_wall_s": runs["twin"][i]["wall_seconds"],
        })

    results = {
        "phase": "phase3_classical_twin_gradient_audit",
        "config": {
            "seeds": seeds,
            "epochs": epochs,
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "batch_size": batch_size,
            "lr": args.lr,
            "quick": args.quick,
            "device": str(device),
            "note": "hybrid and twin share identical initial backbone per seed; same data split per seed",
        },
        "runs": runs,
        "summary_mean_std": summary,
        "per_seed_table": per_seed_table,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if args.quick else ""
    metrics_path = out_dir / f"phase3_metrics{suffix}.json"
    plot_prefix = out_dir / f"phase3{suffix}"
    save_json(results, metrics_path)
    plot_phase3(results, plot_prefix)

    print("per_seed_table:")
    print(json.dumps(per_seed_table, indent=2))
    print("summary_mean_std:")
    print(json.dumps(summary, indent=2))
    print(f"saved_metrics={metrics_path}")
    print(f"saved_plots={plot_prefix}_val_loss_mean_std.png , {plot_prefix}_grad_norms.png")
    return results

if __name__ == "__main__":
    main()
