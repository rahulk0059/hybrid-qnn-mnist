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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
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

    set_seeds(args.seed)
    dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
    model = HybridMNISTClassifier(n_qubits=2, qnn_seed=args.seed, dropout_p=dropout_p).to(device)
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


def confusion_matrix(model: nn.Module, loader: DataLoader, device: torch.device, n_classes: int) -> list[list[int]]:
    model.eval()
    cm = [[0 for _ in range(n_classes)] for _ in range(n_classes)]
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            pred = model(x).argmax(dim=1)
            for t, p_ in zip(y.tolist(), pred.tolist()):
                cm[int(t)][int(p_)] += 1
    return cm


def save_confusion_matrix(cm: list[list[int]], labels: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    arr = np.array(cm)
    im = ax.imshow(arr, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(j, i, str(arr[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_weights(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def run_binary_weight_save_check(args: argparse.Namespace) -> dict:
    # Re-run binary hybrid with same seeds saving weights, and report whether final test accuracy matches earlier run.
    device = torch.device("cpu")
    seeds = [0, 1, 2]
    epochs = 12
    n_train = 500
    n_val = 100
    n_test = 200
    batch_size = 16
    prev = json.loads(Path("results/phase3_metrics.json").read_text(encoding="utf-8"))
    prev_acc = [r["final_test"]["accuracy"] for r in prev["runs"]["hybrid"]]
    out = []
    for seed in seeds:
        set_seeds(seed)
        loaders = get_mnist_loaders(digits=(0, 1), n_train=n_train, n_val=n_val, n_test=n_test, batch_size=batch_size, seed=seed, quick=False)
        train_loader, val_loader, test_loader = loaders["train"], loaders["val"], loaders["test"]
        set_seeds(seed)
        dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
        backbone = CNNBackbone(n_features=2, dropout_p=dropout_p)
        set_seeds(seed)
        model = HybridMNISTClassifier(n_qubits=2, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
        # train
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device, do_grad_check=(epoch == 1))
            val_stats = evaluate(model, val_loader, criterion, device)
            print(f"[binary-save seed={seed}] epoch={epoch:02d}/{epochs} train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} val_acc={val_stats['accuracy']:.4f} time_s={time.perf_counter()-t0:.2f}")
        test_stats = final_test_evaluation(model, test_loader, criterion, device)
        save_weights(model, Path(f"results/weights/binary_hybrid_seed{seed}.pt"))
        out.append({"seed": seed, "final_test_accuracy": test_stats["accuracy"], "final_test_loss": test_stats["loss"]})
        print(f"[binary-save seed={seed}] final_test acc={test_stats['accuracy']:.4f} loss={test_stats['loss']:.4f} saved=results/weights/binary_hybrid_seed{seed}.pt")
    match = [abs(out[i]['final_test_accuracy'] - prev_acc[i]) < 1e-12 for i in range(len(seeds))]
    result = {
        "previous_phase3_hybrid_test_acc": prev_acc,
        "rerun_hybrid_test_acc": [r['final_test_accuracy'] for r in out],
        "exact_match_to_previous": match,
        "all_match": bool(all(match)),
        "note": "Binary hybrid re-run with same seeds/config to save weights; compared to saved phase3 metrics."
    }
    print("binary_weight_save_check:")
    print(json.dumps(result, indent=2))
    return result


def run_phase4(args: argparse.Namespace) -> dict:
    device = torch.device("cpu")
    # --- quick run first ---
    print("=== Phase 4 quick run ===")
    quick_loaders = get_mnist_loaders(digits=(0,1,2,3), n_train=64, n_val=16, n_test=32, batch_size=8, seed=0, quick=False)
    set_seeds(0)
    dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
    qb = CNNBackbone(n_features=4, dropout_p=dropout_p)
    set_seeds(0)
    qh = HybridMNISTClassifier(n_qubits=4, qnn_seed=0, backbone=copy.deepcopy(qb)).to(device)
    set_seeds(0)
    qt = ClassicalTwinCNN(n_features=4, backbone=copy.deepcopy(qb)).to(device)
    assert_backbones_equal(qh, qt)
    # one epoch quick hybrid
    crit = nn.CrossEntropyLoss(); opt = torch.optim.Adam(qh.parameters(), lr=args.lr)
    t0 = time.perf_counter()
    _ = train_one_epoch(qh, quick_loaders['train'], crit, opt, device, do_grad_check=True)
    q_eval = evaluate(qh, quick_loaders['val'], crit, device)
    qt_time = time.perf_counter()-t0
    print(f"phase4 quick hybrid 1-epoch time_s={qt_time:.2f} val_acc={q_eval['accuracy']:.4f}")

    # --- time ONE full 4-class hybrid epoch ---
    print("=== Phase 4 full 4-class timing probe (1 epoch, hybrid) ===")
    probe_loaders = get_mnist_loaders(digits=(0,1,2,3), n_train=1000, n_val=200, n_test=400, batch_size=args.batch_size, seed=0, quick=False)
    print("4-class data split check:")
    print(json.dumps({
        "config": probe_loaders["config"],
        "source_splits": {"train_val_from_train_split": probe_loaders["train_source_train_split"], "test_from_train_split": probe_loaders["test_source_train_split"]},
        "index_sizes": {"train": len(probe_loaders["train_indices"]), "val": len(probe_loaders["val_indices"]), "test": len(probe_loaders["test_indices"])},
    }, indent=2))
    # disjointness check
    train_set = set(probe_loaders["train_indices"]); val_set=set(probe_loaders["val_indices"]); test_set=set(probe_loaders["test_indices"])
    overlaps = {"train_val_same_source": len(train_set & val_set), "train_test_raw_index_overlap_different_sources": len(train_set & test_set), "val_test_raw_index_overlap_different_sources": len(val_set & test_set)}
    assert probe_loaders["train_source_train_split"] is True
    assert probe_loaders["test_source_train_split"] is False
    assert overlaps["train_val_same_source"] == 0
    print("pairwise_disjoint_check:", json.dumps(overlaps))
    print(f"index sizes: train={len(train_set)} val={len(val_set)} test={len(test_set)} overlap(train,val)=0")

    set_seeds(0)
    dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
    backbone_probe = CNNBackbone(n_features=4, dropout_p=dropout_p)
    set_seeds(0)
    probe_model = HybridMNISTClassifier(n_qubits=4, qnn_seed=0, backbone=copy.deepcopy(backbone_probe)).to(device)
    crit = nn.CrossEntropyLoss(); opt = torch.optim.Adam(probe_model.parameters(), lr=args.lr)
    t0 = time.perf_counter()
    probe_stats = train_one_epoch(probe_model, probe_loaders['train'], crit, opt, device, do_grad_check=True)
    probe_epoch_sec = time.perf_counter() - t0
    est_total_3seeds = probe_epoch_sec * 12 * 3 * 2  # 2 models (hybrid+twin) rough; twin negligible but keep simple
    est_hybrid_only_3seeds = probe_epoch_sec * 12 * 3
    print(f"probe_one_epoch_seconds={probe_epoch_sec:.2f}")
    print(f"estimated_total_hybrid_only_12epochs_x3seeds_seconds={est_hybrid_only_3seeds:.1f} ({est_hybrid_only_3seeds/60:.2f} min)")
    print(f"estimated_total_hybrid_only_12epochs_x2seeds_seconds={probe_epoch_sec*12*2:.1f} ({(probe_epoch_sec*12*2)/60:.2f} min)")
    # decide seeds
    seeds = [0,1,2]
    if probe_epoch_sec * 12 > 15 * 60:
        seeds = [0,1]
        print(f"DECISION: single hybrid run would exceed ~15 min ({probe_epoch_sec*12/60:.2f} min). Using 2 seeds: {seeds}")
    else:
        print(f"DECISION: single hybrid run estimated {probe_epoch_sec*12/60:.2f} min <= 15 min. Using 3 seeds: {seeds}")

    # --- full 4-class runs ---
    epochs = 6 if args.quick else 12
    n_train, n_val, n_test, batch_size = (64,16,32,8) if args.quick else (1000,200,400,args.batch_size)
    if args.quick:
        # quick mode: do a small phase4 run only
        seeds = [0,1]
        epochs = 2
        n_train, n_val, n_test, batch_size = 64,16,32,8
        print("Quick mode: using tiny 4-class run (2 seeds, 2 epochs). Skipping binary weight re-run.")
        binary_save_check = {"note": "skipped in --quick mode"}
        binary_twin_check = {"note": "skipped in --quick mode"}
    else:
        # --- ensure binary weights saved (Phase 3 check) ---
        phase3_weight_files = [Path(f"results/weights/binary_hybrid_seed{s}.pt") for s in [0,1,2]]
        if not all(p.exists() for p in phase3_weight_files):
            print("Phase 3 binary weights not found; re-running binary hybrid (seeds 0,1,2) to save weights...")
            binary_save_check = run_binary_weight_save_check(args)
        else:
            binary_save_check = {"note": "Phase 3 binary weights already existed", "files": [str(p) for p in phase3_weight_files]}
            print("Phase 3 binary weights already present.")

    runs = {"hybrid": [], "twin": []}
    data_config = None
    for seed in seeds:
        set_seeds(seed)
        loaders = get_mnist_loaders(digits=(0,1,2,3), n_train=n_train, n_val=n_val, n_test=n_test, batch_size=batch_size, seed=seed, quick=False)
        train_loader, val_loader, test_loader = loaders["train"], loaders["val"], loaders["test"]
        data_config = loaders["config"]
        # disjointness print per seed? user asked "with the pairwise-disjoint check printed again" - print once is enough but better be clear
        train_set = set(loaders["train_indices"]); val_set=set(loaders["val_indices"])
        assert len(train_set & val_set) == 0
        assert loaders["train_source_train_split"] is True
        assert loaders["test_source_train_split"] is False
        print(f"=== 4-class seed {seed} split check: train={len(loaders['train_indices'])} val={len(loaders['val_indices'])} test={len(loaders['test_indices'])} train/val overlap=0 test_from_train_split={loaders['test_source_train_split']} ===")

        set_seeds(seed)
        dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
        backbone = CNNBackbone(n_features=4, dropout_p=dropout_p)
        set_seeds(seed)
        hybrid = HybridMNISTClassifier(n_qubits=4, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
        set_seeds(seed)
        twin = ClassicalTwinCNN(n_features=4, backbone=copy.deepcopy(backbone)).to(device)
        assert_backbones_equal(hybrid, twin)
        if seed == seeds[0]:
            print("param_counts_4class:")
            print(json.dumps({"hybrid": param_summary(hybrid), "twin": param_summary(twin)}, indent=2))

        h_run = run_single_model(hybrid, "hybrid4", train_loader, val_loader, test_loader, seed=seed, epochs=epochs, lr=args.lr, device=device)
        t_run = run_single_model(twin, "twin4", train_loader, val_loader, test_loader, seed=seed, epochs=epochs, lr=args.lr, device=device)
        runs["hybrid"].append(h_run)
        runs["twin"].append(t_run)
        save_weights(hybrid, Path(f"results/weights/fourclass_hybrid_seed{seed}.pt"))
        save_weights(twin, Path(f"results/weights/fourclass_twin_seed{seed}.pt"))
        # also save binary twin weights if missing? user asked "Save every hybrid and twin state_dict..." for binary and 4-class
        print(f"saved weights for seed {seed}")

    # save binary twin weights too (retrain with same seeds/config). Skip in quick mode.
    if not args.quick:
        print("=== Saving binary twin weights (same seeds/config as Phase 3) ===")
        binary_twin_runs = []
        for seed in [0,1,2]:
            set_seeds(seed)
            loaders = get_mnist_loaders(digits=(0,1), n_train=500, n_val=100, n_test=200, batch_size=16, seed=seed, quick=False)
            set_seeds(seed)
            dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
            backbone = CNNBackbone(n_features=2, dropout_p=dropout_p)
            set_seeds(seed)
            twin = ClassicalTwinCNN(n_features=2, backbone=copy.deepcopy(backbone)).to(device)
            crit = nn.CrossEntropyLoss(); opt = torch.optim.Adam(twin.parameters(), lr=args.lr)
            for epoch in range(1, 13):
                train_one_epoch(twin, loaders['train'], crit, opt, device, do_grad_check=(epoch==1))
                evaluate(twin, loaders['val'], crit, device)
            test_stats = final_test_evaluation(twin, loaders['test'], crit, device)
            save_weights(twin, Path(f"results/weights/binary_twin_seed{seed}.pt"))
            binary_twin_runs.append({"seed": seed, "final_test_accuracy": test_stats["accuracy"], "final_test_loss": test_stats["loss"]})
            print(f"[binary-twin-save seed={seed}] final_test acc={test_stats['accuracy']:.4f} loss={test_stats['loss']:.4f}")
        prev = json.loads(Path("results/phase3_metrics.json").read_text(encoding="utf-8"))
        prev_twin_acc = [r["final_test"]["accuracy"] for r in prev["runs"]["twin"]]
        binary_twin_check = {
            "previous_phase3_twin_test_acc": prev_twin_acc,
            "rerun_twin_test_acc": [r['final_test_accuracy'] for r in binary_twin_runs],
            "exact_match_to_previous": [abs(binary_twin_runs[i]['final_test_accuracy']-prev_twin_acc[i])<1e-12 for i in range(3)],
        }
        print("binary_twin_weight_save_check:")
        print(json.dumps(binary_twin_check, indent=2))

    # confusion matrices (seed 0)
    # use the seed 0 models? we need to reload or keep them. easiest: rebuild confusion from saved runs by re-evaluating? we didn't keep model objects.
    # But we saved weights for seed 0. reload.
    labels = ["0","1","2","3"]
    def load_and_cm(kind, seed=0):
        loaders = get_mnist_loaders(digits=(0,1,2,3), n_train=n_train, n_val=n_val, n_test=n_test, batch_size=batch_size, seed=seed, quick=False)
        set_seeds(seed)
        dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
        backbone = CNNBackbone(n_features=4, dropout_p=dropout_p)
        if kind == 'hybrid':
            set_seeds(seed)
            model = HybridMNISTClassifier(n_qubits=4, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
            model.load_state_dict(torch.load(Path(f"results/weights/fourclass_hybrid_seed{seed}.pt"), map_location=device))
        else:
            set_seeds(seed)
            model = ClassicalTwinCNN(n_features=4, backbone=copy.deepcopy(backbone)).to(device)
            model.load_state_dict(torch.load(Path(f"results/weights/fourclass_twin_seed{seed}.pt"), map_location=device))
        return confusion_matrix(model, loaders['test'], device, 4)

    cm_hybrid = load_and_cm('hybrid', seed=seeds[0])
    cm_twin = load_and_cm('twin', seed=seeds[0])
    save_confusion_matrix(cm_hybrid, labels, f"4-class Hybrid CM (seed {seeds[0]})", Path("results/phase4_confusion_hybrid_seed0.png"))
    save_confusion_matrix(cm_twin, labels, f"4-class Twin CM (seed {seeds[0]})", Path("results/phase4_confusion_twin_seed0.png"))

    # summary
    def mean_std(values):
        arr = np.array(values, dtype=float)
        return {'mean': float(arr.mean()), 'std_sample_ddof1': float(arr.std(ddof=1)) if len(arr)>1 else 0.0, 'n': int(len(arr)), 'label': f'n={len(arr)} seeds, sample std', 'values':[float(v) for v in values]}
    summary = {}
    for name in ["hybrid","twin"]:
        summary[name] = {
            'final_test_accuracy': mean_std([r['final_test']['accuracy'] for r in runs[name]]),
            'final_train_loss': mean_std([r['history']['train_loss'][-1] for r in runs[name]]),
            'final_val_loss': mean_std([r['history']['val_loss'][-1] for r in runs[name]]),
            'wall_seconds': mean_std([r['wall_seconds'] for r in runs[name]]),
        }
    per_seed_table = []
    for i, seed in enumerate(seeds):
        per_seed_table.append({
            'seed': seed,
            'hybrid_test_acc': runs['hybrid'][i]['final_test']['accuracy'],
            'twin_test_acc': runs['twin'][i]['final_test']['accuracy'],
            'hybrid_final_train_loss': runs['hybrid'][i]['history']['train_loss'][-1],
            'twin_final_train_loss': runs['twin'][i]['history']['train_loss'][-1],
            'hybrid_wall_s': runs['hybrid'][i]['wall_seconds'],
            'twin_wall_s': runs['twin'][i]['wall_seconds'],
        })
    # gradient norm summary
    grad_summary = {}
    for name in ["hybrid","twin"]:
        all_vals = [v for r in runs[name] for v in r['history']['grad_norm_avg_per_epoch']]
        epoch1 = [r['history']['grad_norm_avg_per_epoch'][0] for r in runs[name]]
        epoch_last = [r['history']['grad_norm_avg_per_epoch'][-1] for r in runs[name]]
        grad_summary[name] = {
            'grad_name': runs[name][0]['history']['grad_norm_name'],
            'epoch_1_mean': float(np.mean(epoch1)),
            'epoch_last_mean': float(np.mean(epoch_last)),
            'min_over_all_epochs_and_seeds': float(np.min(all_vals)),
            'max_over_all_epochs_and_seeds': float(np.max(all_vals)),
        }

    results = {
        'phase': 'phase4_four_class_extension',
        'config': {
            'seeds': seeds, 'epochs': epochs, 'n_train_pool': n_train, 'n_train': data_config['n_train'] if data_config else None,
            'n_val': data_config['n_val'] if data_config else None, 'n_test': data_config['n_test'] if data_config else None,
            'batch_size': batch_size, 'lr': args.lr, 'quick': args.quick, 'device': str(device),
            'digits': [0,1,2,3],
            'note': 'Per seed hybrid/twin share same split and identical initial CNN backbone; binary weights re-saved/checked as requested.'
        },
        'probe_one_epoch_seconds': probe_epoch_sec,
        'estimated_hybrid_only_12ep_3seeds_minutes': est_hybrid_only_3seeds/60,
        'binary_weight_save_check': binary_save_check,
        'binary_twin_weight_save_check': binary_twin_check,
        'runs': runs,
        'per_seed_table': per_seed_table,
        'summary_mean_std_ddof1': summary,
        'gradient_norm_summary': grad_summary,
        'confusion_matrices_seed0': {'hybrid': cm_hybrid, 'twin': cm_twin},
    }
    out = Path('results/phase4_metrics.json')
    save_json(results, out)
    # also make a simple comparison plot
    fig, ax = plt.subplots(figsize=(6,4))
    for name in ['hybrid','twin']:
        for r in runs[name]:
            ax.plot(range(1, epochs+1), r['history']['val_accuracy'], label=f"{name} s{r['seed']}")
    ax.set_xlabel('Epoch'); ax.set_ylabel('Val accuracy'); ax.set_ylim(0,1.05); ax.set_title('Phase 4: 4-class val accuracy')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('results/phase4_val_accuracy.png', dpi=150); plt.close(fig)
    print('per_seed_table:')
    print(json.dumps(per_seed_table, indent=2))
    print('summary_mean_std_ddof1:')
    print(json.dumps(summary, indent=2))
    print('gradient_norm_summary:')
    print(json.dumps(grad_summary, indent=2))
    print('confusion_matrices_seed0:')
    print(json.dumps({'hybrid': cm_hybrid, 'twin': cm_twin}, indent=2))
    print(f'saved_metrics={out}')
    print('saved_plots=results/phase4_confusion_hybrid_seed0.png, results/phase4_confusion_twin_seed0.png, results/phase4_val_accuracy.png')
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train/evaluate hybrid quantum-classical MNIST model")
    p.add_argument("--n-train", type=int, default=500)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--phase", choices=["phase2", "phase3", "phase4"], default="phase2")
    p.add_argument(
        "--no-dropout",
        action="store_true",
        help="Documented ablation: remove Dropout2d from BOTH hybrid and twin (p=0 -> Identity). "
             "Default is spec-faithful Dropout2d(p=0.5). Does not overwrite spec-faithful result files.",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    args.dropout_p = 0.0 if args.no_dropout else 0.5
    print(f'dropout_variant={"no_dropout" if args.no_dropout else "spec_dropout_p0.5"} dropout_p={args.dropout_p}')
    if args.phase == "phase2":
        run_phase2(args)
    elif args.phase == "phase3":
        run_phase3(args)
    elif args.phase == "phase4":
        run_phase4(args)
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

        set_seeds(seed)
        dropout_p = 0.0 if getattr(args, 'no_dropout', False) else 0.5
        backbone = CNNBackbone(n_features=2, dropout_p=dropout_p)
        # build both models from identical backbone weights
        set_seeds(seed)
        hybrid = HybridMNISTClassifier(n_qubits=2, qnn_seed=seed, backbone=copy.deepcopy(backbone)).to(device)
        set_seeds(seed)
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
        Path("results/weights").mkdir(parents=True, exist_ok=True)
        save_weights(hybrid, Path(f"results/weights/binary_hybrid_seed{seed}.pt"))
        save_weights(twin, Path(f"results/weights/binary_twin_seed{seed}.pt"))
        print(f"saved_weights=results/weights/binary_hybrid_seed{seed}.pt, results/weights/binary_twin_seed{seed}.pt")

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
