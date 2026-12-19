from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from hybrid_net import CNNBackbone, ClassicalTwinCNN, HybridMNISTClassifier
from mnist_loader import get_mnist_loaders
from train_eval import confusion_matrix, evaluate, param_summary, save_confusion_matrix, set_seeds


def load_checkpoint(path: Path, device: torch.device) -> dict:
    ckpt = torch.load(path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        raise ValueError(f"Unexpected checkpoint format: {path}")
    epoch = ckpt.get("epoch")
    if epoch != 12:
        raise AssertionError(f"Checkpoint {path} epoch={epoch!r} != 12 (final epoch required; no best-epoch selection)")
    return ckpt


def build_model(task: str, model_name: str, seed: int, dropout_p: float, device: torch.device) -> nn.Module:
    n_features = 2 if task == "binary" else 4
    set_seeds(seed)
    backbone = CNNBackbone(n_features=n_features, dropout_p=dropout_p)
    set_seeds(seed)
    if model_name == "hybrid":
        model = HybridMNISTClassifier(n_qubits=n_features, qnn_seed=seed, backbone=copy.deepcopy(backbone), dropout_p=dropout_p)
    elif model_name == "twin":
        model = ClassicalTwinCNN(n_features=n_features, backbone=copy.deepcopy(backbone), dropout_p=dropout_p)
    else:
        raise ValueError(model_name)
    return model.to(device)


def get_loaders(task: str, seed: int, quick: bool):
    if task == "binary":
        digits = (0, 1)
        n_train, n_val, n_test = (64, 16, 32) if quick else (500, 100, 200)
        batch_size = 8 if quick else 16
    else:
        digits = (0, 1, 2, 3)
        n_train, n_val, n_test = (64, 16, 32) if quick else (1000, 200, 400)
        batch_size = 8 if quick else 16
    loaders = get_mnist_loaders(
        digits=digits,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        batch_size=batch_size,
        seed=seed,
        quick=False,
    )
    return loaders


def disjointness_report(task: str, seed: int, quick: bool) -> dict:
    loaders = get_loaders(task, seed, quick)
    train = loaders["train_indices"]
    val = loaders["val_indices"]
    test = loaders["test_indices"]
    train_set, val_set, test_set = set(train), set(val), set(test)
    report = {
        "task": task,
        "seed": seed,
        "quick": quick,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "source_splits": {
            "train_val_from_train_split": loaders["train_source_train_split"],
            "test_from_train_split": loaders["test_source_train_split"],
        },
        "pairwise_overlaps": {
            "train_val_same_source": len(train_set & val_set),
            "train_test_raw_index_overlap_different_sources": len(train_set & test_set),
            "val_test_raw_index_overlap_different_sources": len(val_set & test_set),
        },
    }
    assert report["source_splits"]["train_val_from_train_split"] is True
    assert report["source_splits"]["test_from_train_split"] is False
    assert report["pairwise_overlaps"]["train_val_same_source"] == 0
    # raw index overlap across different MNIST splits is not label leakage; report but do not fail
    return report


def mean_std(values: list[float]) -> dict:
    arr = np.array(values, dtype=float)
    return {
        "mean": float(arr.mean()),
        "std_sample_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "n": int(len(arr)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Final test evaluation (ONCE per model). Validation-informed choices must be done before running.")
    ap.add_argument("--quick", action="store_true", help="Test script only on tiny data/checkpoints; writes final_test_quick.json")
    args = ap.parse_args()

    device = torch.device("cpu")
    quick = args.quick
    out_path = Path("results/final_test_quick.json" if quick else "results/final_test.json")
    weights_out = Path("results/weights_final_quick" if quick else "results/weights_final")
    ckpt_dir = Path("results/nodropout_quick/checkpoints" if quick else "results/nodropout/checkpoints")
    fig_dir = Path("results/quick_figures" if quick else "results")

    if out_path.exists():
        raise SystemExit(f"REFUSING: {out_path} already exists. Final test evaluation may run only once.")

    if not ckpt_dir.exists():
        raise SystemExit(f"Checkpoint dir not found: {ckpt_dir}")

    weights_out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    seeds = [0, 1, 2]
    tasks = ["binary", "fourclass"]
    models = ["hybrid", "twin"]
    criterion = nn.CrossEntropyLoss()
    dropout_p = 0.0  # primary variant: no-dropout (documented deviation; selected on validation only)

    # Pairwise-disjoint check printed before evaluation
    disjointness = []
    for task in tasks:
        for seed in seeds:
            rep = disjointness_report(task, seed, quick)
            disjointness.append(rep)
            print("DISJOINTNESS_CHECK " + json.dumps(rep))

    results = {
        "status": "completed",
        "quick": quick,
        "variant": "no_dropout_primary",
        "dropout_p": dropout_p,
        "note": "Primary variant is no-dropout (deviation from handbook Dropout2d p=0.5), selected on validation only. Test evaluated ONCE per model.",
        "disjointness_checks": disjointness,
        "runs": [],
    }

    # Evaluate each model once
    for task in tasks:
        for model_name in models:
            for seed in seeds:
                ckpt_path = ckpt_dir / f"{task}_{model_name}_seed{seed}_nodropout.pt"
                if not ckpt_path.exists():
                    raise SystemExit(f"Missing checkpoint: {ckpt_path}")
                ckpt = load_checkpoint(ckpt_path, device)
                # confirm config
                cfg = ckpt.get("config", {})
                if cfg.get("dropout_p") != dropout_p:
                    raise AssertionError(f"Checkpoint dropout_p mismatch: {cfg.get('dropout_p')} != {dropout_p}")
                if cfg.get("task") != task or cfg.get("model") != model_name or cfg.get("seed") != seed:
                    raise AssertionError(f"Checkpoint identity mismatch: {ckpt_path}")

                loaders = get_loaders(task, seed, quick)
                test_loader = loaders["test"]
                model = build_model(task, model_name, seed, dropout_p, device)
                model.load_state_dict(ckpt["model_state_dict"])

                # Evaluate test ONCE
                test_stats = evaluate(model, test_loader, criterion, device)
                cm = confusion_matrix(model, test_loader, device, n_classes=(2 if task == "binary" else 4))
                row = {
                    "task": task,
                    "model": model_name,
                    "seed": seed,
                    "checkpoint": str(ckpt_path).replace("\\", "/"),
                    "checkpoint_epoch_asserted": ckpt["epoch"],
                    "param_summary": param_summary(model),
                    "test_loss": test_stats["loss"],
                    "test_accuracy": test_stats["accuracy"],
                    "test_count": test_stats["count"],
                    "confusion_matrix": cm,
                }
                results["runs"].append(row)

                # copy final weights
                out_w = weights_out / f"{task}_{model_name}_seed{seed}_nodropout_final_epoch12.pt"
                torch.save(ckpt["model_state_dict"], out_w)
                print(f"EVALUATED_ONCE task={task} model={model_name} seed={seed} test_acc={test_stats['accuracy']:.6f} test_loss={test_stats['loss']:.6f} n={test_stats['count']}")

    # Summaries
    summaries = {}
    for task in tasks:
        summaries[task] = {}
        for model_name in models:
            rs = [r for r in results["runs"] if r["task"] == task and r["model"] == model_name]
            accs = [r["test_accuracy"] for r in rs]
            losses = [r["test_loss"] for r in rs]
            summaries[task][model_name] = {
                "test_accuracy": mean_std(accs),
                "test_loss": mean_std(losses),
                "per_seed": [{"seed": r["seed"], "test_accuracy": r["test_accuracy"], "test_loss": r["test_loss"]} for r in rs],
                "param_summary": rs[0]["param_summary"],
            }
        # paired per-seed hybrid-minus-twin
        paired = []
        for seed in seeds:
            h = next(r for r in results["runs"] if r["task"] == task and r["model"] == "hybrid" and r["seed"] == seed)
            t = next(r for r in results["runs"] if r["task"] == task and r["model"] == "twin" and r["seed"] == seed)
            paired.append({
                "seed": seed,
                "hybrid_minus_twin_accuracy": h["test_accuracy"] - t["test_accuracy"],
                "hybrid_minus_twin_loss": h["test_loss"] - t["test_loss"],
            })
        summaries[task]["paired_hybrid_minus_twin"] = {
            "per_seed": paired,
            "accuracy_diff": mean_std([p["hybrid_minus_twin_accuracy"] for p in paired]),
            "loss_diff": mean_std([p["hybrid_minus_twin_loss"] for p in paired]),
        }
    results["summaries"] = summaries

    # Confusion matrices for seed 0
    for task in tasks:
        labels = ["0", "1"] if task == "binary" else ["0", "1", "2", "3"]
        for model_name in models:
            r = next(x for x in results["runs"] if x["task"] == task and x["model"] == model_name and x["seed"] == 0)
            cm = r["confusion_matrix"]
            p = fig_dir / f"final_{task}_{model_name}_seed0_confusion{'_quick' if quick else ''}.png"
            save_confusion_matrix(cm, labels, f"{task} {model_name} seed0 test CM", p)
            print(f"saved_confusion={p}")

    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"saved_results={out_path}")
    print("SUMMARY_JSON=" + json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
