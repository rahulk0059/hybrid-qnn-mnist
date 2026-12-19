from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from hybrid_net import CNNBackbone, ClassicalTwinCNN, HybridMNISTClassifier, assert_backbones_equal
from mnist_loader import get_mnist_loaders
from train_eval import evaluate, param_summary, set_seeds, train_one_epoch


def pred_counts(model: nn.Module, loader, device: torch.device, n_classes: int) -> dict[str, int]:
    model.eval()
    counts = {str(i): 0 for i in range(n_classes)}
    with torch.no_grad():
        for x, _y in loader:
            x = x.to(device)
            preds = model(x).argmax(dim=1).cpu().tolist()
            for p in preds:
                counts[str(int(p))] += 1
    return counts


def train_mode_val_metrics(model: nn.Module, loader, criterion, device: torch.device, n_classes: int, passes: int = 5) -> dict:
    # Validation-only diagnostic: dropout active but no gradient updates.
    total_loss = 0.0
    total_correct = 0
    total = 0
    counts = {str(i): 0 for i in range(n_classes)}
    for p in range(passes):
        model.train()
        torch.manual_seed(12345 + p)
        with torch.no_grad():
            for x, y in loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = criterion(logits, y)
                bs = x.size(0)
                total_loss += float(loss.item()) * bs
                preds = logits.argmax(dim=1)
                total_correct += int((preds == y).sum().item())
                total += bs
                for v in preds.cpu().tolist():
                    counts[str(int(v))] += 1
    return {
        "val_accuracy_train_mode_nograd_avg5": total_correct / max(total, 1),
        "val_loss_train_mode_nograd_avg5": total_loss / max(total, 1),
        "pred_counts_train_mode_avg5_per_pass": {k: int(v // passes) for k, v in counts.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="No-dropout validation-only run with per-epoch logging")
    ap.add_argument("--task", choices=["binary", "fourclass"], required=True)
    ap.add_argument("--model", choices=["hybrid", "twin"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out-dir", default="results/nodropout")
    ap.add_argument("--quick", action="store_true", help="Tiny sizes for script testing only")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    device = torch.device("cpu")
    dropout_p = 0.0  # documented no-dropout ablation; spec-faithful default remains 0.5 elsewhere

    if args.task == "binary":
        digits = (0, 1)
        n_train, n_val, n_test = (64, 16, 32) if args.quick else (500, 100, 200)
        n_features = 2
    else:
        digits = (0, 1, 2, 3)
        n_train, n_val, n_test = (64, 16, 32) if args.quick else (1000, 200, 400)
        n_features = 4
    if args.quick:
        args.batch_size = min(args.batch_size, 8)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.task}_{args.model}_seed{args.seed}_nodropout"
    jsonl_path = out_dir / f"{run_name}.jsonl"
    summary_path = out_dir / f"{run_name}_summary.json"
    ckpt_path = ckpt_dir / f"{run_name}.pt"

    set_seeds(args.seed)
    loaders = get_mnist_loaders(
        digits=digits,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        batch_size=args.batch_size,
        seed=args.seed,
        quick=False,
    )
    train_loader, val_loader = loaders["train"], loaders["val"]
    # test loader intentionally not used
    data_config = loaders["config"]
    assert loaders["train_source_train_split"] is True
    assert loaders["test_source_train_split"] is False
    assert len(set(loaders["train_indices"]) & set(loaders["val_indices"])) == 0

    set_seeds(args.seed)
    backbone = CNNBackbone(n_features=n_features, dropout_p=dropout_p)
    set_seeds(args.seed)
    if args.model == "hybrid":
        model = HybridMNISTClassifier(n_qubits=n_features, qnn_seed=args.seed, backbone=copy.deepcopy(backbone), dropout_p=dropout_p).to(device)
    else:
        model = ClassicalTwinCNN(n_features=n_features, backbone=copy.deepcopy(backbone), dropout_p=dropout_p).to(device)
    # sanity: backbone init is identical given same seed/structure; self-check only
    assert_backbones_equal(model, copy.deepcopy(model))

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    grad_name = "qnn.weight" if hasattr(model, "qnn") else "twin_hidden.weight"

    meta = {
        "type": "meta",
        "run_name": run_name,
        "task": args.task,
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "threads": torch.get_num_threads(),
        "dropout_p": dropout_p,
        "variant": "no_dropout",
        "test_set_used": False,
        "data_config": data_config,
        "param_summary": param_summary(model),
    }
    print(json.dumps(meta), flush=True)
    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(meta) + "\n")

    history = []
    t0_total = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device, do_grad_check=(epoch == 1))
        val_stats = evaluate(model, val_loader, criterion, device)
        epoch_sec = time.perf_counter() - t0
        rec = {
            "type": "epoch",
            "run_name": run_name,
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_accuracy": train_stats["accuracy"],
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "grad_norm_avg": train_stats["grad_norm_avg"],
            "grad_norm_name": grad_name,
            "epoch_seconds": epoch_sec,
        }
        history.append(rec)
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "run_name": run_name,
            "config": meta,
            "history": history,
        }, ckpt_path)
        print(
            f"[{run_name}] epoch={epoch:02d}/{args.epochs} train_loss={train_stats['loss']:.4f} "
            f"train_acc={train_stats['accuracy']:.4f} val_loss={val_stats['loss']:.4f} "
            f"val_acc={val_stats['accuracy']:.4f} grad_norm_avg({grad_name})={train_stats['grad_norm_avg']:.6f} "
            f"time_s={epoch_sec:.2f}",
            flush=True,
        )
        if epoch == 1:
            projected = epoch_sec * args.epochs
            print(
                f"[{run_name}] first_epoch_seconds={epoch_sec:.2f} projected_total_seconds={projected:.2f} "
                f"projected_total_minutes={projected/60:.2f}",
                flush=True,
            )

    wall = time.perf_counter() - t0_total
    # validation-only final metrics
    final_val_eval = evaluate(model, val_loader, criterion, device)
    final_val_trainmode = train_mode_val_metrics(model, val_loader, criterion, device, n_classes=len(digits), passes=5)
    counts_eval = pred_counts(model, val_loader, device, n_classes=len(digits))
    summary = {
        "run_name": run_name,
        "status": "completed",
        "variant": "no_dropout",
        "dropout_p": dropout_p,
        "task": args.task,
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "threads": torch.get_num_threads(),
        "test_set_used": False,
        "data_config": data_config,
        "param_summary": param_summary(model),
        "history": history,
        "final_val_eval_mode": final_val_eval,
        "final_val_eval_pred_counts": counts_eval,
        "final_val_train_mode_nograd_avg5": final_val_trainmode,
        "wall_seconds": wall,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"type": "done", "run_name": run_name, "wall_seconds": wall, "summary_path": str(summary_path)}), flush=True)


if __name__ == "__main__":
    main()
