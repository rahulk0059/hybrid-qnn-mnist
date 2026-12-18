import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from hybrid_net import CNNBackbone, ClassicalTwinCNN
from mnist_loader import get_mnist_loaders
from train_eval import evaluate, set_seeds, train_one_epoch

device = torch.device("cpu")
seeds = list(range(10))
epochs = 12
lr = 0.002
rows = []

for seed in seeds:
    set_seeds(seed)
    loaders = get_mnist_loaders(
        digits=(0, 1, 2, 3),
        n_train=1000,
        n_val=200,
        n_test=400,
        batch_size=16,
        seed=seed,
        quick=False,
    )
    assert loaders["train_source_train_split"] is True
    assert loaders["test_source_train_split"] is False
    assert len(set(loaders["train_indices"]) & set(loaders["val_indices"])) == 0
    set_seeds(seed)
    backbone = CNNBackbone(n_features=4)
    set_seeds(seed)
    model = ClassicalTwinCNN(n_features=4, backbone=backbone).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.perf_counter()
    for _ in range(epochs):
        train_one_epoch(model, loaders["train"], criterion, optimizer, device)
    val = evaluate(model, loaders["val"], criterion, device)
    wall = time.perf_counter() - t0
    row = {
        "seed": seed,
        "final_val_loss": val["loss"],
        "final_val_accuracy": val["accuracy"],
        "wall_seconds": wall,
    }
    rows.append(row)
    print(
        f"[twin4 seed={seed}] final_val_loss={val['loss']:.6f} "
        f"final_val_accuracy={val['accuracy']:.4f} wall_s={wall:.2f}"
    )

collapse = [
    r
    for r in rows
    if abs(r["final_val_accuracy"] - 0.25) <= 0.03
    and abs(r["final_val_loss"] - math.log(4.0)) <= 0.10
]
print(
    f"collapse_count_val_acc_near_0.25_val_loss_near_ln4={len(collapse)} "
    f"of {len(rows)} seeds={[r['seed'] for r in collapse]}"
)
result = {
    "phase": "phase4_twin_backbone_validation_only_sweep",
    "status": "completed",
    "config": {
        "model": "ClassicalTwinCNN only",
        "digits": [0, 1, 2, 3],
        "n_train_total_pool": 1000,
        "n_train": 800,
        "n_val": 200,
        "n_test": 400,
        "batch_size": 16,
        "epochs": epochs,
        "lr": lr,
        "seeds": seeds,
        "quick": False,
        "device": "cpu",
        "test_set_used": False,
        "determinism": "set_seeds before backbone and model construction; DataLoader uses dedicated generator",
        "collapse_rule": "abs(final_val_accuracy - 0.25) <= 0.03 and abs(final_val_loss - ln(4)) <= 0.10",
    },
    "rows": rows,
    "collapse_count": len(collapse),
    "collapse_seeds": [r["seed"] for r in collapse],
}
Path("results/phase4_twin_backbone_val_scan.json").write_text(
    json.dumps(result, indent=2) + "\n", encoding="utf-8"
)
print("wrote results/phase4_twin_backbone_val_scan.json")
