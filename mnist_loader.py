import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _stratified_indices(targets: np.ndarray, digits: tuple[int, ...], n_total: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed)
    per_class = n_total // len(digits)
    remainder = n_total % len(digits)
    indices: list[int] = []
    for i, digit in enumerate(digits):
        digit_idx = np.where(targets == digit)[0]
        take = per_class + (1 if i < remainder else 0)
        if take > len(digit_idx):
            raise ValueError(
                f"Requested {take} samples for digit {digit}, but only {len(digit_idx)} available"
            )
        chosen = rng.choice(digit_idx, size=take, replace=False)
        indices.extend(int(x) for x in chosen)
    rng.shuffle(indices)
    return indices


def _stratified_split_indices(
    targets: np.ndarray, indices: list[int], digits: tuple[int, ...], n_val: int, seed: int
) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    index_arr = np.array(indices)
    labels = targets[index_arr]
    per_class_val = n_val // len(digits)
    remainder = n_val % len(digits)
    val_mask = np.zeros(len(index_arr), dtype=bool)
    for i, digit in enumerate(digits):
        positions = np.where(labels == digit)[0]
        take = per_class_val + (1 if i < remainder else 0)
        if take > len(positions):
            raise ValueError(
                f"Requested {take} val samples for digit {digit}, but only {len(positions)} available"
            )
        chosen = rng.choice(positions, size=take, replace=False)
        val_mask[chosen] = True
    val_indices = index_arr[val_mask].tolist()
    train_indices = index_arr[~val_mask].tolist()
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return [int(x) for x in train_indices], [int(x) for x in val_indices]


def get_mnist_loaders(
    digits: tuple[int, ...] = (0, 1),
    n_train: int = 500,
    n_val: int = 100,
    n_test: int = 200,
    batch_size: int = 16,
    seed: int = 0,
    quick: bool = False,
    data_dir: str = "data",
) -> dict:
    """Return stratified MNIST dataloaders for the selected digits.

    n_train is the total training pool before validation split. The returned train
    loader has n_train-n_val samples and the val loader has n_val samples.
    The test loader is for one-time final evaluation only.
    """
    set_seeds(seed)
    digits = tuple(int(d) for d in digits)

    if quick:
        n_train = min(n_train, 64)
        n_val = min(n_val, 16)
        n_test = min(n_test, 32)
        batch_size = min(batch_size, 8)

    if n_val >= n_train:
        raise ValueError("n_val must be smaller than n_train")
    if n_train % len(digits) != 0 or n_val % len(digits) != 0 or n_test % len(digits) != 0:
        # not fatal, but warn via print for transparency
        print(
            f"warning: split sizes not evenly divisible by {len(digits)} classes; "
            "stratification will distribute remainder to leading digits"
        )

    transform = transforms.ToTensor()
    data_root = Path(data_dir)
    train_ds_full = datasets.MNIST(root=data_root, train=True, download=True, transform=transform)
    test_ds_full = datasets.MNIST(root=data_root, train=False, download=True, transform=transform)

    train_targets = np.asarray(train_ds_full.targets, dtype=np.int64)
    test_targets = np.asarray(test_ds_full.targets, dtype=np.int64)

    pool_indices = _stratified_indices(train_targets, digits, n_train, seed=seed)
    train_indices, val_indices = _stratified_split_indices(
        train_targets, pool_indices, digits, n_val=n_val, seed=seed + 1
    )
    test_indices = _stratified_indices(test_targets, digits, n_test, seed=seed + 2)

    label_map = {digit: i for i, digit in enumerate(digits)}

    def remap_subset(dataset: datasets.MNIST, indices: list[int]) -> Subset:
        # clone targets mapping via a lightweight wrapper using dataset.targets
        return Subset(_RemappedMNIST(dataset, label_map), indices)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        remap_subset(train_ds_full, train_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=g,
    )
    val_loader = DataLoader(
        remap_subset(train_ds_full, val_indices),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        remap_subset(test_ds_full, test_indices),
        batch_size=batch_size,
        shuffle=False,
    )

    config = {
        "digits": list(digits),
        "n_train_total_pool": n_train,
        "n_train": len(train_indices),
        "n_val": len(val_indices),
        "n_test": len(test_indices),
        "batch_size": batch_size,
        "seed": seed,
        "quick": quick,
        "data_dir": str(data_root),
        "label_map": {str(k): v for k, v in label_map.items()},
    }
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "config": config,
        "label_map": label_map,
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_source_train_split": bool(train_ds_full.train),
        "test_source_train_split": bool(test_ds_full.train),
    }


class _RemappedMNIST(torch.utils.data.Dataset):
    def __init__(self, base: datasets.MNIST, label_map: dict[int, int]):
        self.base = base
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, y = self.base[idx]
        y_int = int(y)
        if y_int not in self.label_map:
            raise KeyError(f"Label {y_int} not in configured label_map {self.label_map}")
        return x, torch.tensor(self.label_map[y_int], dtype=torch.long)


def _count_labels(loader: DataLoader, num_classes: int) -> dict[str, int]:
    counts = {str(i): 0 for i in range(num_classes)}
    for _, y in loader:
        for v in y.tolist():
            counts[str(int(v))] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST stratified loader verification")
    parser.add_argument("--digits", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--n-train", type=int, default=500)
    parser.add_argument("--n-val", type=int, default=100)
    parser.add_argument("--n-test", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    loaders = get_mnist_loaders(
        digits=tuple(args.digits),
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        batch_size=args.batch_size,
        seed=args.seed,
        quick=args.quick,
    )
    cfg = loaders["config"]
    num_classes = len(cfg["digits"])

    train_counts = _count_labels(loaders["train"], num_classes)
    val_counts = _count_labels(loaders["val"], num_classes)
    test_counts = _count_labels(loaders["test"], num_classes)

    xb, yb = next(iter(loaders["train"]))
    train_set = set(loaders["train_indices"])
    val_set = set(loaders["val_indices"])
    test_set = set(loaders["test_indices"])
    overlaps = {
        "train_val_same_source": len(train_set & val_set),
        "train_test_raw_index_overlap_different_sources": len(train_set & test_set),
        "val_test_raw_index_overlap_different_sources": len(val_set & test_set),
    }
    assert loaders["train_source_train_split"] is True, "train/val must come from MNIST train=True"
    assert loaders["test_source_train_split"] is False, "test must come from MNIST train=False"
    assert overlaps["train_val_same_source"] == 0, f"train/val overlap found: {overlaps}"
    summary = {
        "config": cfg,
        "batch_x_shape": list(xb.shape),
        "batch_y_shape": list(yb.shape),
        "train_label_counts": train_counts,
        "val_label_counts": val_counts,
        "test_label_counts": test_counts,
        "source_splits": {
            "train_val_from_train_split": loaders["train_source_train_split"],
            "test_from_train_split": loaders["test_source_train_split"],
        },
        "index_sizes": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "pairwise_overlap_counts": overlaps,
    }

    out_path = Path("results") / "phase1_data_check.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Phase 1 data check")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
