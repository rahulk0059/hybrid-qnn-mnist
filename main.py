from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from mnist_loader import get_mnist_loaders
from hybrid_net import HybridMNISTClassifier
from train_eval import train_one_epoch, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description='Quick end-to-end sanity check (no final artifacts).')
    parser.add_argument('--quick', action='store_true', help='Run 1-epoch binary hybrid smoke on tiny subset')
    args = parser.parse_args()
    if not args.quick:
        parser.error('Use --quick for the sanity check (full runs use run_nodropout_val.py / final_test_eval.py).')

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device('cpu')
    loaders = get_mnist_loaders(digits=(0, 1), n_train=64, n_val=16, n_test=16, batch_size=16, seed=0, quick=True)
    model = HybridMNISTClassifier(n_qubits=2, qnn_seed=0, dropout_p=0.0).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_metrics = train_one_epoch(model, loaders['train'], criterion, optimizer, device, do_grad_check=True)
    val_metrics = evaluate(model, loaders['val'], criterion, device)
    print(json.dumps({
        'status': 'ok',
        'quick': True,
        'task': 'binary',
        'model': 'hybrid',
        'seed': 0,
        'epochs': 1,
        'train_size': len(loaders['train'].dataset),
        'val_size': len(loaders['val'].dataset),
        'test_size': len(loaders['test'].dataset),
        'param_count': sum(p.numel() for p in model.parameters()),
        'epoch1_train_loss': train_metrics['loss'],
        'epoch1_train_accuracy': train_metrics['accuracy'],
        'epoch1_val_loss': val_metrics['loss'],
        'epoch1_val_accuracy': val_metrics['accuracy'],
        'grad_norm_avg': train_metrics['grad_norm_avg'],
        'grad_norm_name': train_metrics['grad_norm_name'],
    }, indent=2))


if __name__ == '__main__':
    main()
