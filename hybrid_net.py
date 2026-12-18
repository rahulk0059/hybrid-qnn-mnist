from __future__ import annotations

import math

import torch
from torch import nn

from quantum_layer import build_torch_connector


class HybridMNISTClassifier(nn.Module):
    def __init__(self, n_qubits: int = 2, qnn_seed: int = 0) -> None:
        super().__init__()
        if n_qubits not in (2, 4):
            raise ValueError("n_qubits must be 2 (binary) or 4 (four-class)")
        self.n_qubits = n_qubits

        self.conv1 = nn.Conv2d(1, 2, kernel_size=5)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(2, 16, kernel_size=5)
        self.dropout = nn.Dropout2d()
        self.fc1 = nn.Linear(16 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, n_qubits)

        self.qnn = build_torch_connector(
            n_qubits=n_qubits,
            feature_reps=1,
            ansatz_reps=2,
            initial_weights_scale=0.1,
            seed=qnn_seed,
        )
        self.readout = nn.Linear(n_qubits, n_qubits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        x = math.pi * torch.tanh(x)
        x = self.qnn(x)
        x = self.readout(x)
        return x
