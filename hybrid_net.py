from __future__ import annotations

import math
from collections import OrderedDict

import torch
from torch import nn

from quantum_layer import build_torch_connector


class CNNBackbone(nn.Module):
    def __init__(self, n_features: int = 2, dropout_p: float = 0.5) -> None:
        super().__init__()
        self.dropout_p = float(dropout_p)
        self.conv1 = nn.Conv2d(1, 2, kernel_size=5)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(2, 16, kernel_size=5)
        self.dropout = nn.Dropout2d(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
        self.fc1 = nn.Linear(16 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = self.pool(x)
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = self.dropout(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def backbone_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    backbone = model.backbone if hasattr(model, "backbone") else model
    return OrderedDict((k, v.detach().cpu().clone()) for k, v in backbone.state_dict().items())


def assert_backbones_equal(model_a: nn.Module, model_b: nn.Module) -> None:
    sd_a = backbone_state_dict(model_a)
    sd_b = backbone_state_dict(model_b)
    assert sd_a.keys() == sd_b.keys(), f"Backbone key mismatch: {sd_a.keys()} != {sd_b.keys()}"
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), f"Backbone tensor mismatch at {key}"
    print(f"backbone equality check: PASS ({len(sd_a)} tensors identical)")


class HybridMNISTClassifier(nn.Module):
    def __init__(
        self,
        n_qubits: int = 2,
        qnn_seed: int = 0,
        backbone: CNNBackbone | None = None,
        dropout_p: float = 0.5,
    ) -> None:
        super().__init__()
        if n_qubits not in (2, 4):
            raise ValueError("n_qubits must be 2 (binary) or 4 (four-class)")
        self.n_qubits = n_qubits
        self.backbone = backbone if backbone is not None else CNNBackbone(n_features=n_qubits, dropout_p=dropout_p)

        self.qnn = build_torch_connector(
            n_qubits=n_qubits,
            feature_reps=1,
            ansatz_reps=2,
            initial_weights_scale=0.1,
            seed=qnn_seed,
        )
        self.readout = nn.Linear(n_qubits, n_qubits)

    @property
    def conv1(self) -> nn.Conv2d:
        return self.backbone.conv1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = math.pi * torch.tanh(x)
        x = self.qnn(x)
        x = self.readout(x)
        return x


class ClassicalTwinCNN(nn.Module):
    def __init__(self, n_features: int = 2, backbone: CNNBackbone | None = None, dropout_p: float = 0.5) -> None:
        super().__init__()
        if n_features not in (2, 4):
            raise ValueError("n_features must be 2 (binary) or 4 (four-class)")
        self.n_features = n_features
        self.backbone = backbone if backbone is not None else CNNBackbone(n_features=n_features, dropout_p=dropout_p)
        self.twin_hidden = nn.Linear(n_features, n_features)
        self.readout = nn.Linear(n_features, n_features)

    @property
    def conv1(self) -> nn.Conv2d:
        return self.backbone.conv1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = math.pi * torch.tanh(x)
        x = torch.tanh(self.twin_hidden(x))
        x = self.readout(x)
        return x
