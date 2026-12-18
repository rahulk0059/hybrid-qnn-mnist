import importlib.metadata
import platform
import random

import numpy as np
import torch
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.utils import algorithm_globals

SEED = 0


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    algorithm_globals.random_seed = seed


def print_versions() -> None:
    print(f"python                = {platform.python_version()}")
    for name in (
        "qiskit-machine-learning",
        "qiskit",
        "qiskit-aer",
        "torch",
        "torchvision",
        "matplotlib",
        "numpy",
    ):
        print(f"{name:<22} = {importlib.metadata.version(name)}")


def main() -> None:
    set_seeds(SEED)
    print_versions()

    feature_map = ZZFeatureMap(2, reps=1)
    ansatz = RealAmplitudes(2, reps=2)
    observables = [SparsePauliOp("ZI"), SparsePauliOp("IZ")]

    qnn = EstimatorQNN(
        circuit=feature_map.compose(ansatz),
        observables=observables,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )

    assert qnn.num_inputs == 2, f"expected 2 inputs, got {qnn.num_inputs}"
    assert qnn.num_weights == 6, f"expected 6 weights, got {qnn.num_weights}"
    print(f"qnn.num_inputs        = {qnn.num_inputs}")
    print(f"qnn.num_weights       = {qnn.num_weights}")

    connector = TorchConnector(qnn)
    x = torch.randn(4, 2)
    y = connector(x)
    y.sum().backward()

    grad = connector.weight.grad
    assert grad is not None, "TorchConnector weight gradient is None"
    assert torch.isfinite(grad).all(), f"non-finite gradient: {grad}"
    print(f"forward output shape  = {tuple(y.shape)}")
    print(f"weight.grad           = {grad.detach().cpu().numpy()}")
    print("gradient check        = PASS (non-None, all finite)")


if __name__ == "__main__":
    main()
