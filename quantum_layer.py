from __future__ import annotations

from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit.quantum_info import SparsePauliOp
from qiskit_machine_learning.connectors import TorchConnector
from qiskit_machine_learning.neural_networks import EstimatorQNN


def build_estimator_qnn(
    n_qubits: int = 2,
    feature_reps: int = 1,
    ansatz_reps: int = 2,
) -> EstimatorQNN:
    feature_map = ZZFeatureMap(n_qubits, reps=feature_reps)
    ansatz = RealAmplitudes(n_qubits, reps=ansatz_reps)
    circuit: QuantumCircuit = feature_map.compose(ansatz)

    observables = []
    for i in range(n_qubits):
        label = ["I"] * n_qubits
        label[i] = "Z"
        observables.append(SparsePauliOp("".join(label)))

    qnn = EstimatorQNN(
        circuit=circuit,
        observables=observables,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,
    )
    return qnn


def build_torch_connector(
    n_qubits: int = 2,
    feature_reps: int = 1,
    ansatz_reps: int = 2,
    initial_weights_scale: float = 0.1,
    seed: int = 0,
) -> TorchConnector:
    import torch

    qnn = build_estimator_qnn(
        n_qubits=n_qubits,
        feature_reps=feature_reps,
        ansatz_reps=ansatz_reps,
    )
    g = torch.Generator()
    g.manual_seed(seed)
    rand_t = torch.rand(qnn.num_weights, generator=g, dtype=torch.float64)
    initial_weights = (initial_weights_scale * (2 * rand_t - 1)).numpy()
    return TorchConnector(qnn, initial_weights=initial_weights)
