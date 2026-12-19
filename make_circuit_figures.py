from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from quantum_layer import build_estimator_qnn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'figures' / 'circuits'
RECORDED_CX = {2: 4, 4: 18}


def build_circuit(n_qubits: int) -> QuantumCircuit:
    return build_estimator_qnn(n_qubits=n_qubits, feature_reps=1, ansatz_reps=2).circuit


def transpile_circuit(circuit: QuantumCircuit) -> QuantumCircuit:
    return transpile(
        circuit,
        basis_gates=['rz', 'sx', 'x', 'cx'],
        optimization_level=1,
        seed_transpiler=0,
    )


def draw_and_save(circuit: QuantumCircuit, path: Path, title: str, fold: int = -1) -> None:
    fig = circuit.draw('mpl', fold=fold)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_circuit_figures() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for n in (2, 4):
        qc = build_circuit(n)
        tqc = transpile_circuit(qc)
        cx = tqc.count_ops().get('cx', 0)
        assert cx == RECORDED_CX[n], f'n_qubits={n} cx={cx} != recorded {RECORDED_CX[n]}'
        draw_and_save(
            qc,
            OUT / f'circuit_{n}qubit.png',
            f'{n}-qubit circuit used by quantum_layer.py (ZZFeatureMap reps=1 + RealAmplitudes reps=2)',
            fold=40 if n == 4 else -1,
        )
        draw_and_save(
            tqc,
            OUT / f'circuit_{n}qubit_transpiled.png',
            f'{n}-qubit transpiled (basis rz,sx,x,cx; opt=1; seed_transpiler=0); cx count={cx} (asserted == recorded {RECORDED_CX[n]})',
            fold=40 if n == 4 else -1,
        )
        summary[n] = {'cx': cx, 'depth': tqc.depth(), 'size': tqc.size(), 'ops': dict(tqc.count_ops())}
        print(f'CIRCUIT n_qubits={n} cx={cx} depth={tqc.depth()} ops={tqc.count_ops()}')
    return summary


def illustrative_probe() -> None:
    # Illustrative, single probe circuit, not a reported result.
    n = 2
    qc = build_circuit(n)
    # Fixed example angles (not from any result JSON).
    input_vals = [0.35, -0.7]
    weight_vals = [0.2, -0.4, 0.6, -0.1, 0.3, 0.5]
    bind = {p: v for p, v in zip(qc.parameters[:n], input_vals)}
    bind.update({p: v for p, v in zip(qc.parameters[n:], weight_vals)})
    bound = qc.assign_parameters(bind)
    meas = bound.copy()
    meas.measure_all()
    tqc = transpile(meas, basis_gates=['rz', 'sx', 'x', 'cx'], optimization_level=1, seed_transpiler=0)

    shots = 1024
    labels = [format(i, f'0{n}b') for i in range(2 ** n)]

    # Ideal (statevector probabilities, scaled to shot count for comparison).
    sv = Statevector(bound)
    probs = sv.probabilities_dict()
    ideal_vals = [probs.get(k, 0.0) * shots for k in labels]

    noiseless = AerSimulator()
    noiseless_counts = noiseless.run(tqc, shots=shots, seed_simulator=0).result().get_counts()
    noiseless_vals = [noiseless_counts.get(k, 0) for k in labels]

    noisy_model = NoiseModel()
    noisy_model.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ['cx'])
    ro = ReadoutError([[0.97, 0.03], [0.03, 0.97]])
    noisy_model.add_all_qubit_readout_error(ro)
    noisy = AerSimulator(noise_model=noisy_model)
    noisy_counts = noisy.run(tqc, shots=shots, seed_simulator=0).result().get_counts()
    noisy_vals = [noisy_counts.get(k, 0) for k in labels]

    x = np.arange(len(labels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - width, ideal_vals, width, label='Ideal (statevector prob. x 1024)')
    ax.bar(x, noiseless_vals, width, label='Noiseless shots (1024)')
    ax.bar(x + width, noisy_vals, width, label='Noisy shots (1.5% cx depolarizing, 3% readout)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel('Measured bitstring')
    ax.set_ylabel('Count / scaled probability')
    ax.set_title('Illustrative, single probe circuit, not a reported result\n2-qubit fixed-angle probe; basis [rz,sx,x,cx], opt=1, seed_transpiler=0')
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = OUT / 'probe_counts_illustrative.png'
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'WROTE {out.as_posix()}')


def main() -> None:
    summary = save_circuit_figures()
    illustrative_probe()
    for n in (2, 4):
        print(f'WROTE {(OUT / f"circuit_{n}qubit.png").as_posix()}')
        print(f'WROTE {(OUT / f"circuit_{n}qubit_transpiled.png").as_posix()}')
    print('CIRCUIT_FIGURES_OK')


if __name__ == '__main__':
    main()
