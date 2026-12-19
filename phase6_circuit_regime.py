from __future__ import annotations
import argparse, json, math, warnings
from pathlib import Path
import numpy as np
import torch
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit import transpile
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from final_test_eval import build_model, get_loaders, load_checkpoint
warnings.filterwarnings('ignore', category=DeprecationWarning)

TRANSPILE_KW = dict(basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=0)
TASK_CFG = {'binary': dict(n_qubits=2), 'fourclass': dict(n_qubits=4)}


def make_circuit(n_qubits):
    fm = ZZFeatureMap(n_qubits, reps=1)
    ansatz = RealAmplitudes(n_qubits, reps=2)
    circuit = fm.compose(ansatz)
    obs = [SparsePauliOp("".join(["Z" if i == j else "I" for j in range(n_qubits)])) for i in range(n_qubits)]
    tc = transpile(circuit, **TRANSPILE_KW)
    return fm, ansatz, tc, obs


def bind_info(tc, fm, ansatz):
    name_to_pos = {p.name: i for i, p in enumerate(tc.parameters)}
    return {
        'name_to_pos': name_to_pos,
        'input_names': [p.name for p in fm.parameters],
        'weight_names': [p.name for p in ansatz.parameters],
        'n': len(tc.parameters),
    }


def bind(bi, x, w):
    out = np.empty(bi['n'], dtype=float)
    for n, v in zip(bi['input_names'], x): out[bi['name_to_pos'][n]] = float(v)
    for n, v in zip(bi['weight_names'], w): out[bi['name_to_pos'][n]] = float(v)
    return out


def main():
    ap = argparse.ArgumentParser(description='Write results/circuit_regime.json from frozen hybrid checkpoints.')
    ap.parse_args()
    final = json.load(open('results/final_test.json'))
    rows = []
    out = {
        'note': 'Descriptive check only (no training, no decision). Validation data, final hybrid epoch-12 checkpoints, exact StatevectorEstimator on transpiled circuit. Angles are bottleneck features after pi*tanh.',
        'transpile_settings': TRANSPILE_KW,
        'source_final_test': 'results/final_test.json',
        'runs': rows,
    }
    for task in ['binary', 'fourclass']:
        n_qubits = TASK_CFG[task]['n_qubits']
        fm, ansatz, tc, obs = make_circuit(n_qubits)
        bi = bind_info(tc, fm, ansatz)
        est = StatevectorEstimator()
        for seed in [0, 1, 2]:
            ref = next(r for r in final['runs'] if r['task'] == task and r['model'] == 'hybrid' and r['seed'] == seed)
            ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
            model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
            model.load_state_dict(ckpt['model_state_dict'])
            loaders = get_loaders(task, seed, quick=False)
            # validation only
            feats = []
            model.eval()
            with torch.no_grad():
                for x, y in loaders['val']:
                    f = model.backbone(x)
                    f = math.pi * torch.tanh(f)
                    feats.append(f.cpu())
            feats = torch.cat(feats).numpy()
            abs_feats = np.abs(feats)
            w = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
            # expectation values
            evs = []
            batch = 64
            for start in range(0, len(feats), batch):
                pubs = []
                for i in range(start, min(start + batch, len(feats))):
                    pubs.append((tc, obs, bind(bi, feats[i], w)))
                res = est.run(pubs).result()
                for j in range(len(pubs)):
                    evs.append(np.asarray(res[j].data.evs, dtype=float).reshape(-1))
            evs = np.array(evs)
            row = {
                'task': task,
                'seed': seed,
                'checkpoint': ref['checkpoint'],
                'n_validation_samples': int(len(feats)),
                'n_qubits': n_qubits,
                'angle_after_pi_tanh': {
                    'per_feature': [
                        {
                            'feature_index': i,
                            'mean_abs': float(np.mean(abs_feats[:, i])),
                            'std': float(np.std(feats[:, i], ddof=1)),
                            'max_abs': float(np.max(abs_feats[:, i])),
                            'min': float(np.min(feats[:, i])),
                            'max': float(np.max(feats[:, i])),
                        }
                        for i in range(n_qubits)
                    ],
                    'overall_mean_abs': float(np.mean(abs_feats)),
                    'overall_std': float(np.std(feats, ddof=1)),
                    'overall_max_abs': float(np.max(abs_feats)),
                },
                'expectation_z': {
                    'per_qubit_mean_abs': [float(x) for x in np.mean(np.abs(evs), axis=0)],
                    'per_qubit_mean': [float(x) for x in np.mean(evs, axis=0)],
                    'per_qubit_std': [float(x) for x in np.std(evs, axis=0, ddof=1)],
                    'overall_mean_abs': float(np.mean(np.abs(evs))),
                },
            }
            rows.append(row)
            print(json.dumps({'task': task, 'seed': seed, 'overall_max_abs_angle': row['angle_after_pi_tanh']['overall_max_abs'], 'overall_std_angle': row['angle_after_pi_tanh']['overall_std'], 'per_qubit_mean_abs_z': row['expectation_z']['per_qubit_mean_abs']}))
    Path('results/circuit_regime.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('SAVED results/circuit_regime.json')


if __name__ == '__main__':
    main()
