from __future__ import annotations
import argparse, json, math, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator, BackendEstimatorV2
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

from final_test_eval import build_model, get_loaders, load_checkpoint
from train_eval import evaluate

warnings.filterwarnings('ignore', category=DeprecationWarning)

TRANSPILE_KW = dict(basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=0)
TASK_CFG = {
    'binary':    dict(n_qubits=2, n_classes=2),
    'fourclass': dict(n_qubits=4, n_classes=4),
}


def make_circuits(n_qubits: int):
    feature_map = ZZFeatureMap(n_qubits, reps=1)
    ansatz = RealAmplitudes(n_qubits, reps=2)
    circuit = feature_map.compose(ansatz)
    observables = [SparsePauliOp("".join(["Z" if i == j else "I" for j in range(n_qubits)])) for i in range(n_qubits)]
    t_circuit = transpile(circuit, **TRANSPILE_KW)
    return feature_map, ansatz, circuit, t_circuit, observables


def make_noisy_backend(n_qubits: int, shot_seed: int):
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ['cx'])
    ro = ReadoutError([[0.97, 0.03], [0.03, 0.97]])
    for q in range(n_qubits):
        noise.add_readout_error(ro, [q])
    return AerSimulator(noise_model=noise, seed_simulator=shot_seed)


def make_noiseless_backend(shot_seed: int):
    return AerSimulator(seed_simulator=shot_seed)


def build_param_binding_info(t_circuit, feature_map, ansatz):
    # Map by Parameter object identity/name to position in transpiled circuit.parameters
    name_to_pos = {p.name: i for i, p in enumerate(t_circuit.parameters)}
    input_names = [p.name for p in feature_map.parameters]
    weight_names = [p.name for p in ansatz.parameters]
    missing = [n for n in input_names + weight_names if n not in name_to_pos]
    if missing:
        raise RuntimeError(f'Missing parameters in transpiled circuit: {missing}')
    # Also verify same objects where possible
    obj_map_ok = all(p.name in name_to_pos for p in t_circuit.parameters)
    return {
        'name_to_pos': name_to_pos,
        'input_names': input_names,
        'weight_names': weight_names,
        't_param_names': [p.name for p in t_circuit.parameters],
        'n_params': len(t_circuit.parameters),
        'obj_map_ok': obj_map_ok,
    }


def bind_values(binding_info, x_vals: np.ndarray, w_vals: np.ndarray) -> np.ndarray:
    out = np.empty(binding_info['n_params'], dtype=float)
    for name, val in zip(binding_info['input_names'], x_vals):
        out[binding_info['name_to_pos'][name]] = float(val)
    for name, val in zip(binding_info['weight_names'], w_vals):
        out[binding_info['name_to_pos'][name]] = float(val)
    return out


def map_observables(observables, t_circuit):
    layout = getattr(t_circuit, 'layout', None)
    if layout is None:
        return observables, {'layout_present': False}
    mapped = [obs.apply_layout(t_circuit.layout) for obs in observables]
    return mapped, {'layout_present': True, 'layout_final_index_layout': list(layout.final_index_layout())}


def get_features_labels(model, loader, device='cpu'):
    model.eval()
    feats = []; labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            feat = model.backbone(x)
            feat = math.pi * torch.tanh(feat)
            feats.append(feat.cpu()); labels.append(y.cpu())
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def run_estimator_condition(estimator, t_circuit, mapped_observables, binding_info, feats, labels, w_vals, rw, rb, batch_size=64):
    preds = []
    loss_sum = 0.0
    n = len(feats)
    all_evs = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        pubs = []
        for i in range(start, end):
            pvals = bind_values(binding_info, feats[i], w_vals)
            pubs.append((t_circuit, mapped_observables, pvals))
        result = estimator.run(pubs).result()
        for j, i in enumerate(range(start, end)):
            evs = np.asarray(result[j].data.evs, dtype=float).reshape(-1)
            all_evs.append(evs)
            logits = evs @ rw.T + rb
            pred = int(np.argmax(logits))
            preds.append(pred)
            z = logits - logits.max()
            logp = z - np.log(np.exp(z).sum())
            loss_sum += float(-logp[int(labels[i])])
    preds = np.array(preds)
    evs_arr = np.array(all_evs)
    return {
        'accuracy': float((preds == labels).mean()),
        'loss': float(loss_sum / n),
        'n': int(n),
        'preds': preds.tolist(),
        'evs': evs_arr,  # numpy array (n, n_qubits)
    }


def confusion_from_preds(labels, preds, n_classes):
    cm = [[0 for _ in range(n_classes)] for __ in range(n_classes)]
    for t, p in zip(labels, preds):
        cm[int(t)][int(p)] += 1
    return cm


def mean_std(vals):
    a = np.array(vals, dtype=float)
    return {'mean': float(a.mean()), 'std_sample_ddof1': float(a.std(ddof=1)) if len(a) > 1 else 0.0, 'n': int(len(a))}


def summarize_task(task_runs):
    per_seed = []
    for rr in task_runs:
        exact = rr['exact_statevector']
        sno = rr['shot_noise_only']
        ny = rr['noisy']
        sno_acc = [x['accuracy'] for x in sno]
        sno_loss = [x['loss'] for x in sno]
        sno_diff = [x['pred_differs_from_exact_count'] for x in sno]
        sno_ev = [x['expectation_mean_abs_diff_vs_exact'] for x in sno]
        ny_acc = [x['accuracy'] for x in ny]
        ny_loss = [x['loss'] for x in ny]
        ny_diff = [x['pred_differs_from_exact_count'] for x in ny]
        ny_ev = [x['expectation_mean_abs_diff_vs_exact'] for x in ny]
        drop_noisy_minus_exact = [a - exact['accuracy'] for a in ny_acc]
        drop_noisy_minus_shotonly = [ny_acc[i] - sno_acc[i] for i in range(len(ny_acc))]
        drop_shotonly_minus_exact = [a - exact['accuracy'] for a in sno_acc]
        per_seed.append({
            'seed': rr['seed'],
            'exact_statevector': exact,
            'shot_noise_only': {
                'accuracy': mean_std(sno_acc), 'loss': mean_std(sno_loss),
                'pred_differs_from_exact_count': mean_std(sno_diff),
                'expectation_mean_abs_diff_vs_exact': mean_std(sno_ev),
            },
            'noisy': {
                'accuracy': mean_std(ny_acc), 'loss': mean_std(ny_loss),
                'pred_differs_from_exact_count': mean_std(ny_diff),
                'expectation_mean_abs_diff_vs_exact': mean_std(ny_ev),
            },
            'drops': {
                'noisy_minus_exact_accuracy': mean_std(drop_noisy_minus_exact),
                'noisy_minus_shot_noise_only_accuracy': mean_std(drop_noisy_minus_shotonly),
                'shot_noise_only_minus_exact_accuracy': mean_std(drop_shotonly_minus_exact),
            },
        })
    return {
        'per_training_seed': per_seed,
        'across_training_seeds_mean_of_seed_means': {
            'exact_statevector_accuracy': mean_std([s['exact_statevector']['accuracy'] for s in per_seed]),
            'exact_statevector_loss': mean_std([s['exact_statevector']['loss'] for s in per_seed]),
            'shot_noise_only_accuracy_mean_over_shotseeds': mean_std([s['shot_noise_only']['accuracy']['mean'] for s in per_seed]),
            'noisy_accuracy_mean_over_shotseeds': mean_std([s['noisy']['accuracy']['mean'] for s in per_seed]),
            'noisy_minus_exact_accuracy_mean_over_shotseeds': mean_std([s['drops']['noisy_minus_exact_accuracy']['mean'] for s in per_seed]),
            'noisy_minus_shot_noise_only_accuracy_mean_over_shotseeds': mean_std([s['drops']['noisy_minus_shot_noise_only_accuracy']['mean'] for s in per_seed]),
            'shot_noise_only_minus_exact_accuracy_mean_over_shotseeds': mean_std([s['drops']['shot_noise_only_minus_exact_accuracy']['mean'] for s in per_seed]),
            'shot_noise_only_pred_differs_from_exact_mean': mean_std([s['shot_noise_only']['pred_differs_from_exact_count']['mean'] for s in per_seed]),
            'noisy_pred_differs_from_exact_mean': mean_std([s['noisy']['pred_differs_from_exact_count']['mean'] for s in per_seed]),
        }
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='binary,fourclass')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--shot-seeds', default='0,1,2,3,4')
    ap.add_argument('--shots', type=int, default=1024)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=None)
    ap.add_argument('--gate-only', action='store_true')
    args = ap.parse_args()

    torch.set_num_threads(4)
    quick = args.quick
    tasks = [t.strip() for t in args.tasks.split(',') if t.strip()]
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    shot_seeds = [int(s) for s in args.shot_seeds.split(',') if s.strip()]
    out_path = Path(args.out) if args.out else Path('results/phase5_noisy_quick.json' if quick else 'results/phase5_noisy.json')
    if not args.gate_only and out_path.exists():
        raise SystemExit(f'REFUSING: {out_path} exists')
    out_path.parent.mkdir(parents=True, exist_ok=True)

    final = json.load(open('results/final_test.json'))
    final_map = {(r['task'], r['model'], r['seed']): r for r in final['runs']}

    print('=== BUILD CIRCUITS / PARAMETER MAPPING (one example) ===')
    for task in tasks:
        cfg = TASK_CFG[task]
        fm, ansatz, circuit, t_circuit, observables = make_circuits(cfg['n_qubits'])
        bind_info = build_param_binding_info(t_circuit, fm, ansatz)
        mapped_obs, layout_info = map_observables(observables, t_circuit)
        print(json.dumps({
            'task': task,
            'n_qubits': cfg['n_qubits'],
            'n_params_total': bind_info['n_params'],
            'n_input_params': len(bind_info['input_names']),
            'n_weight_params': len(bind_info['weight_names']),
            'input_param_names_in_order': bind_info['input_names'],
            'weight_param_names_in_order': bind_info['weight_names'],
            'transpiled_param_names_in_order': bind_info['t_param_names'],
            'transpiled_order_equals_input_plus_weight_order': bind_info['t_param_names'] == bind_info['input_names'] + bind_info['weight_names'],
            'observable_mapping_layout': layout_info,
        }))
        # show one concrete mapping example
        ex_x = np.array([0.1 * (i + 1) for i in range(cfg['n_qubits'])], dtype=float)
        ex_w = np.array([0.01 * (i + 1) for i in range(len(bind_info['weight_names']))], dtype=float)
        ex_bound = bind_values(bind_info, ex_x, ex_w)
        example = []
        for name in bind_info['t_param_names']:
            pos = bind_info['name_to_pos'][name]
            kind = 'input' if name in bind_info['input_names'] else 'weight'
            src_idx = bind_info['input_names'].index(name) if kind == 'input' else bind_info['weight_names'].index(name)
            example.append({'param': name, 'kind': kind, 'source_index': src_idx, 'bound_value': float(ex_bound[pos])})
        print('MAPPING_EXAMPLE_' + task.upper() + '=' + json.dumps(example))

    print('\n=== GATE A: split pipeline exact StatevectorEstimator(transpiled) reproduces final_test.json (<1e-6) ===')
    gate_a_ok = True
    gate_rows = []
    for task in tasks:
        cfg = TASK_CFG[task]
        fm, ansatz, circuit, t_circuit, observables = make_circuits(cfg['n_qubits'])
        bind_info = build_param_binding_info(t_circuit, fm, ansatz)
        mapped_obs, layout_info = map_observables(observables, t_circuit)
        est = StatevectorEstimator()
        for seed in seeds:
            ref = final_map[(task, 'hybrid', seed)]
            ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
            model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
            model.load_state_dict(ckpt['model_state_dict'])
            loaders = get_loaders(task, seed, quick=False)
            feats, labels = get_features_labels(model, loaders['test'])
            w_vals = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
            rw = ckpt['model_state_dict']['readout.weight'].detach().cpu().numpy()
            rb = ckpt['model_state_dict']['readout.bias'].detach().cpu().numpy()
            res = run_estimator_condition(est, t_circuit, mapped_obs, bind_info, feats, labels, w_vals, rw, rb)
            acc_match = abs(res['accuracy'] - ref['test_accuracy']) < 1e-12
            loss_diff = abs(res['loss'] - ref['test_loss'])
            ok = acc_match and loss_diff < 1e-6
            gate_a_ok = gate_a_ok and ok
            row = {'task': task, 'seed': seed, 'acc': res['accuracy'], 'ref_acc': ref['test_accuracy'], 'acc_match': acc_match, 'loss': res['loss'], 'ref_loss': ref['test_loss'], 'loss_abs_diff': loss_diff, 'PASS': ok}
            gate_rows.append(row)
            print(json.dumps(row))

    print('\n=== GATE B: transpiled vs untranspiled same pipeline logits max abs diff < 1e-8 ===')
    gate_b_ok = True
    for task in tasks:
        cfg = TASK_CFG[task]
        fm, ansatz, circuit, t_circuit, observables = make_circuits(cfg['n_qubits'])
        bind_info_t = build_param_binding_info(t_circuit, fm, ansatz)
        bind_info_u = build_param_binding_info(circuit, fm, ansatz)
        mapped_obs_t, _ = map_observables(observables, t_circuit)
        mapped_obs_u, _ = map_observables(observables, circuit)
        est = StatevectorEstimator()
        for seed in seeds:
            ref = final_map[(task, 'hybrid', seed)]
            ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
            model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
            model.load_state_dict(ckpt['model_state_dict'])
            loaders = get_loaders(task, seed, quick=False)
            feats, labels = get_features_labels(model, loaders['test'])
            w_vals = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
            rw = ckpt['model_state_dict']['readout.weight'].detach().cpu().numpy()
            rb = ckpt['model_state_dict']['readout.bias'].detach().cpu().numpy()
            rt = run_estimator_condition(est, t_circuit, mapped_obs_t, bind_info_t, feats, labels, w_vals, rw, rb)
            ru = run_estimator_condition(est, circuit, mapped_obs_u, bind_info_u, feats, labels, w_vals, rw, rb)
            # compare logits via evs
            max_abs_diff_evs = float(np.max(np.abs(rt['evs'] - ru['evs'])))
            # logits = evs @ rw.T + rb
            logits_t = rt['evs'] @ rw.T + rb
            logits_u = ru['evs'] @ rw.T + rb
            max_abs_diff_logits = float(np.max(np.abs(logits_t - logits_u)))
            pred_diff = int(np.sum(np.argmax(logits_t, axis=1) != np.argmax(logits_u, axis=1)))
            ok = max_abs_diff_logits < 1e-8
            gate_b_ok = gate_b_ok and ok
            print(json.dumps({'task': task, 'seed': seed, 'max_abs_diff_logits': max_abs_diff_logits, 'max_abs_diff_evs': max_abs_diff_evs, 'pred_diff_count': pred_diff, 'PASS': ok}))

    print('\n=== GATE C: EstimatorQNN+transpiled mismatch diagnosis (quick) ===')
    try:
        from qiskit_machine_learning.neural_networks import EstimatorQNN
        from qiskit.primitives import StatevectorEstimator as SV
        task='fourclass'; seed=0
        cfg=TASK_CFG[task]
        fm, ansatz, circuit, t_circuit, observables = make_circuits(cfg['n_qubits'])
        ref = final_map[(task,'hybrid',seed)]
        ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
        model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
        model.load_state_dict(ckpt['model_state_dict'])
        loaders = get_loaders(task, seed, quick=False)
        feats, labels = get_features_labels(model, loaders['test'])
        w_vals = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
        rw = ckpt['model_state_dict']['readout.weight'].detach().cpu().numpy()
        rb = ckpt['model_state_dict']['readout.bias'].detach().cpu().numpy()
        # EstimatorQNN on untranspiled vs transpiled
        qnn_u = EstimatorQNN(circuit=circuit, observables=observables, input_params=fm.parameters, weight_params=ansatz.parameters, input_gradients=False)
        qnn_t = EstimatorQNN(circuit=t_circuit, observables=observables, input_params=fm.parameters, weight_params=ansatz.parameters, input_gradients=False)
        # forward expects shape (batch, n_inputs) and weights set
        # Use TorchConnector-like manual evaluation via qnn.forward
        x0 = feats[:32]
        # EstimatorQNN.forward takes (input_data, weights)
        ev_u, _ = qnn_u.forward(x0, w_vals)
        ev_t, _ = qnn_t.forward(x0, w_vals)
        max_abs = float(np.max(np.abs(np.array(ev_u)-np.array(ev_t))))
        # Also compare to direct StatevectorEstimator manual binding for same 32
        bind_info_t = build_param_binding_info(t_circuit, fm, ansatz)
        mapped_obs_t, _ = map_observables(observables, t_circuit)
        est=SV()
        direct=[]
        for i in range(len(x0)):
            pvals=bind_values(bind_info_t, x0[i], w_vals)
            r=est.run([(t_circuit,mapped_obs_t,pvals)]).result()
            direct.append(np.asarray(r[0].data.evs,dtype=float).reshape(-1))
        direct=np.array(direct)
        print(json.dumps({
            'diagnosis':'EstimatorQNN transpiled vs untranspiled on 32 samples',
            'max_abs_diff_qnn_transpiled_vs_untranspiled': max_abs,
            'max_abs_diff_qnn_transpiled_vs_direct_statevector_bind': float(np.max(np.abs(np.array(ev_t)-direct))),
            'max_abs_diff_qnn_untranspiled_vs_direct_statevector_bind': float(np.max(np.abs(np.array(ev_u)-direct))),
            'qnn_input_param_names': [p.name for p in qnn_u.input_params],
            'qnn_weight_param_names': [p.name for p in qnn_u.weight_params],
            'transpiled_circuit_param_names': [p.name for p in t_circuit.parameters],
            'note':'If qnn_transpiled differs but direct bind matches, mismatch is in EstimatorQNN parameter handling/binding for transpiled circuit, not in circuit semantics.'
        }))
    except Exception as e:
        print(json.dumps({'diagnosis_error': str(e)}))

    print('\n=== GATE SUMMARY ===')
    print(json.dumps({'gate_a_pass': gate_a_ok, 'gate_b_pass': gate_b_ok}))
    if not (gate_a_ok and gate_b_ok):
        raise SystemExit('GATE FAILED - STOP')
    if args.gate_only:
        print('GATE ONLY: PASS')
        return

    # Full Phase 5B
    result = {
        'status': 'completed',
        'quick': quick,
        'note': 'Phase 5 noisy inference on frozen epoch-12 no-dropout hybrid weights. Same test set as final_test.json. This file must never be used to choose or change anything.',
        'pipeline': 'split: PyTorch backbone (eval,no_grad) -> pi*tanh angles -> direct qiskit estimator on explicit-bound transpiled circuit -> PyTorch readout linear -> logits. EstimatorQNN NOT used for transpiled inference.',
        'transpile_settings': TRANSPILE_KW,
        'noise_model': {
            'type': 'depolarizing+readout',
            'two_qubit_depolarizing_p': 0.015,
            'readout_error_p': 0.03,
            'target_gate': 'cx',
            'basis_gates': ['rz', 'sx', 'x', 'cx'],
            'readout_error_matrix': [[0.97, 0.03], [0.03, 0.97]],
        },
        'shot_seed_setting': 'AerSimulator(seed_simulator=shot_seed) and BackendEstimatorV2 options.seed_simulator=shot_seed; default_shots=1024',
        'shots': args.shots,
        'shot_seeds': shot_seeds,
        'training_seeds': seeds,
        'tasks': tasks,
        'runs': [],
    }

    for task in tasks:
        cfg = TASK_CFG[task]
        fm, ansatz, circuit, t_circuit, observables = make_circuits(cfg['n_qubits'])
        bind_info = build_param_binding_info(t_circuit, fm, ansatz)
        mapped_obs, layout_info = map_observables(observables, t_circuit)
        result.setdefault('circuit_info', {})[task] = {
            'n_qubits': cfg['n_qubits'],
            'input_param_names': bind_info['input_names'],
            'weight_param_names': bind_info['weight_names'],
            'transpiled_param_names': bind_info['t_param_names'],
            'layout': layout_info,
        }
        for seed in seeds:
            t0 = time.perf_counter()
            ref = final_map[(task, 'hybrid', seed)]
            ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
            model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
            model.load_state_dict(ckpt['model_state_dict'])
            loaders = get_loaders(task, seed, quick=quick)
            feats, labels = get_features_labels(model, loaders['test'])
            w_vals = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
            rw = ckpt['model_state_dict']['readout.weight'].detach().cpu().numpy()
            rb = ckpt['model_state_dict']['readout.bias'].detach().cpu().numpy()

            # exact
            est_exact = StatevectorEstimator()
            exact_res = run_estimator_condition(est_exact, t_circuit, mapped_obs, bind_info, feats, labels, w_vals, rw, rb)
            # safety check
            if not quick:
                assert abs(exact_res['accuracy'] - ref['test_accuracy']) < 1e-12
                assert abs(exact_res['loss'] - ref['test_loss']) < 1e-6

            run_rec = {
                'task': task, 'model': 'hybrid', 'seed': seed, 'checkpoint': ref['checkpoint'],
                'exact_statevector': {
                    'accuracy': exact_res['accuracy'], 'loss': exact_res['loss'], 'n': exact_res['n'],
                    'matches_final_test_accuracy': abs(exact_res['accuracy'] - ref['test_accuracy']) < 1e-12,
                    'matches_final_test_loss_lt_1e_6': abs(exact_res['loss'] - ref['test_loss']) < 1e-6,
                },
                'shot_noise_only': [],
                'noisy': [],
            }
            exact_preds = np.array(exact_res['preds'])
            exact_evs = exact_res['evs']

            for ss in shot_seeds:
                # noiseless shots
                backend = make_noiseless_backend(ss)
                est = BackendEstimatorV2(backend=backend, options={'seed_simulator': ss})
                est.options.default_shots = args.shots
                r = run_estimator_condition(est, t_circuit, mapped_obs, bind_info, feats, labels, w_vals, rw, rb)
                pred_diff = int(np.sum(np.array(r['preds']) != exact_preds))
                ev_diff = float(np.mean(np.abs(r['evs'] - exact_evs)))
                row = {'shot_seed': ss, 'shots': args.shots, 'accuracy': r['accuracy'], 'loss': r['loss'], 'n': r['n'], 'pred_differs_from_exact_count': pred_diff, 'expectation_mean_abs_diff_vs_exact': ev_diff}
                if seed == 0:
                    row['confusion_matrix'] = confusion_from_preds(labels, r['preds'], cfg['n_qubits'])
                run_rec['shot_noise_only'].append(row)
                print(json.dumps({'task':task,'seed':seed,'condition':'shot_noise_only','shot_seed':ss,'acc':r['accuracy'],'loss':r['loss'],'pred_diff':pred_diff,'ev_mean_abs_diff':ev_diff}))

                # noisy
                backend_n = make_noisy_backend(cfg['n_qubits'], ss)
                est_n = BackendEstimatorV2(backend=backend_n, options={'seed_simulator': ss})
                est_n.options.default_shots = args.shots
                rn = run_estimator_condition(est_n, t_circuit, mapped_obs, bind_info, feats, labels, w_vals, rw, rb)
                pred_diff_n = int(np.sum(np.array(rn['preds']) != exact_preds))
                ev_diff_n = float(np.mean(np.abs(rn['evs'] - exact_evs)))
                rown = {'shot_seed': ss, 'shots': args.shots, 'accuracy': rn['accuracy'], 'loss': rn['loss'], 'n': rn['n'], 'pred_differs_from_exact_count': pred_diff_n, 'expectation_mean_abs_diff_vs_exact': ev_diff_n}
                if seed == 0:
                    rown['confusion_matrix'] = confusion_from_preds(labels, rn['preds'], cfg['n_qubits'])
                run_rec['noisy'].append(rown)
                print(json.dumps({'task':task,'seed':seed,'condition':'noisy','shot_seed':ss,'acc':rn['accuracy'],'loss':rn['loss'],'pred_diff':pred_diff_n,'ev_mean_abs_diff':ev_diff_n}))

            run_rec['seconds'] = time.perf_counter() - t0
            result['runs'].append(run_rec)
            print(f"DONE {task} seed={seed} seconds={run_rec['seconds']:.2f}")
            out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')

    result['summaries'] = {task: summarize_task([r for r in result['runs'] if r['task'] == task]) for task in tasks}
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SAVED', out_path)
    print(json.dumps(result['summaries'], indent=2))


if __name__ == '__main__':
    main()
