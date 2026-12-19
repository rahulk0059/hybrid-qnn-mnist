from __future__ import annotations
import argparse, json, math, os, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import BackendEstimatorV2
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from final_test_eval import build_model, get_loaders, load_checkpoint
from train_eval import evaluate
warnings.filterwarnings('ignore', category=DeprecationWarning)
TRANSPILE_KW = dict(basis_gates=["rz", "sx", "x", "cx"], optimization_level=1, seed_transpiler=0)
TASK_CFG = {
    'binary':   dict(task='binary', n_qubits=2, n_classes=2),
    'fourclass':dict(task='fourclass', n_qubits=4, n_classes=4),
}
def make_circuit(n_qubits):
    feature_map = ZZFeatureMap(n_qubits, reps=1)
    ansatz = RealAmplitudes(n_qubits, reps=2)
    circuit = feature_map.compose(ansatz)
    observables = [SparsePauliOp("".join(["Z" if i==j else "I" for j in range(n_qubits)])) for i in range(n_qubits)]
    t_circuit = transpile(circuit, **TRANSPILE_KW)
    return feature_map, ansatz, circuit, t_circuit, observables
def make_noisy_backend(n_qubits, shot_seed):
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ['cx'])
    ro = ReadoutError([[0.97, 0.03], [0.03, 0.97]])
    for q in range(n_qubits):
        noise.add_readout_error(ro, [q])
    return AerSimulator(noise_model=noise, seed_simulator=shot_seed)
def make_noiseless_backend(shot_seed):
    return AerSimulator(seed_simulator=shot_seed)
def bind_transpiled(t_circuit, feature_map, ansatz, x_vals, w_vals):
    name_to_val = {}
    for p, v in zip(feature_map.parameters, x_vals): name_to_val[p.name] = float(v)
    for p, v in zip(ansatz.parameters, w_vals): name_to_val[p.name] = float(v)
    return t_circuit.assign_parameters({p: name_to_val[p.name] for p in t_circuit.parameters})
def eval_exact_statevector_path(task, seed, final_ref):
    ckpt = load_checkpoint(Path(final_ref['checkpoint']), torch.device('cpu'))
    model = build_model(task, 'hybrid', seed, dropout_p=0.0, device=torch.device('cpu'))
    model.load_state_dict(ckpt['model_state_dict'])
    loaders = get_loaders(task, seed, quick=False)
    res = evaluate(model, loaders['test'], nn.CrossEntropyLoss(), torch.device('cpu'))
    return res
def get_features_only(model, loader, device='cpu'):
    model.eval(); feats=[]; labels=[]
    with torch.no_grad():
        for x,y in loader:
            x=x.to(device); y=y.to(device)
            feat = model.backbone(x)
            feat = math.pi * torch.tanh(feat)
            feats.append(feat.cpu()); labels.append(y.cpu())
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()
def run_shot_condition(feature_map, ansatz, t_circuit, observables, feats, labels, w_vals, rw, rb, backend, shots, shot_seed):
    est = BackendEstimatorV2(backend=backend, options={"seed_simulator": shot_seed})
    est.options.default_shots = shots
    preds=[]; probs_loss_sum=0.0
    n = len(feats)
    batch_size = 32
    for start in range(0, n, batch_size):
        end = min(start+batch_size, n)
        pubs = []
        for i in range(start, end):
            bound = bind_transpiled(t_circuit, feature_map, ansatz, feats[i], w_vals)
            pubs.append((bound, observables))
        job = est.run(pubs)
        res = job.result()
        for j, i in enumerate(range(start, end)):
            evs = np.array(res[j].data.evs, dtype=float).reshape(-1)
            logits = evs @ rw.T + rb
            pred = int(np.argmax(logits))
            preds.append(pred)
            z = logits - logits.max()
            logp = z - np.log(np.exp(z).sum())
            probs_loss_sum += float(-logp[int(labels[i])])
    preds=np.array(preds)
    acc = float((preds==labels).mean())
    loss = probs_loss_sum / n
    return {'accuracy': acc, 'loss': loss, 'n': int(n), 'preds': preds.tolist()}
def confusion_from_preds(labels, preds, n_classes):
    cm = [[0 for _ in range(n_classes)] for __ in range(n_classes)]
    for t,p in zip(labels, preds): cm[int(t)][int(p)] += 1
    return cm
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', default='binary,fourclass')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--shot-seeds', default='0,1,2,3,4')
    ap.add_argument('--shots', type=int, default=1024)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    quick = args.quick
    tasks = [t.strip() for t in args.tasks.split(',') if t.strip()]
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    shot_seeds = [int(s) for s in args.shot_seeds.split(',') if s.strip()]
    out_path = Path(args.out) if args.out else Path('results/phase5_noisy_quick.json' if quick else 'results/phase5_noisy.json')
    if out_path.exists(): raise SystemExit(f'REFUSING: {out_path} exists')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final = json.load(open('results/final_test.json'))
    final_map = {(r['task'],r['model'],r['seed']): r for r in final['runs']}
    result = {'status':'completed','quick':quick,'note':'Phase 5 noisy inference on frozen epoch-12 no-dropout hybrid weights. Same test set as final_test.json. This file must never be used to choose or change anything.','transpile_settings':TRANSPILE_KW,'noise_model':{'two_qubit_depolarizing_p':0.015,'readout_error_p':0.03,'target_gate':'cx','basis_gates':['rz','sx','x','cx']},'shots':args.shots,'shot_seeds':shot_seeds,'training_seeds':seeds,'tasks':tasks,'runs':[]}
    print('=== A1 CHECK: exact statevector reproduces final_test.json (same code path) ===')
    for task in tasks:
        for seed in seeds:
            ref = final_map[(task,'hybrid',seed)]
            res = eval_exact_statevector_path(task, seed, ref)
            acc_exact = (res['accuracy'] == ref['test_accuracy'])
            loss_diff = abs(res['loss'] - ref['test_loss'])
            ok = acc_exact and (loss_diff < 1e-6)
            print(json.dumps({'task':task,'seed':seed,'repro_acc':res['accuracy'],'ref_acc':ref['test_accuracy'],'acc_exact':acc_exact,'repro_loss':res['loss'],'ref_loss':ref['test_loss'],'loss_abs_diff':loss_diff,'PASS':ok}))
            if not ok: raise SystemExit(f'A1 FAILED for {task} seed {seed}')
    print('\n=== B: NOISY INFERENCE ===')
    for task in tasks:
        cfg = TASK_CFG[task]; n_qubits=cfg['n_qubits']; n_classes=cfg['n_classes']
        feature_map, ansatz, circuit, t_circuit, observables = make_circuit(n_qubits)
        for seed in seeds:
            t0 = time.perf_counter()
            ref = final_map[(task,'hybrid',seed)]
            ckpt = load_checkpoint(Path(ref['checkpoint']), torch.device('cpu'))
            model = build_model(task,'hybrid',seed,dropout_p=0.0,device=torch.device('cpu'))
            model.load_state_dict(ckpt['model_state_dict'])
            loaders = get_loaders(task,seed,quick=quick)
            test_loader = loaders['test']
            exact = evaluate(model, test_loader, nn.CrossEntropyLoss(), torch.device('cpu'))
            model.eval(); exact_preds=[]; labels_all=[]
            with torch.no_grad():
                for x,y in test_loader:
                    logits=model(x); exact_preds.extend(logits.argmax(dim=1).tolist()); labels_all.extend(y.tolist())
            exact_preds=np.array(exact_preds); labels_all=np.array(labels_all)
            assert exact['accuracy'] == ref['test_accuracy']
            assert abs(exact['loss'] - ref['test_loss']) < 1e-6
            feats, labels = get_features_only(model, test_loader)
            assert np.array_equal(labels, labels_all)
            w_vals = ckpt['model_state_dict']['qnn.weight'].detach().cpu().numpy()
            rw = ckpt['model_state_dict']['readout.weight'].detach().cpu().numpy()
            rb = ckpt['model_state_dict']['readout.bias'].detach().cpu().numpy()
            run_rec = {'task':task,'model':'hybrid','seed':seed,'checkpoint':ref['checkpoint'],'exact_statevector':{'accuracy':exact['accuracy'],'loss':exact['loss'],'n':exact['count'],'matches_final_test_accuracy':exact['accuracy']==ref['test_accuracy'],'matches_final_test_loss_lt_1e-6':abs(exact['loss']-ref['test_loss'])<1e-6},'shot_noise_only':[],'noisy':[]}
            for ss in shot_seeds:
                backend = make_noiseless_backend(ss)
                r = run_shot_condition(feature_map, ansatz, t_circuit, observables, feats, labels, w_vals, rw, rb, backend, args.shots, ss)
                pred_diff = int((np.array(r['preds']) != exact_preds).sum())
                r_out = {'shot_seed': ss, 'shots': args.shots, 'accuracy': r['accuracy'], 'loss': r['loss'], 'n': r['n'], 'pred_differs_from_exact_count': pred_diff}
                if seed == 0: r_out['confusion_matrix'] = confusion_from_preds(labels, r['preds'], n_classes)
                run_rec['shot_noise_only'].append(r_out)
                print(json.dumps({'task':task,'seed':seed,'condition':'shot_noise_only','shot_seed':ss,'acc':r['accuracy'],'loss':r['loss'],'pred_diff':pred_diff}))
                backend_n = make_noisy_backend(n_qubits, ss)
                rn = run_shot_condition(feature_map, ansatz, t_circuit, observables, feats, labels, w_vals, rw, rb, backend_n, args.shots, ss)
                pred_diff_n = int((np.array(rn['preds']) != exact_preds).sum())
                rn_out = {'shot_seed': ss, 'shots': args.shots, 'accuracy': rn['accuracy'], 'loss': rn['loss'], 'n': rn['n'], 'pred_differs_from_exact_count': pred_diff_n}
                if seed == 0: rn_out['confusion_matrix'] = confusion_from_preds(labels, rn['preds'], n_classes)
                run_rec['noisy'].append(rn_out)
                print(json.dumps({'task':task,'seed':seed,'condition':'noisy','shot_seed':ss,'acc':rn['accuracy'],'loss':rn['loss'],'pred_diff':pred_diff_n}))
            dt = time.perf_counter()-t0
            run_rec['seconds'] = dt
            result['runs'].append(run_rec)
            print(f'DONE {task} seed={seed} seconds={dt:.2f}')
            out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    def mean_std(vals):
        a=np.array(vals,dtype=float); return {'mean':float(a.mean()), 'std_sample_ddof1': float(a.std(ddof=1)) if len(a)>1 else 0.0, 'n':int(len(a))}
    summaries={}
    for task in tasks:
        summaries[task]={}; per_seed=[]
        for seed in seeds:
            rr = next(r for r in result['runs'] if r['task']==task and r['seed']==seed)
            exact=rr['exact_statevector']
            sno=[x['accuracy'] for x in rr['shot_noise_only']]; snl=[x['loss'] for x in rr['shot_noise_only']]; sno_diff=[x['pred_differs_from_exact_count'] for x in rr['shot_noise_only']]
            ny=[x['accuracy'] for x in rr['noisy']]; nyl=[x['loss'] for x in rr['noisy']]; ny_diff=[x['pred_differs_from_exact_count'] for x in rr['noisy']]
            drop_noisy_minus_exact = [a - exact['accuracy'] for a in ny]
            drop_noisy_minus_shotonly = [ny[i]-sno[i] for i in range(len(ny))]
            drop_shotonly_minus_exact = [a - exact['accuracy'] for a in sno]
            per_seed.append({'seed':seed,'exact_statevector':exact,'shot_noise_only':{'accuracy':mean_std(sno),'loss':mean_std(snl),'pred_differs_from_exact_count':mean_std(sno_diff)},'noisy':{'accuracy':mean_std(ny),'loss':mean_std(nyl),'pred_differs_from_exact_count':mean_std(ny_diff)},'drops':{'noisy_minus_exact_accuracy':mean_std(drop_noisy_minus_exact),'noisy_minus_shot_noise_only_accuracy':mean_std(drop_noisy_minus_shotonly),'shot_noise_only_minus_exact_accuracy':mean_std(drop_shotonly_minus_exact)}})
        summaries[task]['per_training_seed']=per_seed
        summaries[task]['across_training_seeds_mean_of_seed_means'] = {'exact_statevector_accuracy': mean_std([s['exact_statevector']['accuracy'] for s in per_seed]),'exact_statevector_loss': mean_std([s['exact_statevector']['loss'] for s in per_seed]),'shot_noise_only_accuracy_mean_over_shotseeds': mean_std([s['shot_noise_only']['accuracy']['mean'] for s in per_seed]),'noisy_accuracy_mean_over_shotseeds': mean_std([s['noisy']['accuracy']['mean'] for s in per_seed]),'noisy_minus_exact_accuracy_mean_over_shotseeds': mean_std([s['drops']['noisy_minus_exact_accuracy']['mean'] for s in per_seed]),'noisy_minus_shot_noise_only_accuracy_mean_over_shotseeds': mean_std([s['drops']['noisy_minus_shot_noise_only_accuracy']['mean'] for s in per_seed]),'shot_noise_only_minus_exact_accuracy_mean_over_shotseeds': mean_std([s['drops']['shot_noise_only_minus_exact_accuracy']['mean'] for s in per_seed])}
    result['summaries']=summaries
    out_path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('SAVED', out_path)
    print(json.dumps(summaries, indent=2))
if __name__=='__main__': main()
