import argparse, json, math, time, warnings
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from qiskit import transpile
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.quantum_info import SparsePauliOp
from qiskit.primitives import StatevectorEstimator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

from mnist_loader import get_mnist_loaders
from hybrid_net import HybridMNISTClassifier

warnings.filterwarnings("ignore", category=DeprecationWarning)

def build_qnn(n_qubits, estimator, pass_manager=None):
    feature_map = ZZFeatureMap(n_qubits, reps=1)
    ansatz = RealAmplitudes(n_qubits, reps=2)
    circuit = feature_map.compose(ansatz)
    # decompose to basis gates so Aer noise model targets cx
    circuit = transpile(circuit, basis_gates=['rz','sx','x','cx'], optimization_level=1)
    observables = []
    for i in range(n_qubits):
        label = ["I"] * n_qubits
        label[i] = "Z"
        observables.append(SparsePauliOp("".join(label)))
    qnn = EstimatorQNN(
        circuit=circuit,
        estimator=estimator,
        observables=observables,
        input_params=feature_map.parameters,
        weight_params=ansatz.parameters,
        input_gradients=True,  # not used for inference but keeps structure
        pass_manager=pass_manager,
    )
    return qnn, circuit, feature_map, ansatz, observables

def load_hybrid(ckpt_path, n_qubits, n_classes, estimator, pass_manager=None):
    ck = torch.load(ckpt_path, map_location='cpu')
    qnn, circuit, fm, ans, obs = build_qnn(n_qubits, estimator, pass_manager)
    conn = TorchConnector(qnn, initial_weights=np.zeros(qnn.num_weights))
    model = HybridMNISTClassifier(n_qubits=n_qubits, qnn_seed=0, dropout_p=0.0)
    # replace qnn connector with the estimator-backed one
    model.qnn = conn
    sd = ck['model_state_dict']
    model.load_state_dict(sd)
    model.eval()
    return model, ck, circuit, fm, ans, obs

def eval_model(model, loader, device='cpu', max_batches=None):
    model.eval()
    correct = 0; total = 0; loss_sum=0.0
    crit = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for bi,(x,y) in enumerate(loader):
            x,y=x.to(device), y.to(device)
            logits=model(x)
            loss_sum += crit(logits,y).item()
            pred = logits.argmax(dim=1)
            correct += (pred==y).sum().item()
            total += y.numel()
            if max_batches is not None and (bi+1)>=max_batches:
                break
    return {'loss': loss_sum/total, 'accuracy': correct/total, 'n': total, 'correct': correct}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--shots', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(4)
    results = {}

    # Transpilation / gate count report
    print('=== TRANSPILATION / GATE COUNTS ===')
    for n_qubits, label in [(2,'binary_2q'), (4,'fourclass_4q')]:
        fm = ZZFeatureMap(n_qubits, reps=1)
        ans = RealAmplitudes(n_qubits, reps=2)
        qc = fm.compose(ans)
        t = transpile(qc, basis_gates=['rz','sx','x','cx'], optimization_level=1)
        ops = dict(t.count_ops())
        info = {
            'n_qubits': n_qubits,
            'original_ops': {str(k):int(v) for k,v in qc.count_ops().items()},
            'original_2q': int(qc.num_nonlocal_gates()),
            'transpiled_ops': {str(k):int(v) for k,v in t.count_ops().items()},
            'transpiled_2q': int(t.num_nonlocal_gates()),
            'transpiled_depth': int(t.depth()),
            'basis_gates': ['rz','sx','x','cx'],
            'note': 'transpile to rz,sx,x,cx so rzz/ZZFeatureMap decomposes into cx gates targeted by noise model'
        }
        results[label] = info
        print(label, json.dumps(info))

    # Noise probe on one circuit
    print('\n=== NOISE PROBE 2Q ===')
    n_qubits = 2
    fm = ZZFeatureMap(n_qubits, reps=1)
    ans = RealAmplitudes(n_qubits, reps=2)
    qc = fm.compose(ans)
    obs = SparsePauliOp('ZI')
    rng = np.random.default_rng(42)
    input_vals = rng.normal(0, 1, size=len(fm.parameters))
    weight_vals = rng.normal(0, 0.1, size=len(ans.parameters))
    param_order = list(qc.parameters)
    name_to_val = {}
    for p,v in zip(fm.parameters, input_vals): name_to_val[p.name]=v
    for p,v in zip(ans.parameters, weight_vals): name_to_val[p.name]=v
    bound = qc.assign_parameters({p: name_to_val[p.name] for p in param_order})
    tbound = transpile(bound, basis_gates=['rz','sx','x','cx'], optimization_level=1)

    sv_est = StatevectorEstimator()
    pub = (tbound, obs)
    ideal = float(sv_est.run([pub]).result()[0].data.evs)
    print('ideal <ZI> =', ideal)

    aer_noiseless = AerEstimator(options={"run_options": {"shots": args.shots, "seed": 0}, "backend_options": {"seed_simulator": 0}})
    noiseless = float(aer_noiseless.run([pub]).result()[0].data.evs)
    print(f'noiseless shots={args.shots} <ZI> =', noiseless)

    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(depolarizing_error(0.015, 2), ['cx'])
    ro = ReadoutError([[0.97, 0.03],[0.03, 0.97]])
    for q in range(n_qubits):
        noise.add_readout_error(ro, [q])
    aer_noisy = AerEstimator(options={
        "backend_options": {"noise_model": noise, "seed_simulator": 0},
        "run_options": {"shots": args.shots, "seed": 0},
    })
    noisy = float(aer_noisy.run([pub]).result()[0].data.evs)
    print(f'noisy shots={args.shots} <ZI> =', noisy)

    shot_std = math.sqrt(max(0.0, 1.0 - ideal*ideal) / args.shots)
    diff = abs(noisy - ideal)
    print(f'shot_noise_std_estimate (sqrt((1-<Z>^2)/shots)) = {shot_std}')
    print(f'abs(noisy-ideal) = {diff}')
    print(f'noisy_differs_by_more_than_shot_std = {diff > shot_std}')
    print(f'ratio diff/shot_std = {diff/shot_std if shot_std>0 else None}')
    results['noise_probe_2q'] = {
        'n_qubits': n_qubits, 'observable': 'ZI', 'shots': args.shots,
        'ideal': ideal, 'noiseless_shots': noiseless, 'noisy': noisy,
        'shot_noise_std_estimate': shot_std, 'abs_noisy_minus_ideal': diff,
        'diff_exceeds_shot_std': diff > shot_std, 'ratio': diff/shot_std if shot_std>0 else None,
        'noise_model': {'two_qubit_depolarizing_p':0.015,'readout_error':0.03,'target':'cx'},
        'basis_gates': ['rz','sx','x','cx'], 'seed': 0,
    }

    # Also probe 4-qubit
    print('\n=== NOISE PROBE 4Q ===')
    n_qubits = 4
    fm4 = ZZFeatureMap(n_qubits, reps=1)
    ans4 = RealAmplitudes(n_qubits, reps=2)
    qc4 = fm4.compose(ans4)
    obs4 = SparsePauliOp('ZIII')
    param_order4 = list(qc4.parameters)
    name_to_val4 = {}
    for p,v in zip(fm4.parameters, rng.normal(0,1,size=len(fm4.parameters))): name_to_val4[p.name]=v
    for p,v in zip(ans4.parameters, rng.normal(0,0.1,size=len(ans4.parameters))): name_to_val4[p.name]=v
    bound4 = qc4.assign_parameters({p: name_to_val4[p.name] for p in param_order4})
    tbound4 = transpile(bound4, basis_gates=['rz','sx','x','cx'], optimization_level=1)
    pub4 = (tbound4, obs4)
    ideal4 = float(StatevectorEstimator().run([pub4]).result()[0].data.evs)
    noiseless4 = float(AerEstimator(options={"run_options": {"shots": args.shots, "seed": 0}, "backend_options": {"seed_simulator": 0}}).run([pub4]).result()[0].data.evs)
    noise4 = NoiseModel()
    noise4.add_all_qubit_quantum_error(depolarizing_error(0.015,2), ['cx'])
    ro = ReadoutError([[0.97,0.03],[0.03,0.97]])
    for q in range(n_qubits): noise4.add_readout_error(ro,[q])
    noisy4 = float(AerEstimator(options={"backend_options":{"noise_model":noise4,"seed_simulator":0}, "run_options":{"shots":args.shots,"seed":0}}).run([pub4]).result()[0].data.evs)
    shot_std4 = math.sqrt(max(0.0, 1.0 - ideal4*ideal4)/args.shots)
    diff4 = abs(noisy4-ideal4)
    print('ideal <ZIII> =', ideal4)
    print(f'noiseless shots={args.shots} <ZIII> =', noiseless4)
    print(f'noisy shots={args.shots} <ZIII> =', noisy4)
    print(f'shot_noise_std_estimate = {shot_std4}')
    print(f'abs(noisy-ideal) = {diff4}')
    print(f'noisy_differs_by_more_than_shot_std = {diff4 > shot_std4}')
    print(f'ratio diff/shot_std = {diff4/shot_std4 if shot_std4>0 else None}')
    results['noise_probe_4q'] = {
        'n_qubits':4,'observable':'ZIII','shots':args.shots,'ideal':ideal4,'noiseless_shots':noiseless4,'noisy':noisy4,
        'shot_noise_std_estimate':shot_std4,'abs_noisy_minus_ideal':diff4,'diff_exceeds_shot_std':diff4>shot_std4,
        'ratio':diff4/shot_std4 if shot_std4>0 else None,
        'noise_model': {'two_qubit_depolarizing_p':0.015,'readout_error':0.03,'target':'cx'},
        'basis_gates': ['rz','sx','x','cx'], 'seed':0}

    # Timing: one batch of 16 test images per condition per hybrid model (seed 0 as representative)
    print('\n=== TIMING (1 batch of 16 test images, hybrid seed 0) ===')
    timing = {}
    final = json.load(open('results/final_test.json'))
    final_map = {(r['task'],r['model'],r['seed']): r for r in final['runs']}

    for task, n_qubits, n_classes, digits, n_test, n_train, n_val in [
        ('binary',2,2,(0,1),200,500,100), ('fourclass',4,4,(0,1,2,3),400,1000,200)
    ]:
        loaders = get_mnist_loaders(digits=digits, n_train=n_train, n_val=n_val, n_test=n_test, batch_size=16, seed=0, quick=False)
        test_loader = loaders['test']
        batch = next(iter(test_loader))
        batch_loader = [batch]
        ckpt = f'results/nodropout/checkpoints/{task}_hybrid_seed0_nodropout.pt'
        for cond_name in ['statevector','aer_noiseless_shots','aer_noisy_shots']:
            if cond_name=='statevector':
                est = StatevectorEstimator(seed=0)
            elif cond_name=='aer_noiseless_shots':
                est = AerEstimator(options={"run_options": {"shots": args.shots, "seed": 0}, "backend_options": {"seed_simulator": 0}})
            else:
                noise = NoiseModel()
                noise.add_all_qubit_quantum_error(depolarizing_error(0.015,2), ['cx'])
                ro = ReadoutError([[0.97,0.03],[0.03,0.97]])
                for q in range(n_qubits): noise.add_readout_error(ro,[q])
                est = AerEstimator(options={"backend_options":{"noise_model":noise,"seed_simulator":0}, "run_options":{"shots":args.shots,"seed":0}})
            model, ck, circuit, fm, ans, obs = load_hybrid(ckpt, n_qubits, n_classes, est)
            t0=time.perf_counter()
            out = eval_model(model, batch_loader)
            dt=time.perf_counter()-t0
            rec = {'task':task,'condition':cond_name,'batch_size':len(batch[1]),'seconds':dt,'n':out['n'],'accuracy':out['accuracy']}
            print(json.dumps(rec))
            timing.setdefault(task,{})[cond_name]=rec

    # projections
    print('\n=== PROJECTIONS ===')
    proj = {}
    for task, n_test in [('binary',200),('fourclass',400)]:
        proj[task] = {}
        for cond, rec in timing[task].items():
            per_image = rec['seconds']/rec['n']
            per_seed = per_image * n_test
            all_seeds_1shot = per_seed * 3
            proj[task][cond] = {
                'seconds_per_batch16': rec['seconds'],
                'seconds_per_image': per_image,
                'seconds_per_seed_testset': per_seed,
                'seconds_all_3_seeds_1run': all_seeds_1shot,
                'minutes_all_3_seeds_1run': all_seeds_1shot/60,
            }
            print(task, cond, json.dumps(proj[task][cond]))
    # budget proposal
    print('\n=== BUDGET / SHOT-SEED PROPOSAL ===')
    for task in ['binary','fourclass']:
        sv = proj[task]['statevector']['seconds_all_3_seeds_1run']
        noiseless = proj[task]['aer_noiseless_shots']['seconds_all_3_seeds_1run']
        noisy = proj[task]['aer_noisy_shots']['seconds_all_3_seeds_1run']
        for nseeds in [1,3,5]:
            total = sv + nseeds*(noiseless+noisy)
            print(f'{task} shot_seeds={nseeds} total_seconds={total:.1f} total_minutes={total/60:.2f} total_hours={total/3600:.2f}')
    for nseeds in [1,3,5]:
        total=0
        for task in ['binary','fourclass']:
            sv = proj[task]['statevector']['seconds_all_3_seeds_1run']
            noiseless = proj[task]['aer_noiseless_shots']['seconds_all_3_seeds_1run']
            noisy = proj[task]['aer_noisy_shots']['seconds_all_3_seeds_1run']
            total += sv + nseeds*(noiseless+noisy)
        print(f'COMBINED shot_seeds={nseeds} total_seconds={total:.1f} total_minutes={total/60:.2f} total_hours={total/3600:.2f}')

    out = {'transpilation': {k:v for k,v in results.items() if k not in ('noise_probe_2q','noise_probe_4q')}, 'noise_probe_2q': results['noise_probe_2q'], 'noise_probe_4q': results['noise_probe_4q'], 'timing': timing, 'projections': proj}
    Path('results/phase5_probe.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print('\nSAVED results/phase5_probe.json')

if __name__=='__main__':
    main()
