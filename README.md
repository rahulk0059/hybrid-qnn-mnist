# Hybrid QNN MNIST (Qiskit + PyTorch)

## Overview
Small hybrid quantum-classical MNIST classifier (Qiskit `EstimatorQNN` / `TorchConnector` + PyTorch CNN backbone) with a matched classical twin baseline. Primary comparison is **no-dropout** (`dropout_p=0.0`) for hybrid and twin, selected by validation (see Deviations). All reported numbers come from actual run artifacts in `results/*.json` / JSONL logs; `results/summary_tables.md` is generated from those files by `make_report.py`.

### Architecture (high level)
```
Input (1x28x28 MNIST)
  -> CNNBackbone: Conv5(1->2)+ReLU+MaxPool2, Conv5(2->16)+ReLU+MaxPool2, Flatten(256)
  -> FC(256->64)+ReLU -> FC(64->n_qubits)  [bottleneck]
  -> angle encoding: pi * tanh(features)
  -> Hybrid: EstimatorQNN (ZZFeatureMap reps=1 + RealAmplitudes reps=2), n_qubits=2/4
             observables [Z on each qubit] -> n_qubits expectation values
     Twin:   Linear(n_qubits,n_qubits)+tanh (classical replacement, same interface)
  -> Linear readout (n_qubits -> n_classes)
```
Parameter counts (from `results/final_test.json`): binary hybrid 17458 (qnn=6, classical=17452), binary twin 17458 (qnn=0, classical=17458); 4-class hybrid 17608 (qnn=12, classical=17596), 4-class twin 17616 (qnn=0, classical=17616).

## Setup (Windows / PowerShell, Python 3.12)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Pinned deps (`requirements.txt`): `qiskit-machine-learning==0.9.0`, `qiskit==2.1.2`, `qiskit-aer==0.17.1`, `torch==2.5.1`, `torchvision==0.20.1`, `numpy==2.2.4`, `matplotlib==3.10.1`.

## Reproduce commands
Smoke/sanity (no final artifacts written to `results/`):
```powershell
.\.venv\Scripts\python.exe main.py --quick
```
Quick validation run (writes under `results/nodropout_quick/` / quick result files):
```powershell
.\.venv\Scripts\python.exe run_nodropout_val.py --quick --threads 4
```
Full no-dropout validation runs (writes `results/nodropout/*`):
```powershell
.\.venv\Scripts\python.exe run_nodropout_val.py --threads 4
```
Final one-time clean test evaluation (refuses if `results/final_test.json` exists):
```powershell
.\.venv\Scripts\python.exe final_test_eval.py --variant nodropout --out results/final_test.json --threads 4
```
Phase 5 noisy evaluation (writes `results/phase5_noisy.json`, refuses if exists; does not change any model/selection):
```powershell
.\.venv\Scripts\python.exe phase5_eval_split.py
```
Regenerate report/figures from existing JSON artifacts:
```powershell
.\.venv\Scripts\python.exe phase6_circuit_regime.py
.\.venv\Scripts\python.exe make_report.py
```

## Protocol
- **Data** (from `results/final_test.json` `runs[].data_config`): binary digits (0,1), n_train=500, n_val=100, n_test=200, batch 64; 4-class digits (0,1,2,3), n_train=1000, n_val=200, n_test=400, batch 64. Normalization mean=0.1307 std=0.3081. Deterministic subset sampling per seed.
- **Seeds**: 0,1,2 for training/selection; Phase 5 shot seeds [0,1,2,3,4] for noisy/shots evaluation only.
- **Validation used for every decision**: model variant choice (no-dropout vs spec-faithful dropout) was selected on validation; test was not used for selection.
- **Test evaluated once**: `final_test_eval.py` refuses to overwrite an existing output (`results/final_test.json` exists and is the clean final evaluation). Final checkpoints loaded are epoch 12 (asserted by evaluator).
- **Phase 5 on frozen weights**: same frozen epoch-12 hybrid checkpoints, same test set, evaluated under exact/shot-noise-only/noisy conditions; writes separate `results/phase5_noisy.json`; never used to choose or change anything.
- **Determinism**: seeds set for Python/NumPy/Torch/CUDA and Qiskit algorithm globals before each model construction; dedicated DataLoader generator; dedicated TorchConnector initial-weight generator.

## Results (from `results/summary_tables.md`, generated from JSON)
See [`results/summary_tables.md`](results/summary_tables.md) for full tables. Key values (mean +/- sample std, ddof=1, n=3):

| Task | Hybrid acc | Twin acc | Paired acc diff (hybrid-twin) | Hybrid loss | Twin loss | Paired loss diff |
|---|---:|---:|---:|---:|---:|---:|
| Binary (n_test=200) | 1.0000 +/- 0.0000 | 0.9983 +/- 0.0029 | 0.0017 +/- 0.0029 | 0.089237 +/- 0.030974 | 0.099241 +/- 0.013612 | -0.010004 +/- 0.041723 |
| 4-class (n_test=400) | 0.9658 +/- 0.0293 | 0.9750 +/- 0.0090 | -0.0092 +/- 0.0204 | 0.279225 +/- 0.087820 | 0.154463 +/- 0.040796 | 0.124762 +/- 0.078490 |

Paired-difference rule (per AGENTS/spec): if |mean difference| < seed-to-seed std of that difference, report “no measurable difference”. By that rule: binary acc/loss no measurable difference; 4-class acc no measurable difference; 4-class loss diff is larger than its seed std but this is reported as a measured difference only, not an advantage claim.

Figures (generated): `results/figures/test_accuracy_per_seed.png`, `results/figures/phase5_loss_by_condition.png`, `results/figures/grad_norms_mean_std.png`, confusion matrices in `results/figures/`.

## Noisy inference (Phase 5, frozen hybrid weights)
Source: `results/phase5_noisy.json` (also summarized in `results/summary_tables.md`).

Conditions: exact statevector; Aer shot-noise-only (shots=1024); Aer noisy (shots=1024, 2q depolarizing p=0.015 on `cx`, readout p=0.03). 5 shot seeds [0-4], 3 training seeds. Split pipeline avoids EstimatorQNN transpiled-path mismatch (see Known issues).

Across training seeds (mean +/- sample std, n=3, over per-seed shot-seed means):
- Binary: exact acc 1.0000 +/- 0.0000, shot-only acc 1.0000 +/- 0.0000, noisy acc 1.0000 +/- 0.0000; noisy-exact acc drop 0.000000 +/- 0.000000; noisy-shot-only acc drop 0.000000 +/- 0.000000.
- 4-class: exact acc 0.9658 +/- 0.0293, shot-only acc 0.9660 +/- 0.0290, noisy acc 0.9667 +/- 0.0291; noisy-exact acc drop 0.000833 +/- 0.000289; noisy-shot-only acc drop 0.000667 +/- 0.000289.

Loss-vs-accuracy distinction: in these runs accuracy changes are small/near-zero while loss increases under noise (see per-seed loss values in `results/summary_tables.md` and `results/phase5_noisy.json`), so loss is the more sensitive noise indicator here. This is an observed measurement, not a noise-tolerance claim.

## Descriptive circuit-regime check (validation, exact)
Source: `results/circuit_regime.json` (validation data, 6 final hybrid checkpoints, exact StatevectorEstimator on transpiled circuit). Angles are after `pi*tanh` bottleneck.
- binary seed 0 (n_val=100): angle std=0.118936, max|angle|=0.208599, mean|Z| overall=0.777970, mean|Z| per qubit=[0.78438, 0.771561]
- binary seed 1 (n_val=100): angle std=0.995358, max|angle|=1.707965, mean|Z| overall=0.590274, mean|Z| per qubit=[0.875878, 0.30467]
- binary seed 2 (n_val=100): angle std=0.122936, max|angle|=0.205639, mean|Z| overall=0.904880, mean|Z| per qubit=[0.907933, 0.901828]
- fourclass seed 0 (n_val=200): angle std=0.830825, max|angle|=2.392402, mean|Z| overall=0.410761, mean|Z| per qubit=[0.614455, 0.386534, 0.318703, 0.323353]
- fourclass seed 1 (n_val=200): angle std=0.293194, max|angle|=0.479472, mean|Z| overall=0.425921, mean|Z| per qubit=[0.356936, 0.490937, 0.445192, 0.410621]
- fourclass seed 2 (n_val=200): angle std=0.297140, max|angle|=1.031489, mean|Z| overall=0.444582, mean|Z| per qubit=[0.477349, 0.45673, 0.36351, 0.48074]

## Deviations from handbook
- **No-dropout primary (documented validation-selected deviation)**: handbook CNN uses `Dropout2d(p=0.5)`; primary runs use `dropout_p=0.0` for both hybrid and twin. Validation evidence (spec-faithful dropout check, `results/spec_faithful/README.md`): 4-class hybrid seed 0 under dropout showed train-mode no_grad val acc 0.75 vs eval-mode 0.185 (same weights/data; eval-mode used for selection/checkpointing), causing wrong-epoch selection; classical twin remained stable. No-dropout removed this failure mode.
- **4-class data sizes**: 4-class uses n_train=1000/n_val=200/n_test=400 as recorded in `results/final_test.json` (binary uses 500/100/200).
- **12 epochs** used for the recorded runs (see run artifacts).

## Known issues / honest notes
- **EstimatorQNN + transpiled-circuit mismatch (unresolved, avoided)**: direct Statevector binding on transpiled circuit matched untranspiled to ~1e-15 (pred diff 0) in probes/gates, but passing transpiled circuits through EstimatorQNN produced a large mismatch in quick diagnosis (EstimatorQNN rewrites circuit params to `inputs[]/weights[]` internal names/objects). Phase 5 uses a verified split pipeline (direct estimator + explicit name-based parameter binding + `apply_layout` when present); gate checks A/B passed (`results/logs/phase5_gate.log`, `results/phase5_noisy.json` metadata).
- **Early nondeterminism / dropout-dependent failure fixed**: nondeterminism traced to unseeded TorchConnector initial-weight generator and missing per-model seeding; fixed by explicit seeding. Dropout caused train/eval-mode evaluation mismatch for hybrid 4-class (see deviation above); fixed by using no-dropout as primary variant after validation.
- **Interrupted 4-class run**: see `results/partial/` (interrupted run artifact retained).
- **Superseded Phase 3 results**: `results/phase3_metrics_superseded.json` retained; primary no-dropout results are in `results/nodropout/` and final test in `results/final_test.json`.

## Limitations
- Simulator only (StatevectorEstimator / AerSimulator); no hardware results.
- Small MNIST subsets (binary 500/100/200, 4-class 1000/200/400).
- 3 training seeds.
- 4-class hybrid seed 0 was still improving at epoch 12 in recorded logs (no early-stopping/longer-run claim made).
- Simplistic noise model: 2-qubit depolarizing on `cx` and readout error only; no single-qubit gate noise, no decoherence/T1/T2, no crosstalk.

## What this project does NOT claim
- No quantum advantage.
- No speed advantage (hybrid training/eval is much slower than the classical twin in these runs; no speedup claim).
- No hardware results.
- No noise-tolerance claim relative to a classical model.
- No claim that the handbook's reference numbers were reproduced or contradicted.
