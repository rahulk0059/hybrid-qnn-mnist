# Hybrid QNN MNIST (Qiskit + PyTorch)

**Hybrid Quantum-Classical Neural Network for MNIST Digit Classification** (1M1B Quantum Computing Internship, Handbook Project 21)

## What this project is
A small quantum circuit (2 or 4 qubits) is used as a trainable layer inside a PyTorch neural network. A CNN turns an MNIST image into a few numbers, the circuit processes them, and a linear layer picks the digit. The model is compared with an identical classical network (the "classical twin"), and its trained weights are then tested under simulated quantum noise. Finding: accuracy is the same within run-to-run variation, the hybrid is far slower to simulate, simulated noise raised the loss but not the accuracy, and no quantum advantage is claimed.

## Results at a glance
Final test set, mean ± sample std over 3 seeds (source: `results/final_test.json`; full tables in `results/summary_tables.md`).

| Task | Hybrid accuracy | Twin accuracy | Hybrid test loss | Twin test loss |
|---|---|---|---|---|
| Binary (digits 0-1, 200 test images) | 1.000 ± 0.000 | 0.998 ± 0.003 | 0.089 ± 0.031 | 0.099 ± 0.014 |
| 4-class (digits 0-3, 400 test images) | 0.966 ± 0.029 | 0.975 ± 0.009 | 0.279 ± 0.088 | 0.154 ± 0.041 |

Training time per run in simulation: binary 163 s (hybrid) vs 0.9 s (twin); 4-class 2,394 s vs 2.0 s.
## Short Summary

- System: a PyTorch CNN backbone feeds pi*tanh angle features to a Qiskit `EstimatorQNN` with a matched classical twin; primary comparison is no-dropout over 2 tasks and 3 seeds.
- Paired comparison labels: if absolute mean hybrid-minus-twin difference < seed-to-seed sample std (ddof=1, n=3), write `no measurable difference`; otherwise write `absolute mean difference >= seed std`. No speed or quantum advantage is claimed.
- Noisy inference on frozen hybrid weights: accuracy changed by less than one test image in every task, loss increased under depolarizing+readout noise, and shot-only loss changes were near zero relative to noisy loss changes.
- Main caveats: simulator-only; small MNIST subsets; no-dropout deviation from the handbook; clean final test evaluated once; development-time test evaluations for dropout variants exist but are not used for selection.

## Overview

Small hybrid quantum-classical MNIST classifier (Qiskit quantum neural network + PyTorch CNN backbone) with a matched classical twin baseline. The primary reported variant is no-dropout; spec-faithful dropout artifacts are a labelled sensitivity check, not the primary result. All reported metrics come from actual run artifacts.

### Architecture (exact layer list from source)

```
CNNBackbone
self.conv1 = nn.Conv2d(1, 2, kernel_size=5)
self.pool = nn.MaxPool2d(2)
self.conv2 = nn.Conv2d(2, 16, kernel_size=5)
self.dropout = nn.Dropout2d(p=self.dropout_p) if self.dropout_p > 0 else nn.Identity()
self.fc1 = nn.Linear(16 * 4 * 4, 64)
self.fc2 = nn.Linear(64, n_features)
forward:
x = torch.relu(self.conv1(x))
x = self.pool(x)
x = torch.relu(self.conv2(x))
x = self.pool(x)
x = self.dropout(x)
x = torch.flatten(x, 1)
x = torch.relu(self.fc1(x))
x = self.fc2(x)

HybridMNISTClassifier
self.backbone = backbone if backbone is not None else CNNBackbone(n_features=n_qubits, dropout_p=dropout_p)
self.qnn = build_torch_connector(n_qubits=n_qubits, feature_reps=1, ansatz_reps=2, initial_weights_scale=0.1, seed=qnn_seed,)
self.readout = nn.Linear(n_qubits, n_qubits)
forward:
x = self.backbone(x)
x = math.pi * torch.tanh(x)
x = self.qnn(x)
x = self.readout(x)

Quantum layer
feature_map = ZZFeatureMap(n_qubits, reps=feature_reps)
ansatz = RealAmplitudes(n_qubits, reps=ansatz_reps)
circuit: QuantumCircuit = feature_map.compose(ansatz)
label = ["I"] * n_qubits
label[i] = "Z"
observables.append(SparsePauliOp("".join(label)))
qnn = EstimatorQNN(
circuit=circuit,
observables=observables,
input_params=feature_map.parameters,
weight_params=ansatz.parameters,
input_gradients=True,
g = torch.Generator()
g.manual_seed(seed)
rand_t = torch.rand(qnn.num_weights, generator=g, dtype=torch.float64)
initial_weights = (initial_weights_scale * (2 * rand_t - 1)).numpy()

ClassicalTwinCNN
self.backbone = backbone if backbone is not None else CNNBackbone(n_features=n_features, dropout_p=dropout_p)
self.twin_hidden = nn.Linear(n_features, n_features)
self.readout = nn.Linear(n_features, n_features)
forward:
x = self.backbone(x)
x = math.pi * torch.tanh(x)
x = torch.tanh(self.twin_hidden(x))
x = self.readout(x)
```

Sources: `hybrid_net.py`, `quantum_layer.py`, and `results/circuit_regime.json`.

- binary (digits 0-1): n_qubits 2; hybrid total/trainable/quantum/classical parameters 17458/17458/6/17452; twin total/trainable/quantum/classical parameters 17458/17458/0/17458. Sources: `results/circuit_regime.json` and `results/final_test.json`.
- fourclass (digits 0-3): n_qubits 4; hybrid total/trainable/quantum/classical parameters 17608/17608/12/17596; twin total/trainable/quantum/classical parameters 17616/17616/0/17616. Sources: `results/circuit_regime.json` and `results/final_test.json`.

## Setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Pinned dependencies: see [`requirements.txt`](requirements.txt).

## Reproduce commands

Argument checks were run with `--help` appended to each script command below; all checks exited `0` and rewrote no result files. Remove `--help` to execute a run.

- `.\.venv\Scripts\python.exe main.py --help`
- `.\.venv\Scripts\python.exe run_nodropout_val.py --task binary --model hybrid --seed 0 --epochs 12 --lr 0.002 --batch-size 16 --threads 4 --out-dir results/nodropout --help`
- `.\.venv\Scripts\python.exe final_test_eval.py --help`
- `.\.venv\Scripts\python.exe phase5_eval_split.py --tasks binary,fourclass --seeds 0,1,2 --shot-seeds 0,1,2,3,4 --shots 1024 --out results/phase5_noisy.json --help`
- `.\.venv\Scripts\python.exe phase6_circuit_regime.py --help`
- `.\.venv\Scripts\python.exe make_report.py --help`
- `.\.venv\Scripts\python.exe make_readme.py --help`

End-to-end order (clean workspace only):

```powershell
$py = '.\.venv\Scripts\python.exe'
$tasks = @('binary', 'fourclass')
$models = @('hybrid', 'twin')
$seeds = @(0, 1, 2)
foreach ($task in $tasks) { foreach ($model in $models) { foreach ($seed in $seeds) {
  & $py run_nodropout_val.py --task $task --model $model --seed $seed --epochs 12 --lr 0.002 --batch-size 16 --threads 4 --out-dir results/nodropout
} } }
& $py final_test_eval.py
& $py phase5_eval_split.py --tasks binary,fourclass --seeds 0,1,2 --shot-seeds 0,1,2,3,4 --shots 1024 --out results/phase5_noisy.json
& $py phase6_circuit_regime.py
& $py make_report.py
& $py make_readme.py
```

Observed wall time per no-dropout run: binary/hybrid 162.892 +/- 2.347 s; binary/twin 0.859 +/- 0.011 s; fourclass/hybrid 2393.675 +/- 32.869 s; fourclass/twin 2.002 +/- 0.631 s. Sources: `results/nodropout/*_summary.json`. These are observed runtimes, not speed claims.

`final_test_eval.py` refuses to overwrite `results/final_test.json`; the clean final test is recorded once and is never regenerated. `phase5_eval_split.py` writes only `results/phase5_noisy.json`. `phase6_circuit_regime.py` rewrites `results/circuit_regime.json` when run without `--help`; in this frozen repo use its `--help` check only unless deliberately regenerating that descriptive artifact.

`main.py --quick` runs a 1-epoch binary hybrid smoke test on a tiny subset; it prints a status and writes no result files. Source: `main.py`.

Regenerate derived documents from existing artifacts:

```powershell
.\.venv\Scripts\python.exe make_report.py
.\.venv\Scripts\python.exe make_readme.py
```

## Protocol

- Training/validation batch size: 16. Source: `results/nodropout/*_summary.json` (`batch_size` and `data_config.batch_size`).
- Evaluation batch size: 16. Source: the checkpoint config at `results/nodropout/checkpoints/binary_hybrid_seed0_nodropout.pt` records `data_config.batch_size`; `results/final_test.json` itself has no `batch_size` or `data_config` field.
- binary (digits 0-1): pool/train/val/test sizes 500/400/100/200; evaluator sizes train/val/test 400/100/200. Sources: `results/nodropout/*_summary.json` and `results/final_test.json` `disjointness_checks`.
- fourclass (digits 0-3): pool/train/val/test sizes 1000/800/200/400; evaluator sizes train/val/test 800/200/400. Sources: `results/nodropout/*_summary.json` and `results/final_test.json` `disjointness_checks`.
- Validation was carved from the training pool: binary 400/100 (pool 500); fourclass 800/200 (pool 1000). Sources: `results/nodropout/*_summary.json`.
- Seeds: [0, 1, 2]; shot seeds: [0, 1, 2, 3, 4]; epochs: 12; learning rate: 0.002; CPU threads: 4. Sources: `results/nodropout/*_summary.json`, `results/final_test.json`, and `results/phase5_noisy.json`.
- Validation-guided decision: Primary variant is no-dropout (deviation from handbook Dropout2d p=0.5), selected on validation only. The final no-dropout checkpoints were evaluated once on the test set (results/final_test.json); see Test-set evaluation scope. Source: `results/final_test.json`.
- Checkpoints: every final-test run has `checkpoint_epoch_asserted=12`; no best-epoch checkpoint selection is recorded. Source: `results/final_test.json` `runs`.
- Phase 5: Phase 5 noisy inference on frozen epoch-12 no-dropout hybrid weights. Same test set as final_test.json. This file must never be used to choose or change anything. Source: `results/phase5_noisy.json`.

## Deviations and measured checks

- Dropout deviation: Primary variant is no-dropout (deviation from handbook Dropout2d p=0.5), selected on validation only. The final no-dropout checkpoints were evaluated once on the test set (results/final_test.json); see Test-set evaluation scope. Source: `results/final_test.json`. Spec-faithful dropout results in `results/spec_faithful/` are a labelled sensitivity check, not the primary result.
- Under spec-faithful dropout, the phase-4 diagnostic recorded the following validation measurements. Source: `results/phase4_diag_val_modes.json`.

| Model | Mode | Validation accuracy | Validation loss |
|---|---:|---:|---:|
| fourclass_hybrid_seed0 | eval | 0.1850 | 1.566246 |
| fourclass_hybrid_seed0 | train_nograd_5avg | 0.7500 | 0.563582 |
| fourclass_twin_seed0 | eval | 0.9400 | 0.268457 |
| fourclass_twin_seed0 | train_nograd_5avg | 0.9280 | 0.317550 |
| binary_hybrid_seed0 | eval | 1.0000 | 0.054378 |
| binary_hybrid_seed0 | train_nograd_5avg | 1.0000 | 0.054555 |
| binary_twin_seed0 | eval | 1.0000 | 0.101158 |
| binary_twin_seed0 | train_nograd_5avg | 1.0000 | 0.101197 |
| binary_hybrid_seed1 | eval | 1.0000 | 0.094007 |
| binary_hybrid_seed1 | train_nograd_5avg | 1.0000 | 0.097117 |
| binary_twin_seed1 | eval | 1.0000 | 0.086474 |
| binary_twin_seed1 | train_nograd_5avg | 0.9920 | 0.103268 |
| binary_hybrid_seed2 | eval | 1.0000 | 0.087653 |
| binary_hybrid_seed2 | train_nograd_5avg | 0.9980 | 0.091465 |
| binary_twin_seed2 | eval | 1.0000 | 0.106663 |
| binary_twin_seed2 | train_nograd_5avg | 0.9980 | 0.109523 |

- Without dropout, all 12 no-dropout summary files have `final_val_eval_mode` accuracy and loss exactly equal to `final_val_train_mode_nograd_avg5`. Source: `results/nodropout/*_summary.json`.
- Deterministic regeneration is recorded in `results/phase3_metrics.json`; 2 separate logged processes have identical stdout. Source: `results/spec_faithful/det_run*.stdout.txt`.
- Artifact note: Deterministic regen: seeds set before each model construction; dedicated torch.Generator for DataLoader shuffle and quantum initial weights. Supersedes previous phase3_metrics.json. Source: `results/phase3_metrics.json`.

### Test-set evaluation scope

- Final no-dropout checkpoints: the test set was evaluated once in `results/final_test.json`.
- The same test set was also evaluated during development for spec-faithful/dropout variants; those artifacts are retained but are not the clean final result and are not used for selection: `results/phase2_metrics.json`, `results/phase3_metrics.json`, `results/phase3_metrics_superseded.json`, `results/partial/phase4_eval_from_saved_weights.json`, `results/spec_faithful/phase4_eval_from_saved_weights.json`, `results/partial/`, `results/partial/binary_twin_weight_save_check.json`, `results/spec_faithful/binary_twin_weight_save_check.json`.
- The no-dropout decision was validation-only (`results/phase4_diag_val_modes.json`). Earlier test numbers existed when that decision was made; no causal claim is made from them.

## Results (generated from JSON)

See [`results/summary_tables.md`](results/summary_tables.md) for full generated tables. Values below are mean +/- sample std (ddof=1, n=3). Source: `results/final_test.json`.

| Task | Hybrid acc | Twin acc | Paired acc diff | Hybrid loss | Twin loss | Paired loss diff |
|---|---:|---:|---:|---:|---:|---:|
| binary (n_test=200) | 1.0000 +/- 0.0000 | 0.9983 +/- 0.0029 | 0.0017 +/- 0.0029 (no measurable difference) | 0.089237 +/- 0.030974 | 0.099241 +/- 0.013612 | -0.010004 +/- 0.041723 (no measurable difference) |
| fourclass (n_test=400) | 0.9658 +/- 0.0293 | 0.9750 +/- 0.0090 | -0.0092 +/- 0.0204 (no measurable difference) | 0.279225 +/- 0.087820 | 0.154463 +/- 0.040796 | 0.124762 +/- 0.078490 (absolute mean difference >= seed std (diff=+0.1248, std=0.0785)) |

Four-class loss detail: seed 0: hybrid 0.370078, twin 0.154707, seed 1: hybrid 0.194790, twin 0.113546, seed 2: hybrid 0.272808, twin 0.195138; hybrid mean 0.279225 +/- 0.087820, twin mean 0.154463 +/- 0.040796. Hybrid test loss is higher on every listed seed: yes. With n=3 this is not conclusive and is not reported as `no measurable difference`. Source: `results/final_test.json`.

Four-class seed 0 confusion detail (single seed): hybrid total errors 27, true-3-as-2 15; twin total errors 14, true-3-as-2 5. Source: `results/final_test.json` `runs[].confusion_matrix`.

Paired-diff judgment uses the seed-to-seed sample std of the paired differences stored in `results/final_test.json`: if the absolute mean difference is smaller than that std, the label is `no measurable difference`. No speed or quantum advantage is claimed.

Wall time (mean +/- sample std over training seeds, from `results/nodropout/*_nodropout_summary.json`):

| Task | Model | Seconds | n |
|---|---:|---:|---:|
| binary | hybrid | 162.892 +/- 2.347 | 3 |
| binary | twin | 0.859 +/- 0.011 | 3 |
| fourclass | hybrid | 2393.675 +/- 32.869 | 3 |
| fourclass | twin | 2.002 +/- 0.631 | 3 |

- binary: observed hybrid/twin wall-time ratio 189.6 (hybrid mean 162.892 s, twin mean 0.859 s). Descriptive only; not a speed claim.
- fourclass: observed hybrid/twin wall-time ratio 1195.6 (hybrid mean 2393.675 s, twin mean 2.002 s). Descriptive only; not a speed claim.

Figures generated by `make_report.py`: `results/figures/test_accuracy_per_seed.png`, `results/figures/phase5_loss_by_condition.png`, and `results/figures/grad_norms_mean_std.png`.

## Noisy inference

Source: `results/phase5_noisy.json`. Phase 5 noisy inference on frozen epoch-12 no-dropout hybrid weights. Same test set as final_test.json. This file must never be used to choose or change anything.

Pipeline: split: PyTorch backbone (eval,no_grad) -> pi*tanh angles -> direct qiskit estimator on explicit-bound transpiled circuit -> PyTorch readout linear -> logits. EstimatorQNN NOT used for transpiled inference.

Settings: shots=1024, shot seeds [0, 1, 2, 3, 4], transpile basis=['rz', 'sx', 'x', 'cx'] optimization level=1 seed_transpiler=0, depolarizing+readout with depolarizing p=0.015 on cx plus readout p=0.03.

Across training seeds, the number of test images whose prediction differs from the exact prediction was (mean +/- sample std, n=3): binary: noisy 0.000 +/- 0.000 and shot-only 0.000 +/- 0.000; 4-class: noisy 1.467 +/- 1.206 and shot-only 0.533 +/- 0.611. Because flips go both ways (right-to-wrong and wrong-to-right), the net accuracy change is smaller than the number of differing predictions. Source: `results/phase5_noisy.json`.

| Task | Exact acc | Shot-only acc | Noisy acc | Change (noisy minus exact), accuracy | Change (shot-only minus exact), accuracy | Change (noisy minus exact), loss | Change (shot-only minus exact), loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| binary | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 1.0000 +/- 0.0000 | 0.000000 +/- 0.000000 | 0.000000 +/- 0.000000 | 0.025751 +/- 0.004583 | -0.000122 +/- 0.000102 |
| fourclass | 0.9658 +/- 0.0293 | 0.9660 +/- 0.0290 | 0.9667 +/- 0.0291 | 0.000833 +/- 0.000289 | 0.000167 +/- 0.000289 | 0.116984 +/- 0.002209 | -0.000058 +/- 0.000119 |

- binary: noisy-minus-exact loss change 0.025751 +/- 0.004583; shot-only-minus-exact loss change -0.000122 +/- 0.000102.
- fourclass: noisy-minus-exact loss change 0.116984 +/- 0.002209; shot-only-minus-exact loss change -0.000058 +/- 0.000119.

- binary: noisy-minus-exact accuracy change is 0.000 test images out of 200 (0.50% per image); under one image.
- fourclass: noisy-minus-exact accuracy change is 0.333 test images out of 400 (0.25% per image); under one image.

Shot-only loss changes are near zero relative to noisy loss changes; this is a measurement under the recorded noise model, not a noise-tolerance claim.

## Circuit regime (descriptive only; no causal claims)

Source: `results/circuit_regime.json`. Descriptive check only (no training, no decision). Validation data, final hybrid epoch-12 checkpoints, exact StatevectorEstimator on transpiled circuit. Angles are bottleneck features after pi*tanh. Descriptive only; no causal claims.

| Task | Seed | Validation n | Qubits | Std pooled across features | Std by feature (std across validation images) | Mean abs Z overall |
|---|---:|---:|---:|---:|---:|---:|
| binary | 0 | 100 | 2 | 0.118936 | 0:0.111923, 1:0.126099 | 0.777970 |
| binary | 1 | 100 | 2 | 0.995358 | 0:0.049940, 1:0.228716 | 0.590274 |
| binary | 2 | 100 | 2 | 0.122936 | 0:0.125472, 1:0.120977 | 0.904880 |
| fourclass | 0 | 200 | 4 | 0.830825 | 0:0.190841, 1:0.063864, 2:0.167164, 3:0.269796 | 0.410761 |
| fourclass | 1 | 200 | 4 | 0.293194 | 0:0.115079, 1:0.127356, 2:0.036679, 3:0.151340 | 0.425921 |
| fourclass | 2 | 200 | 4 | 0.297140 | 0:0.101836, 1:0.101812, 2:0.191823, 3:0.093068 | 0.444582 |

See the gradient tables in `results/summary_tables.md`: gradient norms are a sanity check that qnn.weight gradients are non-vanishing; they are not a finding about optimization quality.

## Circuit figures

Generated from `quantum_layer.build_estimator_qnn` by `make_circuit_figures.py` (same circuit construction as the models). Transpiled with basis `[rz, sx, x, cx]`, `optimization_level=1`, `seed_transpiler=0`.

![2-qubit circuit](results/figures/circuits/circuit_2qubit.png)

Caption: 2-qubit ZZFeatureMap (reps=1) + RealAmplitudes (reps=2) circuit used by the models; input/weight parameters shown.

![2-qubit transpiled circuit](results/figures/circuits/circuit_2qubit_transpiled.png)

Caption: 2-qubit transpiled circuit (basis rz,sx,x,cx; optimization_level=1; seed_transpiler=0); cx count 4 (asserted by `make_circuit_figures.py` to match recorded value).

![4-qubit circuit](results/figures/circuits/circuit_4qubit.png)

Caption: 4-qubit ZZFeatureMap (reps=1) + RealAmplitudes (reps=2) circuit used by the models; input/weight parameters shown.

![4-qubit transpiled circuit](results/figures/circuits/circuit_4qubit_transpiled.png)

Caption: 4-qubit transpiled circuit (basis rz,sx,x,cx; optimization_level=1; seed_transpiler=0); cx count 18 (asserted by `make_circuit_figures.py` to match recorded value).

![Illustrative probe counts](results/figures/circuits/probe_counts_illustrative.png)

Caption: Illustrative, single probe circuit, not a reported result. Fixed-angle 2-qubit measurement counts: ideal statevector probability x 1024, noiseless shots (1024), and noisy shots (1.5% two-qubit depolarizing on cx, 3% readout).

## Known issues / honest notes

- EstimatorQNN + transpiled-circuit mismatch (development-time diagnosis): outputs differed up to about 0.074 and predictions changed; the cause was not isolated. Phase 5 avoids that path with the split pipeline. Gate A: all 6 split-pipeline rows PASS with max loss absolute difference 2.27365e-08; Gate B: all 6 rows PASS with max logit absolute difference 8.43769e-15 and max prediction difference count 0; Gate C reported `diagnosis_error: too many values to unpack (expected 2)`. Source: `results/logs/phase5_gate.log` and `results/phase5_noisy.json`.
- Dropout-dependent evaluation (measured, no causal claim): fourclass hybrid seed 0 validation accuracy 0.185 in eval mode vs 0.750 in train-mode no-grad averaged over five passes; fourclass twin 0.940 vs 0.928. Binary hybrid seed 2 rerun scored 0.0 test accuracy in eval mode in the saved-weight rerun. Sources: `results/phase4_diag_val_modes.json` and `results/partial/phase4_metrics_full_partial.json`.
- Interrupted four-class spec-faithful run: status `interrupted_by_tool_timeout_3600000ms_during_full_run`. The partial README files state that no complete log or per-epoch history was saved. Sources: `results/partial/phase4_metrics_full_partial.json`, `results/partial/README.md`, and `results/spec_faithful/README.md`.
- Superseded Phase 3 artifacts are retained; deterministic regeneration is recorded in `results/phase3_metrics.json`. Source: `results/phase3_metrics.json`.

## Limitations

- Simulator-only evaluation; no hardware results.
- binary (digits 0-1) uses a small MNIST subset: pool/train/val/test 500/400/100/200.
- fourclass (digits 0-3) uses a small MNIST subset: pool/train/val/test 1000/800/200/400.
- Only 3 training seeds are reported.
- Simplified noise model: depolarizing+readout with depolarizing p=0.015 on cx and readout p=0.03; no other noise channels are modelled in the recorded run.
- Fixed 12-epoch budget; no hyperparameter search is recorded.
- Four-class hybrid seed 0 epoch 12 train accuracy was 0.96875, above epoch 11 (0.96375); it was still rising at the budget cutoff. Source: `results/nodropout/fourclass_hybrid_seed0_nodropout.jsonl`.
- Four-class twin had 8 more parameters (17616 vs 17608). Source: `results/final_test.json`.
- One test image in binary is 0.50% of the test set (n_test=200).
- One test image in fourclass is 0.25% of the test set (n_test=400).

## What this project does NOT claim

- No quantum advantage.
- No speed advantage.
- No hardware results.
- No noise-tolerance claim relative to a classical model.
- No claim that the handbook reference numbers were reproduced or contradicted.
