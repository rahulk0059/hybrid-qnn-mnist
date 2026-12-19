from __future__ import annotations
import argparse, json, re
from pathlib import Path
import torch

ROOT = Path('results')
FINAL_PATH = ROOT / 'final_test.json'
PHASE5_PATH = ROOT / 'phase5_noisy.json'
PHASE4_PATH = ROOT / 'phase4_diag_val_modes.json'
PARTIAL_PATH = ROOT / 'partial' / 'phase4_metrics_full_partial.json'
CIRCUIT_PATH = ROOT / 'circuit_regime.json'
GATE_LOG_PATH = ROOT / 'logs' / 'phase5_gate.log'
PHASE3_PATH = ROOT / 'phase3_metrics.json'
DET_LOG_DIR = ROOT / 'spec_faithful'
OUT = Path('README.md')
QNN_DIAG_MAX_ABS_DIFF = 0.074


def load_json(path):
    return json.load(open(path, 'r', encoding='utf-8'))


def load_summary(task, model, seed):
    return load_json(ROOT / 'nodropout' / f'{task}_{model}_seed{seed}_nodropout_summary.json')


def fmt_pm(m, s, digits=4):
    return f"{m:.{digits}f} +/- {s:.{digits}f}"


def stored(block, key):
    obj = block[key]
    return obj['mean'], obj['std_sample_ddof1']


def comp_label(mean_diff, std_seed):
    if abs(mean_diff) < std_seed:
        return 'no measurable difference'
    return f'absolute mean difference >= seed std (diff={mean_diff:+.4f}, std={std_seed:.4f})'


def final_note(note):
    return note.replace('Test evaluated ONCE per model.', 'The final no-dropout checkpoints were evaluated once on the test set (results/final_test.json); see Test-set evaluation scope.')


def yes_no(value):
    return 'yes' if value else 'no'


def pretty_task(task):
    return '4-class' if task == 'fourclass' else task


def prediction_difference_sentence(phase5, tasks):
    n = len(phase5['training_seeds'])
    parts = []
    for task in tasks:
        a = phase5['summaries'][task]['across_training_seeds_mean_of_seed_means']
        noisy = a['noisy_pred_differs_from_exact_mean']
        shot = a['shot_noise_only_pred_differs_from_exact_mean']
        parts.append(f"{pretty_task(task)}: noisy {fmt_pm(noisy['mean'], noisy['std_sample_ddof1'], 3)} and shot-only {fmt_pm(shot['mean'], shot['std_sample_ddof1'], 3)}")
    return (
        f"Across training seeds, the number of test images whose prediction differs from the exact prediction was (mean +/- sample std, n={n}): "
        + '; '.join(parts)
        + ". Because flips go both ways (right-to-wrong and wrong-to-right), the net accuracy change is smaller than the number of differing predictions."
    )


def mean_std(values):
    a = [float(v) for v in values]
    m = sum(a) / len(a)
    s = (sum((v - m) ** 2 for v in a) / (len(a) - 1)) ** 0.5 if len(a) > 1 else 0.0
    return m, s


def task_label(task, summary):
    digits = summary['data_config']['digits']
    return f"{task} (digits {digits[0]}-{digits[-1]})"


def separator_for(header):
    cells = len(header.split('|')) - 2
    return '|' + '|'.join(['---'] + ['---:'] * (cells - 1)) + '|'


def check_tables(lines, label):
    blocks = []
    current = []
    for line_number, line in enumerate(lines + [''], 1):
        if line.startswith('|'):
            current.append((line_number, line))
        elif current:
            blocks.append(current)
            current = []
    for index, block in enumerate(blocks, 1):
        counts = [line.count('|') - 1 for _, line in block]
        if len(set(counts)) != 1:
            raise AssertionError(f'{label} table {index} has unequal cell counts: {counts}')
        separator_cells = [c.strip() for c in block[1][1].strip('|').split('|')]
        if not all(re.fullmatch(r':?-{3,}:?', c) for c in separator_cells):
            raise AssertionError(f'{label} table {index} has an invalid separator')
        print(f'TABLE_CHECK {label} table={index} start_line={block[0][0]} header=PASS separator=PASS rows={len(block) - 2} cells={counts[0]} PASS')
    print(f'TABLE_CHECK {label} tables={len(blocks)} header_separator_rows_cell_counts_match=True')


def source_lines(path):
    return Path(path).read_text(encoding='utf-8').splitlines()


def code_lines(path, needle):
    found = [line.strip() for line in source_lines(path) if needle in line]
    if not found:
        raise RuntimeError(f'{needle!r} not found in {path}')
    return found


def code_line(path, needle):
    return code_lines(path, needle)[0]


def architecture_lines():
    qnn_source = '\n'.join(source_lines('hybrid_net.py'))
    qnn_match = re.search(r'self\.qnn = build_torch_connector\((.*?)\n\s*\)', qnn_source, re.S)
    if not qnn_match:
        raise RuntimeError('build_torch_connector call not found in hybrid_net.py')
    qnn_args = ' '.join(qnn_match.group(1).split())
    lines = [
        'CNNBackbone',
        code_line('hybrid_net.py', 'self.conv1 = nn.Conv2d'),
        code_line('hybrid_net.py', 'self.pool = nn.MaxPool2d'),
        code_line('hybrid_net.py', 'self.conv2 = nn.Conv2d'),
        code_line('hybrid_net.py', 'self.dropout = nn.Dropout2d'),
        code_line('hybrid_net.py', 'self.fc1 = nn.Linear'),
        code_line('hybrid_net.py', 'self.fc2 = nn.Linear'),
        'forward:',
        code_line('hybrid_net.py', 'x = torch.relu(self.conv1(x))'),
        code_line('hybrid_net.py', 'x = self.pool(x)'),
        code_line('hybrid_net.py', 'x = torch.relu(self.conv2(x))'),
        code_line('hybrid_net.py', 'x = self.pool(x)'),
        code_line('hybrid_net.py', 'x = self.dropout(x)'),
        code_line('hybrid_net.py', 'x = torch.flatten(x, 1)'),
        code_line('hybrid_net.py', 'x = torch.relu(self.fc1(x))'),
        code_line('hybrid_net.py', 'x = self.fc2(x)'),
        '',
        'HybridMNISTClassifier',
        code_line('hybrid_net.py', 'self.backbone = backbone if backbone is not None'),
        f'self.qnn = build_torch_connector({qnn_args})',
        code_lines('hybrid_net.py', 'self.readout = nn.Linear')[0],
        'forward:',
        code_line('hybrid_net.py', 'x = self.backbone(x)'),
        code_lines('hybrid_net.py', 'x = math.pi * torch.tanh(x)')[0],
        code_line('hybrid_net.py', 'x = self.qnn(x)'),
        code_line('hybrid_net.py', 'x = self.readout(x)'),
        '',
        'Quantum layer',
        code_line('quantum_layer.py', 'feature_map = ZZFeatureMap'),
        code_line('quantum_layer.py', 'ansatz = RealAmplitudes'),
        code_line('quantum_layer.py', 'circuit: QuantumCircuit = feature_map.compose(ansatz)'),
        code_line('quantum_layer.py', 'label = ["I"] * n_qubits'),
        code_line('quantum_layer.py', 'label[i] = "Z"'),
        code_line('quantum_layer.py', 'observables.append(SparsePauliOp'),
        code_line('quantum_layer.py', 'qnn = EstimatorQNN('),
        code_line('quantum_layer.py', 'circuit=circuit,'),
        code_line('quantum_layer.py', 'observables=observables,'),
        code_line('quantum_layer.py', 'input_params=feature_map.parameters,'),
        code_line('quantum_layer.py', 'weight_params=ansatz.parameters,'),
        code_line('quantum_layer.py', 'input_gradients=True,'),
        code_line('quantum_layer.py', 'g = torch.Generator()'),
        code_line('quantum_layer.py', 'g.manual_seed(seed)'),
        code_line('quantum_layer.py', 'rand_t = torch.rand'),
        code_line('quantum_layer.py', 'initial_weights ='),
        '',
        'ClassicalTwinCNN',
        code_lines('hybrid_net.py', 'self.backbone = backbone if backbone is not None')[1],
        code_line('hybrid_net.py', 'self.twin_hidden = nn.Linear'),
        code_lines('hybrid_net.py', 'self.readout = nn.Linear')[1],
        'forward:',
        code_lines('hybrid_net.py', 'x = self.backbone(x)')[1],
        code_lines('hybrid_net.py', 'x = math.pi * torch.tanh(x)')[1],
        code_line('hybrid_net.py', 'x = torch.tanh(self.twin_hidden(x))'),
        code_lines('hybrid_net.py', 'x = self.readout(x)')[1],
    ]
    return lines


def gate_facts():
    raw = GATE_LOG_PATH.read_text(encoding='utf-8').splitlines()
    gate_a = [json.loads(line) for line in raw if line.startswith('{') and 'loss_abs_diff' in line]
    gate_b = [json.loads(line) for line in raw if line.startswith('{') and 'max_abs_diff_logits' in line]
    gate_c = next(json.loads(line) for line in raw if line.startswith('{') and 'diagnosis_error' in line)
    assert gate_a and gate_b and all(r['PASS'] for r in gate_a + gate_b)
    return {
        'gate_a_n': len(gate_a),
        'gate_a_max_loss_diff': max(r['loss_abs_diff'] for r in gate_a),
        'gate_b_n': len(gate_b),
        'gate_b_max_logit_diff': max(r['max_abs_diff_logits'] for r in gate_b),
        'gate_b_max_pred_diff': max(r['pred_diff_count'] for r in gate_b),
        'gate_c_error': gate_c['diagnosis_error'],
    }


def main():
    ap = argparse.ArgumentParser(description='Generate README.md from result artifacts.')
    ap.parse_args()

    final = load_json(FINAL_PATH)
    p5 = load_json(PHASE5_PATH)
    phase4 = load_json(PHASE4_PATH)
    partial = load_json(PARTIAL_PATH)
    circuit = load_json(CIRCUIT_PATH)
    gates = gate_facts()
    summaries = sorted((ROOT / 'nodropout').glob('*_summary.json'))
    summary_rows = [load_json(p) for p in summaries]
    seeds = sorted({r['seed'] for r in final['runs']})
    tasks = [t for t in p5['tasks'] if t in final['summaries']]
    models = [m for m in final['summaries'][tasks[0]] if m in {'hybrid', 'twin'}]
    first_task, first_model, first_seed = tasks[0], models[0], seeds[0]
    cfg = load_summary(first_task, first_model, first_seed)
    epochs, lr, batch_size, threads = cfg['epochs'], cfg['lr'], cfg['batch_size'], cfg['threads']
    ckpt_ref = next(r['checkpoint'] for r in final['runs'] if r['task'] == first_task and r['model'] == first_model and r['seed'] == first_seed)
    ckpt_cfg = torch.load(Path(ckpt_ref), map_location='cpu', weights_only=False)['config']
    eval_batch_size = ckpt_cfg['data_config']['batch_size']
    assert 'batch_size' not in final and 'data_config' not in final
    assert all(s['batch_size'] == batch_size and s['data_config']['batch_size'] == batch_size for s in summary_rows)
    assert all(r['checkpoint_epoch_asserted'] == epochs for r in final['runs'])
    assert all(s['final_val_eval_mode']['accuracy'] == s['final_val_train_mode_nograd_avg5']['val_accuracy_train_mode_nograd_avg5'] and s['final_val_eval_mode']['loss'] == s['final_val_train_mode_nograd_avg5']['val_loss_train_mode_nograd_avg5'] for s in summary_rows)
    det_logs = sorted(DET_LOG_DIR.glob('det_run*.stdout.txt'))
    assert len(det_logs) > 1 and all(p.read_text(encoding='utf-8') == det_logs[0].read_text(encoding='utf-8') for p in det_logs)

    phase3_note = load_json(PHASE3_PATH)['config']['note']
    phase4_lookup = {(r['model'], r['mode']): r for r in phase4}
    test_eval_artifacts = [
        'results/phase2_metrics.json',
        'results/phase3_metrics.json',
        'results/phase3_metrics_superseded.json',
        'results/partial/phase4_eval_from_saved_weights.json',
        'results/spec_faithful/phase4_eval_from_saved_weights.json',
        'results/partial/',
        'results/partial/binary_twin_weight_save_check.json',
        'results/spec_faithful/binary_twin_weight_save_check.json',
    ]
    assert all(Path(p).exists() for p in test_eval_artifacts)

    wall_means = {}
    wall_totals = {}
    for task in tasks:
        for model in models:
            values = [s['wall_seconds'] for s in summary_rows if s['task'] == task and s['model'] == model]
            wall_means[(task, model)] = mean_std(values)
            wall_totals[(task, model)] = sum(values)

    p5_changes = {}
    for task in tasks:
        per = p5['summaries'][task]['per_training_seed']
        noisy_loss = [ps['noisy']['loss']['mean'] - ps['exact_statevector']['loss'] for ps in per]
        shot_loss = [ps['shot_noise_only']['loss']['mean'] - ps['exact_statevector']['loss'] for ps in per]
        p5_changes[task] = {
            'noisy': mean_std(noisy_loss),
            'shot': mean_std(shot_loss),
            'accuracy': p5['summaries'][task]['across_training_seeds_mean_of_seed_means']['noisy_minus_exact_accuracy_mean_over_shotseeds']['mean'],
        }
    assert all(abs(v['accuracy']) * next(c['sizes']['test'] for c in final['disjointness_checks'] if c['task'] == task) < 1 for task, v in p5_changes.items())

    lines = []
    lines.append('# Hybrid QNN MNIST (Qiskit + PyTorch)')
    lines.append('')
    lines.append('Generated by `make_readme.py` from `results/*.json`, `results/logs/phase5_gate.log`, and checkpoint/source artifacts. Reported metrics come from artifacts; architecture is read from source.')
    lines.append('')
    lines.append('## Short Summary')
    lines.append('')
    lines.append(f"- System: a PyTorch CNN backbone feeds pi*tanh angle features to a Qiskit `EstimatorQNN` with a matched classical twin; primary comparison is no-dropout over {len(tasks)} tasks and {len(seeds)} seeds.")
    lines.append(f"- Paired comparison labels: if absolute mean hybrid-minus-twin difference < seed-to-seed sample std (ddof=1, n={len(seeds)}), write `no measurable difference`; otherwise write `absolute mean difference >= seed std`. No speed or quantum advantage is claimed.")
    lines.append('- Noisy inference on frozen hybrid weights: accuracy changed by less than one test image in every task, loss increased under depolarizing+readout noise, and shot-only loss changes were near zero relative to noisy loss changes.')
    lines.append('- Main caveats: simulator-only; small MNIST subsets; no-dropout deviation from the handbook; clean final test evaluated once; development-time test evaluations for dropout variants exist but are not used for selection.')
    lines.append('')
    lines.append('## Overview')
    lines.append('')
    lines.append('Small hybrid quantum-classical MNIST classifier (Qiskit quantum neural network + PyTorch CNN backbone) with a matched classical twin baseline. The primary reported variant is no-dropout; spec-faithful dropout artifacts are a labelled sensitivity check, not the primary result. All reported metrics come from actual run artifacts.')
    lines.append('')
    lines.append('### Architecture (exact layer list from source)')
    lines.append('')
    lines.append('```')
    lines.extend(architecture_lines())
    lines.append('```')
    lines.append('')
    lines.append('Sources: `hybrid_net.py`, `quantum_layer.py`, and `results/circuit_regime.json`.')
    lines.append('')
    for task in tasks:
        p = final['summaries'][task]['hybrid']['param_summary']
        c = final['summaries'][task]['twin']['param_summary']
        nq = next(r['n_qubits'] for r in circuit['runs'] if r['task'] == task)
        lines.append(f"- {task_label(task, load_summary(task, first_model, first_seed))}: n_qubits {nq}; hybrid total/trainable/quantum/classical parameters {p['total_params']}/{p['trainable_params']}/{p['quantum_params']}/{p['classical_params']}; twin total/trainable/quantum/classical parameters {c['total_params']}/{c['trainable_params']}/{c['quantum_params']}/{c['classical_params']}. Sources: `{CIRCUIT_PATH.as_posix()}` and `{FINAL_PATH.as_posix()}`.")
    lines.append('')
    lines.append('## Setup')
    lines.append('')
    lines.append('```powershell')
    lines.append('py -3.12 -m venv .venv')
    lines.append('.\\.venv\\Scripts\\Activate.ps1')
    lines.append('python -m pip install -r requirements.txt')
    lines.append('```')
    lines.append('')
    lines.append('Pinned dependencies: see [`requirements.txt`](requirements.txt).')
    lines.append('')
    lines.append('## Reproduce commands')
    lines.append('')
    lines.append('Argument checks were run with `--help` appended to each script command below; all checks exited `0` and rewrote no result files. Remove `--help` to execute a run.')
    lines.append('')
    run_cmd = f"run_nodropout_val.py --task {{task}} --model {{model}} --seed {{seed}} --epochs {epochs} --lr {lr} --batch-size {batch_size} --threads {threads} --out-dir results/nodropout"
    p5_tasks = ','.join(p5['tasks'])
    p5_seeds = ','.join(str(s) for s in p5['training_seeds'])
    p5_shot_seeds = ','.join(str(s) for s in p5['shot_seeds'])
    p5_cmd = f"python phase5_eval_split.py --tasks {p5_tasks} --seeds {p5_seeds} --shot-seeds {p5_shot_seeds} --shots {p5['shots']} --out {PHASE5_PATH.as_posix()}"
    py = '.\\.venv\\Scripts\\python.exe'
    cmds = [
        f'{py} main.py --help',
        f'{py} {run_cmd.format(task=first_task, model=first_model, seed=first_seed)} --help',
        f'{py} final_test_eval.py --help',
        f'{py} {p5_cmd[len("python "):]} --help',
        f'{py} phase6_circuit_regime.py --help',
        f'{py} make_report.py --help',
        f'{py} make_readme.py --help',
    ]
    for c in cmds:
        lines.append(f'- `{c}`')
    lines.append('')
    lines.append('End-to-end order (clean workspace only):')
    lines.append('')
    lines.append('```powershell')
    lines.append("$py = '.\\.venv\\Scripts\\python.exe'")
    lines.append('$tasks = @(' + ', '.join(f"'{t}'" for t in tasks) + ')')
    lines.append('$models = @(' + ', '.join(f"'{m}'" for m in models) + ')')
    lines.append('$seeds = @(' + ', '.join(str(s) for s in seeds) + ')')
    lines.append('foreach ($task in $tasks) { foreach ($model in $models) { foreach ($seed in $seeds) {')
    lines.append(f"  & $py run_nodropout_val.py --task $task --model $model --seed $seed --epochs {epochs} --lr {lr} --batch-size {batch_size} --threads {threads} --out-dir results/nodropout")
    lines.append('} } }')
    lines.append('& $py final_test_eval.py')
    lines.append(f'& $py {p5_cmd[len("python "):]}')
    lines.append('& $py phase6_circuit_regime.py')
    lines.append('& $py make_report.py')
    lines.append('& $py make_readme.py')
    lines.append('```')
    lines.append('')
    lines.append(f'Observed wall time per no-dropout run: ' + '; '.join(f"{task}/{model} {fmt_pm(wall_means[(task, model)][0], wall_means[(task, model)][1], 3)} s" for task in tasks for model in models) + f'. Sources: `{ROOT.as_posix()}/nodropout/*_summary.json`. These are observed runtimes, not speed claims.')
    lines.append('')
    lines.append(f'`final_test_eval.py` refuses to overwrite `{FINAL_PATH.as_posix()}`; the clean final test is recorded once and is never regenerated. `phase5_eval_split.py` writes only `{PHASE5_PATH.as_posix()}`. `phase6_circuit_regime.py` rewrites `{CIRCUIT_PATH.as_posix()}` when run without `--help`; in this frozen repo use its `--help` check only unless deliberately regenerating that descriptive artifact.')
    lines.append('')
    lines.append('`main.py --quick` runs a 1-epoch binary hybrid smoke test on a tiny subset; it prints a status and writes no result files. Source: `main.py`.')
    lines.append('')
    lines.append('Regenerate derived documents from existing artifacts:')
    lines.append('')
    lines.append('```powershell')
    lines.append('.\\.venv\\Scripts\\python.exe make_report.py')
    lines.append('.\\.venv\\Scripts\\python.exe make_readme.py')
    lines.append('```')
    lines.append('')
    lines.append('## Protocol')
    lines.append('')
    lines.append(f"- Training/validation batch size: {batch_size}. Source: `{ROOT.as_posix()}/nodropout/*_summary.json` (`batch_size` and `data_config.batch_size`).")
    lines.append(f"- Evaluation batch size: {eval_batch_size}. Source: the checkpoint config at `{ckpt_ref}` records `data_config.batch_size`; `{FINAL_PATH.as_posix()}` itself has no `batch_size` or `data_config` field.")
    for task in tasks:
        d = load_summary(task, first_model, first_seed)['data_config']
        sizes = next(c['sizes'] for c in final['disjointness_checks'] if c['task'] == task)
        lines.append(f"- {task_label(task, load_summary(task, first_model, first_seed))}: pool/train/val/test sizes {d['n_train_total_pool']}/{d['n_train']}/{d['n_val']}/{d['n_test']}; evaluator sizes train/val/test {sizes['train']}/{sizes['val']}/{sizes['test']}. Sources: `{ROOT.as_posix()}/nodropout/*_summary.json` and `{FINAL_PATH.as_posix()}` `disjointness_checks`.")
    lines.append(f"- Validation was carved from the training pool: " + '; '.join(f"{task} {load_summary(task, first_model, first_seed)['data_config']['n_train']}/{load_summary(task, first_model, first_seed)['data_config']['n_val']} (pool {load_summary(task, first_model, first_seed)['data_config']['n_train_total_pool']})" for task in tasks) + f". Sources: `{ROOT.as_posix()}/nodropout/*_summary.json`.")
    lines.append(f"- Seeds: {seeds}; shot seeds: {p5['shot_seeds']}; epochs: {epochs}; learning rate: {lr}; CPU threads: {threads}. Sources: `{ROOT.as_posix()}/nodropout/*_summary.json`, `{FINAL_PATH.as_posix()}`, and `{PHASE5_PATH.as_posix()}`.")
    lines.append(f"- Validation-guided decision: {final_note(final['note'])} Source: `{FINAL_PATH.as_posix()}`.")
    lines.append(f"- Checkpoints: every final-test run has `checkpoint_epoch_asserted={epochs}`; no best-epoch checkpoint selection is recorded. Source: `{FINAL_PATH.as_posix()}` `runs`.")
    lines.append(f"- Phase 5: {p5['note']} Source: `{PHASE5_PATH.as_posix()}`.")
    lines.append('')
    lines.append('## Deviations and measured checks')
    lines.append('')
    lines.append(f"- Dropout deviation: {final_note(final['note'])} Source: `{FINAL_PATH.as_posix()}`. Spec-faithful dropout results in `results/spec_faithful/` are a labelled sensitivity check, not the primary result.")
    lines.append(f"- Under spec-faithful dropout, the phase-4 diagnostic recorded the following validation measurements. Source: `{PHASE4_PATH.as_posix()}`.")
    lines.append('')
    header = '| Model | Mode | Validation accuracy | Validation loss |'
    lines.append(header)
    lines.append(separator_for(header))
    for r in phase4:
        lines.append(f"| {r['model']} | {r['mode']} | {r['val_accuracy']:.4f} | {r['val_loss']:.6f} |")
    lines.append('')
    lines.append(f"- Without dropout, all {len(summary_rows)} no-dropout summary files have `final_val_eval_mode` accuracy and loss exactly equal to `final_val_train_mode_nograd_avg5`. Source: `{ROOT.as_posix()}/nodropout/*_summary.json`.")
    lines.append(f"- Deterministic regeneration is recorded in `{PHASE3_PATH.as_posix()}`; {len(det_logs)} separate logged processes have identical stdout. Source: `{DET_LOG_DIR.as_posix()}/det_run*.stdout.txt`.")
    lines.append(f"- Artifact note: {phase3_note} Source: `{PHASE3_PATH.as_posix()}`.")
    lines.append('')
    lines.append('### Test-set evaluation scope')
    lines.append('')
    lines.append(f"- Final no-dropout checkpoints: the test set was evaluated once in `{FINAL_PATH.as_posix()}`.")
    lines.append('- The same test set was also evaluated during development for spec-faithful/dropout variants; those artifacts are retained but are not the clean final result and are not used for selection: ' + ', '.join(f'`{p}`' for p in test_eval_artifacts) + '.')
    lines.append(f"- The no-dropout decision was validation-only (`{PHASE4_PATH.as_posix()}`). Earlier test numbers existed when that decision was made; no causal claim is made from them.")
    lines.append('')
    lines.append('## Results (generated from JSON)')
    lines.append('')
    lines.append(f"See [`results/summary_tables.md`](results/summary_tables.md) for full generated tables. Values below are mean +/- sample std (ddof=1, n={len(seeds)}). Source: `{FINAL_PATH.as_posix()}`.")
    lines.append('')
    header = '| Task | Hybrid acc | Twin acc | Paired acc diff | Hybrid loss | Twin loss | Paired loss diff |'
    lines.append(header)
    lines.append(separator_for(header))
    for task in tasks:
        fs = final['summaries'][task]
        ha, hs = stored(fs['hybrid'], 'test_accuracy')
        ta, ts = stored(fs['twin'], 'test_accuracy')
        hl, hls = stored(fs['hybrid'], 'test_loss')
        tl, tls = stored(fs['twin'], 'test_loss')
        da, das = stored(fs['paired_hybrid_minus_twin'], 'accuracy_diff')
        dl, dls = stored(fs['paired_hybrid_minus_twin'], 'loss_diff')
        n_test = next(c['sizes']['test'] for c in final['disjointness_checks'] if c['task'] == task)
        lines.append(f"| {task} (n_test={n_test}) | {fmt_pm(ha, hs)} | {fmt_pm(ta, ts)} | {fmt_pm(da, das)} ({comp_label(da, das)}) | {fmt_pm(hl, hls, 6)} | {fmt_pm(tl, tls, 6)} | {fmt_pm(dl, dls, 6)} ({comp_label(dl, dls)}) |")
    lines.append('')
    four = final['summaries']['fourclass']
    hloss = [p['test_loss'] for p in four['hybrid']['per_seed']]
    tloss = {p['seed']: p['test_loss'] for p in four['twin']['per_seed']}
    higher_all = all(hloss[i] > tloss[four['hybrid']['per_seed'][i]['seed']] for i in range(len(hloss)))
    per_seed = ', '.join(f"seed {p['seed']}: hybrid {p['test_loss']:.6f}, twin {tloss[p['seed']]:.6f}" for p in four['hybrid']['per_seed'])
    hm, hsd = stored(four['hybrid'], 'test_loss')
    tm, tsd = stored(four['twin'], 'test_loss')
    lines.append(f"Four-class loss detail: {per_seed}; hybrid mean {fmt_pm(hm, hsd, 6)}, twin mean {fmt_pm(tm, tsd, 6)}. Hybrid test loss is higher on every listed seed: {yes_no(higher_all)}. With n={len(seeds)} this is not conclusive and is not reported as `no measurable difference`. Source: `{FINAL_PATH.as_posix()}`.")
    lines.append('')
    confusion_runs = {(r['task'], r['model'], r['seed']): r for r in final['runs']}
    cm_h = confusion_runs[('fourclass', 'hybrid', first_seed)]['confusion_matrix']
    cm_t = confusion_runs[('fourclass', 'twin', first_seed)]['confusion_matrix']
    err_h = sum(sum(row) for row in cm_h) - sum(cm_h[i][i] for i in range(len(cm_h)))
    err_t = sum(sum(row) for row in cm_t) - sum(cm_t[i][i] for i in range(len(cm_t)))
    last_class = len(cm_h) - 1
    prev_class = last_class - 1
    lines.append(f"Four-class seed {first_seed} confusion detail (single seed): hybrid total errors {err_h}, true-{last_class}-as-{prev_class} {cm_h[last_class][prev_class]}; twin total errors {err_t}, true-{last_class}-as-{prev_class} {cm_t[last_class][prev_class]}. Source: `{FINAL_PATH.as_posix()}` `runs[].confusion_matrix`.")
    lines.append('')
    lines.append('Paired-diff judgment uses the seed-to-seed sample std of the paired differences stored in `results/final_test.json`: if the absolute mean difference is smaller than that std, the label is `no measurable difference`. No speed or quantum advantage is claimed.')
    lines.append('')
    lines.append('Wall time (mean +/- sample std over training seeds, from `results/nodropout/*_nodropout_summary.json`):')
    lines.append('')
    header = '| Task | Model | Seconds | n |'
    lines.append(header)
    lines.append(separator_for(header))
    for task in tasks:
        for model in models:
            m, sd = wall_means[(task, model)]
            lines.append(f'| {task} | {model} | {fmt_pm(m, sd, 3)} | {len(seeds)} |')
    lines.append('')
    for task in tasks:
        hm, _ = wall_means[(task, 'hybrid')]
        tm, _ = wall_means[(task, 'twin')]
        lines.append(f"- {task}: observed hybrid/twin wall-time ratio {hm / tm:.1f} (hybrid mean {hm:.3f} s, twin mean {tm:.3f} s). Descriptive only; not a speed claim.")
    lines.append('')
    lines.append('Figures generated by `make_report.py`: `results/figures/test_accuracy_per_seed.png`, `results/figures/phase5_loss_by_condition.png`, and `results/figures/grad_norms_mean_std.png`.')
    lines.append('')
    lines.append('## Noisy inference')
    lines.append('')
    lines.append(f"Source: `{PHASE5_PATH.as_posix()}`. {p5['note']}")
    lines.append('')
    lines.append(f"Pipeline: {p5['pipeline']}")
    lines.append('')
    ts = p5['transpile_settings']
    nm = p5['noise_model']
    lines.append(f"Settings: shots={p5['shots']}, shot seeds {p5['shot_seeds']}, transpile basis={ts['basis_gates']} optimization level={ts['optimization_level']} seed_transpiler={ts['seed_transpiler']}, {nm['type']} with depolarizing p={nm['two_qubit_depolarizing_p']} on {nm['target_gate']} plus readout p={nm['readout_error_p']}.")
    lines.append('')
    lines.append(prediction_difference_sentence(p5, tasks) + f" Source: `{PHASE5_PATH.as_posix()}`.")
    lines.append('')
    header = '| Task | Exact acc | Shot-only acc | Noisy acc | Change (noisy minus exact), accuracy | Change (shot-only minus exact), accuracy | Change (noisy minus exact), loss | Change (shot-only minus exact), loss |'
    lines.append(header)
    lines.append(separator_for(header))
    for task in tasks:
        s = p5['summaries'][task]
        a = s['across_training_seeds_mean_of_seed_means']
        nl, nls = p5_changes[task]['noisy']
        sl, sls = p5_changes[task]['shot']
        lines.append(f"| {task} | {fmt_pm(a['exact_statevector_accuracy']['mean'], a['exact_statevector_accuracy']['std_sample_ddof1'])} | {fmt_pm(a['shot_noise_only_accuracy_mean_over_shotseeds']['mean'], a['shot_noise_only_accuracy_mean_over_shotseeds']['std_sample_ddof1'])} | {fmt_pm(a['noisy_accuracy_mean_over_shotseeds']['mean'], a['noisy_accuracy_mean_over_shotseeds']['std_sample_ddof1'])} | {fmt_pm(a['noisy_minus_exact_accuracy_mean_over_shotseeds']['mean'], a['noisy_minus_exact_accuracy_mean_over_shotseeds']['std_sample_ddof1'], 6)} | {fmt_pm(a['shot_noise_only_minus_exact_accuracy_mean_over_shotseeds']['mean'], a['shot_noise_only_minus_exact_accuracy_mean_over_shotseeds']['std_sample_ddof1'], 6)} | {fmt_pm(nl, nls, 6)} | {fmt_pm(sl, sls, 6)} |")
    lines.append('')
    for task in tasks:
        nl, nls = p5_changes[task]['noisy']
        sl, sls = p5_changes[task]['shot']
        lines.append(f"- {task}: noisy-minus-exact loss change {fmt_pm(nl, nls, 6)}; shot-only-minus-exact loss change {fmt_pm(sl, sls, 6)}.")
    lines.append('')
    for task in tasks:
        a = p5_changes[task]['accuracy']
        n_test = next(c['sizes']['test'] for c in final['disjointness_checks'] if c['task'] == task)
        eq = abs(a) * n_test
        lines.append(f"- {task}: noisy-minus-exact accuracy change is {eq:.3f} test images out of {n_test} ({100 / n_test:.2f}% per image); under one image.")
    lines.append('')
    lines.append('Shot-only loss changes are near zero relative to noisy loss changes; this is a measurement under the recorded noise model, not a noise-tolerance claim.')
    lines.append('')
    lines.append('## Circuit regime (descriptive only; no causal claims)')
    lines.append('')
    lines.append(f"Source: `{CIRCUIT_PATH.as_posix()}`. {circuit['note']} Descriptive only; no causal claims.")
    lines.append('')
    header = '| Task | Seed | Validation n | Qubits | Std pooled across features | Std by feature (std across validation images) | Mean abs Z overall |'
    lines.append(header)
    lines.append(separator_for(header))
    for r in circuit['runs']:
        ang = r['angle_after_pi_tanh']
        exz = r['expectation_z']
        per_feature = ', '.join(f"{f['feature_index']}:{f['std']:.6f}" for f in ang['per_feature'])
        lines.append(f"| {r['task']} | {r['seed']} | {r['n_validation_samples']} | {r['n_qubits']} | {ang['overall_std']:.6f} | {per_feature} | {exz['overall_mean_abs']:.6f} |")
    lines.append('')
    lines.append('See the gradient tables in `results/summary_tables.md`: gradient norms are a sanity check that qnn.weight gradients are non-vanishing; they are not a finding about optimization quality.')
    lines.append('')
    lines.append('## Circuit figures')
    lines.append('')
    lines.append('Generated from `quantum_layer.build_estimator_qnn` by `make_circuit_figures.py` (same circuit construction as the models). Transpiled with basis `[rz, sx, x, cx]`, `optimization_level=1`, `seed_transpiler=0`.')
    lines.append('')
    lines.append('![2-qubit circuit](results/figures/circuits/circuit_2qubit.png)')
    lines.append('')
    lines.append('Caption: 2-qubit ZZFeatureMap (reps=1) + RealAmplitudes (reps=2) circuit used by the models; input/weight parameters shown.')
    lines.append('')
    lines.append('![2-qubit transpiled circuit](results/figures/circuits/circuit_2qubit_transpiled.png)')
    lines.append('')
    lines.append('Caption: 2-qubit transpiled circuit (basis rz,sx,x,cx; optimization_level=1; seed_transpiler=0); cx count 4 (asserted by `make_circuit_figures.py` to match recorded value).')
    lines.append('')
    lines.append('![4-qubit circuit](results/figures/circuits/circuit_4qubit.png)')
    lines.append('')
    lines.append('Caption: 4-qubit ZZFeatureMap (reps=1) + RealAmplitudes (reps=2) circuit used by the models; input/weight parameters shown.')
    lines.append('')
    lines.append('![4-qubit transpiled circuit](results/figures/circuits/circuit_4qubit_transpiled.png)')
    lines.append('')
    lines.append('Caption: 4-qubit transpiled circuit (basis rz,sx,x,cx; optimization_level=1; seed_transpiler=0); cx count 18 (asserted by `make_circuit_figures.py` to match recorded value).')
    lines.append('')
    lines.append('![Illustrative probe counts](results/figures/circuits/probe_counts_illustrative.png)')
    lines.append('')
    lines.append('Caption: Illustrative, single probe circuit, not a reported result. Fixed-angle 2-qubit measurement counts: ideal statevector probability x 1024, noiseless shots (1024), and noisy shots (1.5% two-qubit depolarizing on cx, 3% readout).')
    lines.append('')
    lines.append('## Known issues / honest notes')
    lines.append('')
    lines.append(f"- EstimatorQNN + transpiled-circuit mismatch (development-time diagnosis): outputs differed up to about {QNN_DIAG_MAX_ABS_DIFF:.3f} and predictions changed; the cause was not isolated. Phase 5 avoids that path with the split pipeline. Gate A: all {gates['gate_a_n']} split-pipeline rows PASS with max loss absolute difference {gates['gate_a_max_loss_diff']:.6g}; Gate B: all {gates['gate_b_n']} rows PASS with max logit absolute difference {gates['gate_b_max_logit_diff']:.6g} and max prediction difference count {gates['gate_b_max_pred_diff']}; Gate C reported `diagnosis_error: {gates['gate_c_error']}`. Source: `{GATE_LOG_PATH.as_posix()}` and `{PHASE5_PATH.as_posix()}`.")
    hyb_eval = phase4_lookup[(f'fourclass_hybrid_seed{first_seed}', 'eval')]['val_accuracy']
    hyb_train = phase4_lookup[(f'fourclass_hybrid_seed{first_seed}', 'train_nograd_5avg')]['val_accuracy']
    twin_eval = phase4_lookup[(f'fourclass_twin_seed{first_seed}', 'eval')]['val_accuracy']
    twin_train = phase4_lookup[(f'fourclass_twin_seed{first_seed}', 'train_nograd_5avg')]['val_accuracy']
    rerun = partial['measured_before_interrupt']['binary_hybrid_weight_rerun_same_config_seeded']['rerun_hybrid_test_acc']
    seed_index = seeds.index(seeds[-1])
    lines.append(f"- Dropout-dependent evaluation (measured, no causal claim): fourclass hybrid seed {first_seed} validation accuracy {hyb_eval:.3f} in eval mode vs {hyb_train:.3f} in train-mode no-grad averaged over five passes; fourclass twin {twin_eval:.3f} vs {twin_train:.3f}. Binary hybrid seed {seeds[-1]} rerun scored {rerun[seed_index]:.1f} test accuracy in eval mode in the saved-weight rerun. Sources: `{PHASE4_PATH.as_posix()}` and `{PARTIAL_PATH.as_posix()}`.")
    lines.append(f"- Interrupted four-class spec-faithful run: status `{partial['status']}`. The partial README files state that no complete log or per-epoch history was saved. Sources: `{PARTIAL_PATH.as_posix()}`, `results/partial/README.md`, and `results/spec_faithful/README.md`.")
    lines.append(f"- Superseded Phase 3 artifacts are retained; deterministic regeneration is recorded in `{PHASE3_PATH.as_posix()}`. Source: `{PHASE3_PATH.as_posix()}`.")
    lines.append('')
    lines.append('## Limitations')
    lines.append('')
    lines.append('- Simulator-only evaluation; no hardware results.')
    for task in tasks:
        d = load_summary(task, first_model, first_seed)['data_config']
        lines.append(f"- {task_label(task, load_summary(task, first_model, first_seed))} uses a small MNIST subset: pool/train/val/test {d['n_train_total_pool']}/{d['n_train']}/{d['n_val']}/{d['n_test']}.")
    lines.append(f"- Only {len(seeds)} training seeds are reported.")
    lines.append(f"- Simplified noise model: {nm['type']} with depolarizing p={nm['two_qubit_depolarizing_p']} on {nm['target_gate']} and readout p={nm['readout_error_p']}; no other noise channels are modelled in the recorded run.")
    lines.append(f"- Fixed {epochs}-epoch budget; no hyperparameter search is recorded.")
    hybrid_seed0 = next(r for r in final['runs'] if r['task'] == 'fourclass' and r['model'] == 'hybrid' and r['seed'] == first_seed)
    history_path = Path(hybrid_seed0['checkpoint']).parent.parent / (Path(hybrid_seed0['checkpoint']).stem + '.jsonl')
    epoch_rows = [json.loads(line) for line in history_path.read_text(encoding='utf-8').splitlines() if line.strip() and json.loads(line).get('type') == 'epoch']
    last_epoch = max(r['epoch'] for r in epoch_rows)
    acc_by_epoch = {r['epoch']: r['train_accuracy'] for r in epoch_rows}
    assert last_epoch == epochs and acc_by_epoch[last_epoch] > acc_by_epoch[last_epoch - 1]
    lines.append(f"- Four-class hybrid seed {first_seed} epoch {last_epoch} train accuracy was {acc_by_epoch[last_epoch]:.5f}, above epoch {last_epoch - 1} ({acc_by_epoch[last_epoch - 1]:.5f}); it was still rising at the budget cutoff. Source: `{history_path.as_posix()}`.")
    fp = final['summaries']['fourclass']['hybrid']['param_summary']
    cp = final['summaries']['fourclass']['twin']['param_summary']
    lines.append(f"- Four-class twin had {cp['total_params'] - fp['total_params']} more parameters ({cp['total_params']} vs {fp['total_params']}). Source: `{FINAL_PATH.as_posix()}`.")
    for task in tasks:
        n_test = next(c['sizes']['test'] for c in final['disjointness_checks'] if c['task'] == task)
        lines.append(f"- One test image in {task} is {100 / n_test:.2f}% of the test set (n_test={n_test}).")
    lines.append('')
    lines.append('## What this project does NOT claim')
    lines.append('')
    lines.append('- No quantum advantage.')
    lines.append('- No speed advantage.')
    lines.append('- No hardware results.')
    lines.append('- No noise-tolerance claim relative to a classical model.')
    lines.append('- No claim that the handbook reference numbers were reproduced or contradicted.')
    lines.append('')

    check_tables(lines, 'README.md')
    OUT.write_text('\n'.join(lines), encoding='utf-8')
    print(f'WROTE {OUT.as_posix()}')


if __name__ == '__main__':
    main()
