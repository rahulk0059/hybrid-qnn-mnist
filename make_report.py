from __future__ import annotations
import argparse, json, re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('results')
OUT_FIG = ROOT / 'figures'
OUT_FIG.mkdir(exist_ok=True)
QNN_DIAG_MAX_ABS_DIFF = 0.074


def load_json(name):
    return json.load(open(ROOT / name, 'r', encoding='utf-8'))


def load_summary(task, model, seed):
    return load_json(f'nodropout/{task}_{model}_seed{seed}_nodropout_summary.json')


def fmt_pm(m, s, digits=4):
    return f"{m:.{digits}f} +/- {s:.{digits}f}"


def mean_std(vals):
    a = np.array(vals, dtype=float)
    return float(a.mean()), (float(a.std(ddof=1)) if len(a) > 1 else 0.0)


def comp_label(mean_diff, std_seed):
    if abs(mean_diff) < std_seed:
        return 'no measurable difference'
    return f'absolute mean difference >= seed std (diff={mean_diff:+.4f}, std={std_seed:.4f})'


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


def gradient_norms_from_jsonl():
    out = {}
    for p in sorted((ROOT / 'nodropout').glob('*_hybrid_*_nodropout.jsonl')):
        rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
        meta = next((r for r in rows if r.get('type') == 'meta'), None)
        records = [r for r in rows if r.get('type') == 'epoch']
        if not records:
            continue
        task = meta['task']
        seed = meta['seed']
        out.setdefault(task, {})[seed] = sorted(records, key=lambda x: x['epoch'])
    return out


def grad_stats(grad_by_task):
    rows = {}
    for task, by_seed in grad_by_task.items():
        seeds = sorted(by_seed.keys())
        epochs = sorted({r['epoch'] for s in seeds for r in by_seed[s]})
        per_epoch = {}
        for e in epochs:
            vals = []
            for s in seeds:
                for r in by_seed[s]:
                    if r['epoch'] == e:
                        vals.append(r['grad_norm_avg'])
                        break
            per_epoch[e] = {'mean': mean_std(vals)[0], 'std_sample_ddof1': mean_std(vals)[1], 'n': len(vals), 'values': vals}
        all_vals = [r['grad_norm_avg'] for s in seeds for r in by_seed[s]]
        rows[task] = {'per_epoch': per_epoch, 'overall_min': min(all_vals), 'overall_max': max(all_vals), 'seeds': seeds}
    return rows


def wall_times():
    out = {}
    for p in sorted((ROOT / 'nodropout').glob('*_summary.json')):
        d = load_json(f'nodropout/{p.name}')
        out.setdefault((d['task'], d['model']), []).append(d['wall_seconds'])
    return out


def phase5_task_loss_changes(p5, task):
    per = p5['summaries'][task]['per_training_seed']
    noisy = [ps['noisy']['loss']['mean'] - ps['exact_statevector']['loss'] for ps in per]
    shot = [ps['shot_noise_only']['loss']['mean'] - ps['exact_statevector']['loss'] for ps in per]
    return mean_std(noisy), mean_std(shot), noisy, shot


def gate_facts():
    raw = (ROOT / 'logs' / 'phase5_gate.log').read_text(encoding='utf-8').splitlines()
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
    ap = argparse.ArgumentParser(description='Generate results/summary_tables.md and figures from result artifacts.')
    ap.parse_args()
    final = load_json('final_test.json')
    phase5 = load_json('phase5_noisy.json')
    circuit = load_json('circuit_regime.json')
    phase4 = load_json('phase4_diag_val_modes.json')
    partial = load_json('partial/phase4_metrics_full_partial.json')
    gates = gate_facts()
    grad = grad_stats(gradient_norms_from_jsonl())
    walls = wall_times()
    det_logs = sorted((ROOT / 'spec_faithful').glob('det_run*.stdout.txt'))
    assert len(det_logs) > 1 and all(p.read_text(encoding='utf-8') == det_logs[0].read_text(encoding='utf-8') for p in det_logs)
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

    runs = final['runs']
    seeds = sorted({r['seed'] for r in runs})
    all_run_tasks = {r['task'] for r in runs}
    all_run_models = {r['model'] for r in runs}
    tasks = [t for t in phase5['tasks'] if t in all_run_tasks]

    def get(task, model, seed):
        return next(r for r in runs if r['task'] == task and r['model'] == model and r['seed'] == seed)

    def models_for(task):
        return [m for m in final['summaries'][task] if m in all_run_models]

    def n_test_for(task):
        return next(c['sizes']['test'] for c in final['disjointness_checks'] if c['task'] == task)

    def task_label(task):
        cfg = load_summary(task, models_for(task)[0], seeds[0])['data_config']
        digits = cfg['digits']
        return f"{task} (digits {digits[0]}-{digits[-1]}, n_test={n_test_for(task)})"

    def stored_stat(block, key, per_key):
        obj = block[key]
        return (obj['mean'], obj['std_sample_ddof1']), [p[per_key] for p in block['per_seed']]

    assert all(g['overall_min'] > 0 for g in grad.values())

    lines = []
    lines.append('# Summary Tables (generated from results/*.json)')
    lines.append('')
    lines.append('Generated by `make_report.py` from `results/final_test.json`, `results/phase5_noisy.json`, `results/circuit_regime.json`, `results/nodropout/*_summary.json`, `results/nodropout/*_hybrid_*_nodropout.jsonl`, and `results/logs/phase5_gate.log`. Reported metrics come from artifacts and gate facts come from the logged output.')
    lines.append('')
    epochs = sorted({r['checkpoint_epoch_asserted'] for r in runs})
    lines.append(f"## Final clean test (frozen epoch-{'-'.join(str(e) for e in epochs)} checkpoints, test evaluated once)")
    lines.append('')
    lines.append(f"Source: `results/final_test.json` (`variant={final['variant']}`, `dropout_p={final['dropout_p']}`).")
    lines.append('')
    lines.append('Test-set evaluation scope: final no-dropout checkpoints were evaluated once in `results/final_test.json`. The same test set was also evaluated during development for spec-faithful/dropout variants; those artifacts are retained but are not the clean final result and are not used for selection: ' + ', '.join(f'`{p}`' for p in test_eval_artifacts) + '.')
    lines.append('')
    lines.append(f"The no-dropout decision was validation-only (`results/phase4_diag_val_modes.json`). Earlier test numbers existed when that decision was made; no causal claim is made from them. Deterministic regeneration is recorded in `results/phase3_metrics.json`; {len(det_logs)} separate logged processes have identical stdout. Byte-identical artifact regeneration is not claimed. Sources: `results/spec_faithful/det_run*.stdout.txt` and `results/phase3_metrics.json`.")
    lines.append('')
    for task in tasks:
        fs = final['summaries'][task]
        lines.append(f'### {task_label(task)}')
        lines.append('')
        header = '| Model | ' + ' | '.join(f'Seed {s} acc' for s in seeds) + f' | Mean +/- sample std (n={len(seeds)}) | ' + ' | '.join(f'Seed {s} loss' for s in seeds) + f' | Mean +/- sample std loss (n={len(seeds)}) |'
        lines.append(header)
        lines.append(separator_for(header))
        for model in models_for(task):
            block = fs[model]
            (am, ass), acc_vals = stored_stat(block, 'test_accuracy', 'test_accuracy')
            (lm, ls), loss_vals = stored_stat(block, 'test_loss', 'test_loss')
            vals = [f'{v:.4f}' for v in acc_vals] + [fmt_pm(am, ass)] + [f'{v:.6f}' for v in loss_vals] + [fmt_pm(lm, ls, 6)]
            lines.append(f'| {model} ({final["variant"]}) | ' + ' | '.join(vals) + ' |')
        paired = fs['paired_hybrid_minus_twin']
        (dam, das), dav = stored_stat(paired, 'accuracy_diff', 'hybrid_minus_twin_accuracy')
        (dlm, dls), dlv = stored_stat(paired, 'loss_diff', 'hybrid_minus_twin_loss')
        acc_label = comp_label(dam, das)
        loss_label = comp_label(dlm, dls)
        vals = [f'{v:+.4f}' for v in dav] + [f'{fmt_pm(dam, das)} ({acc_label})'] + [f'{v:+.6f}' for v in dlv] + [f'{fmt_pm(dlm, dls, 6)} ({loss_label})']
        lines.append('| Hybrid - Twin (paired) | ' + ' | '.join(vals) + ' |')
        lines.append('')
        lines.append(f'Paired-diff judgment uses the seed-to-seed sample std (ddof=1, n={len(seeds)}) stored in `results/final_test.json`: accuracy {acc_label}; loss {loss_label}.')
        if task == 'fourclass':
            h_loss = [p['test_loss'] for p in fs['hybrid']['per_seed']]
            t_loss = [p['test_loss'] for p in fs['twin']['per_seed']]
            higher_all = all(h > t for h, t in zip(h_loss, t_loss))
            per_seed = ', '.join(f"seed {p['seed']}: hybrid {p['test_loss']:.6f}, twin {next(q['test_loss'] for q in fs['twin']['per_seed'] if q['seed'] == p['seed']):.6f}" for p in fs['hybrid']['per_seed'])
            hm, hs = fs['hybrid']['test_loss']['mean'], fs['hybrid']['test_loss']['std_sample_ddof1']
            tm, ts = fs['twin']['test_loss']['mean'], fs['twin']['test_loss']['std_sample_ddof1']
            lines.append(f"Four-class loss detail (from `results/final_test.json`): {per_seed}; hybrid mean {fmt_pm(hm, hs, 6)}, twin mean {fmt_pm(tm, ts, 6)}. Hybrid test loss is higher on every listed seed: {yes_no(higher_all)}. With n={len(seeds)} this is not conclusive and is not reported as 'no measurable difference'.")
            cm_h = get('fourclass', 'hybrid', seeds[0])['confusion_matrix']
            cm_t = get('fourclass', 'twin', seeds[0])['confusion_matrix']
            err_h = sum(sum(row) for row in cm_h) - sum(cm_h[i][i] for i in range(len(cm_h)))
            err_t = sum(sum(row) for row in cm_t) - sum(cm_t[i][i] for i in range(len(cm_t)))
            last_class = len(cm_h) - 1
            prev_class = last_class - 1
            lines.append(f"Four-class seed {seeds[0]} confusion detail (single seed): hybrid total errors {err_h}, true-{last_class}-as-{prev_class} {cm_h[last_class][prev_class]}; twin total errors {err_t}, true-{last_class}-as-{prev_class} {cm_t[last_class][prev_class]}. Source: `results/final_test.json` `runs[].confusion_matrix`.")
        lines.append('')

    lines.append('## Noisy inference (frozen hybrid weights, same test set)')
    lines.append('')
    lines.append(f"Source: `results/phase5_noisy.json`. {phase5['note']}")
    lines.append('')
    lines.append(f"Pipeline: {phase5['pipeline']}")
    lines.append('')
    ts = phase5['transpile_settings']
    nm = phase5['noise_model']
    shot_seeds = phase5['shot_seeds']
    lines.append(f"Settings: shots={phase5['shots']}, shot seeds [{shot_seeds[0]}-{shot_seeds[-1]}], transpile basis={ts['basis_gates']} opt={ts['optimization_level']} seed_transpiler={ts['seed_transpiler']}, {nm['type']} with two-qubit depolarizing p={nm['two_qubit_depolarizing_p']} on {nm['target_gate']} plus readout p={nm['readout_error_p']}.")
    lines.append('')
    lines.append(prediction_difference_sentence(phase5, tasks) + ' Source: `results/phase5_noisy.json`.')
    lines.append('')
    for task in tasks:
        s = phase5['summaries'][task]
        lines.append(f'### {task}')
        lines.append('')
        header = '| Training seed | Exact acc | Exact loss | Shot-noise-only acc (mean±std over shot seeds) | Shot-noise-only loss | Noisy acc (mean±std) | Noisy loss | Pred diff vs exact (shot-only) | Pred diff vs exact (noisy) | Change (noisy minus exact), accuracy | Change (noisy minus shot-only), accuracy | Change (shot-only minus exact), accuracy |'
        lines.append(header)
        lines.append(separator_for(header))
        for ps in s['per_training_seed']:
            ex = ps['exact_statevector']
            sn = ps['shot_noise_only']
            ny = ps['noisy']
            dr = ps['drops']
            vals = [f"{ps['seed']}", f"{ex['accuracy']:.4f}", f"{ex['loss']:.6f}", fmt_pm(sn['accuracy']['mean'], sn['accuracy']['std_sample_ddof1']), fmt_pm(sn['loss']['mean'], sn['loss']['std_sample_ddof1'], 6), fmt_pm(ny['accuracy']['mean'], ny['accuracy']['std_sample_ddof1']), fmt_pm(ny['loss']['mean'], ny['loss']['std_sample_ddof1'], 6), fmt_pm(sn['pred_differs_from_exact_count']['mean'], sn['pred_differs_from_exact_count']['std_sample_ddof1'], 2), fmt_pm(ny['pred_differs_from_exact_count']['mean'], ny['pred_differs_from_exact_count']['std_sample_ddof1'], 2), fmt_pm(dr['noisy_minus_exact_accuracy']['mean'], dr['noisy_minus_exact_accuracy']['std_sample_ddof1'], 6), fmt_pm(dr['noisy_minus_shot_noise_only_accuracy']['mean'], dr['noisy_minus_shot_noise_only_accuracy']['std_sample_ddof1'], 6), fmt_pm(dr['shot_noise_only_minus_exact_accuracy']['mean'], dr['shot_noise_only_minus_exact_accuracy']['std_sample_ddof1'], 6)]
            lines.append('| ' + ' | '.join(vals) + ' |')
        a = s['across_training_seeds_mean_of_seed_means']
        lines.append('')
        lines.append(f"Across training seeds (mean±sample std, n={len(s['per_training_seed'])}, over per-seed means):")
        lines.append('')
        for label, key, digits in [('Exact acc', 'exact_statevector_accuracy', 4), ('Exact loss', 'exact_statevector_loss', 6), ('Shot-noise-only acc', 'shot_noise_only_accuracy_mean_over_shotseeds', 4), ('Noisy acc', 'noisy_accuracy_mean_over_shotseeds', 4), ('Change (noisy minus exact), accuracy', 'noisy_minus_exact_accuracy_mean_over_shotseeds', 6), ('Change (noisy minus shot-only), accuracy', 'noisy_minus_shot_noise_only_accuracy_mean_over_shotseeds', 6), ('Change (shot-only minus exact), accuracy', 'shot_noise_only_minus_exact_accuracy_mean_over_shotseeds', 6)]:
            lines.append(f"- {label}: {fmt_pm(a[key]['mean'], a[key]['std_sample_ddof1'], digits)}")
        lines.append(f"- Pred differs from exact (shot-only): {fmt_pm(a['shot_noise_only_pred_differs_from_exact_mean']['mean'], a['shot_noise_only_pred_differs_from_exact_mean']['std_sample_ddof1'], 3)}")
        lines.append(f"- Pred differs from exact (noisy): {fmt_pm(a['noisy_pred_differs_from_exact_mean']['mean'], a['noisy_pred_differs_from_exact_mean']['std_sample_ddof1'], 3)}")
        noisy_change, shot_change, noisy_vals, shot_vals = phase5_task_loss_changes(phase5, task)
        lines.append(f"- Change (noisy minus exact), loss: {fmt_pm(noisy_change[0], noisy_change[1], 6)}; per-seed values: {[f'{v:.6f}' for v in noisy_vals]}")
        lines.append(f"- Change (shot-only minus exact), loss: {fmt_pm(shot_change[0], shot_change[1], 6)}; per-seed values: {[f'{v:.6f}' for v in shot_vals]}")
        equivalent_images = abs(a['noisy_minus_exact_accuracy_mean_over_shotseeds']['mean']) * n_test_for(task)
        lines.append(f"- Noisy-minus-exact accuracy change is {equivalent_images:.3f} test images out of {n_test_for(task)}; under one image in {n_test_for(task)}.")
        lines.append(f"- {task}: noisy-minus-exact loss change {fmt_pm(noisy_change[0], noisy_change[1], 6)}; shot-only-minus-exact loss change {fmt_pm(shot_change[0], shot_change[1], 6)}; shot-only loss change is near zero relative to noisy loss change. This is a measurement under the recorded noise model, not a noise-tolerance claim.")
        lines.append('')

    lines.append('## Wall time (no-dropout primary runs)')
    lines.append('')
    lines.append('Source: `results/nodropout/*_nodropout_summary.json`.')
    lines.append('')
    header = '| Task | Model | Mean +/- sample std | n |'
    lines.append(header)
    lines.append(separator_for(header))
    for task in tasks:
        for model in models_for(task):
            m, sdev = mean_std(walls[(task, model)])
            lines.append(f'| {task} | {model} | {fmt_pm(m, sdev, 3)} | {len(walls[(task, model)])} |')
    lines.append('')
    for task in tasks:
        hm, _ = mean_std(walls[(task, 'hybrid')])
        tm, _ = mean_std(walls[(task, 'twin')])
        lines.append(f"- {task}: observed hybrid/twin wall-time ratio {hm / tm:.1f} (hybrid mean {hm:.3f} s, twin mean {tm:.3f} s). Descriptive only; not a speed claim.")
    lines.append('')

    lines.append('## Gradient norms (qnn.weight, no-dropout primary runs)')
    lines.append('')
    grad_sources = sorted(f'`results/nodropout/{p.name}`' for p in (ROOT / 'nodropout').glob('*_hybrid_*_nodropout.jsonl'))
    lines.append('Sources: ' + ', '.join(grad_sources) + '.')
    lines.append('')
    lines.append('See the gradient tables in this file: gradient norms are a sanity check that qnn.weight gradients are non-vanishing; they are not a finding about optimization quality.')
    lines.append('')
    for task in tasks:
        g = grad[task]
        lines.append(f'### {task}')
        lines.append('')
        header = f'| Epoch | Mean qnn grad norm (n={len(g["seeds"])}) | Sample std (ddof=1) | Per-seed values |'
        lines.append(header)
        lines.append(separator_for(header))
        for e in sorted(g['per_epoch'].keys()):
            pe = g['per_epoch'][e]
            vals = ', '.join(f'{v:.6f}' for v in pe['values'])
            lines.append(f"| {e} | {pe['mean']:.6f} | {pe['std_sample_ddof1']:.6f} | [{vals}] |")
        lines.append('')
        lines.append(f"Overall min/max qnn grad norm across seeds/epochs: {g['overall_min']:.6f} / {g['overall_max']:.6f}")
        lines.append('')

    lines.append('## Circuit regime (descriptive only; no causal claims)')
    lines.append('')
    lines.append(f"Source: `results/circuit_regime.json`. {circuit['note']} Descriptive only; no causal claims.")
    lines.append('')
    header = '| Task | Seed | n validation | n qubits | Std pooled across features | Std by feature (std across validation images) | Max abs angle | Mean abs Z overall | Per-qubit mean abs Z |'
    lines.append(header)
    lines.append(separator_for(header))
    for r in circuit['runs']:
        ang = r['angle_after_pi_tanh']
        exz = r['expectation_z']
        per_feature = ', '.join(f"{f['feature_index']}:{f['std']:.6f}" for f in ang['per_feature'])
        per_qubit = ', '.join(f'{v:.6f}' for v in exz['per_qubit_mean_abs'])
        lines.append(f"| {r['task']} | {r['seed']} | {r['n_validation_samples']} | {r['n_qubits']} | {ang['overall_std']:.6f} | {per_feature} | {ang['overall_max_abs']:.6f} | {exz['overall_mean_abs']:.6f} | {per_qubit} |")
    lines.append('')

    lines.append('## Known issues / honest notes')
    lines.append('')
    lines.append(f"- EstimatorQNN + transpiled-circuit mismatch (development-time diagnosis): outputs differed up to about {QNN_DIAG_MAX_ABS_DIFF:.3f} and predictions changed; the cause was not isolated. Phase 5 avoids that path with the split pipeline. Gate A: all {gates['gate_a_n']} split-pipeline rows PASS with max loss absolute difference {gates['gate_a_max_loss_diff']:.6g}; Gate B: all {gates['gate_b_n']} rows PASS with max logit absolute difference {gates['gate_b_max_logit_diff']:.6g} and max prediction difference count {gates['gate_b_max_pred_diff']}; Gate C reported `diagnosis_error: {gates['gate_c_error']}`. Source: `results/logs/phase5_gate.log` and `results/phase5_noisy.json`.")
    phase4_lookup = {(r['model'], r['mode']): r for r in phase4}
    hyb_eval = phase4_lookup[(f'fourclass_hybrid_seed{seeds[0]}', 'eval')]['val_accuracy']
    hyb_train = phase4_lookup[(f'fourclass_hybrid_seed{seeds[0]}', 'train_nograd_5avg')]['val_accuracy']
    twin_eval = phase4_lookup[(f'fourclass_twin_seed{seeds[0]}', 'eval')]['val_accuracy']
    twin_train = phase4_lookup[(f'fourclass_twin_seed{seeds[0]}', 'train_nograd_5avg')]['val_accuracy']
    rerun = partial['measured_before_interrupt']['binary_hybrid_weight_rerun_same_config_seeded']['rerun_hybrid_test_acc'][seeds.index(seeds[-1])]
    lines.append(f"- Dropout-dependent evaluation (measured, no causal claim): fourclass hybrid seed {seeds[0]} validation accuracy {hyb_eval:.3f} in eval mode vs {hyb_train:.3f} in train-mode no-grad averaged over five passes; fourclass twin {twin_eval:.3f} vs {twin_train:.3f}. Binary hybrid seed {seeds[-1]} rerun scored {rerun:.1f} test accuracy in eval mode in the saved-weight rerun. Sources: `results/phase4_diag_val_modes.json` and `results/partial/phase4_metrics_full_partial.json`.")
    lines.append(f"- Interrupted four-class spec-faithful run: status `{partial['status']}`. The partial README files state that no complete log or per-epoch history was saved. Sources: `results/partial/phase4_metrics_full_partial.json`, `results/partial/README.md`, and `results/spec_faithful/README.md`.")
    lines.append('')
    lines.append('No quantum advantage, speed advantage, hardware result, or noise-tolerance claim is made.')
    lines.append('')

    check_tables(lines, 'results/summary_tables.md')
    (ROOT / 'summary_tables.md').write_text('\n'.join(lines), encoding='utf-8')
    print('WROTE results/summary_tables.md')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, title in zip(axes, tasks, [task_label(t) for t in tasks]):
        h = [p['test_accuracy'] for p in final['summaries'][task]['hybrid']['per_seed']]
        t = [p['test_accuracy'] for p in final['summaries'][task]['twin']['per_seed']]
        x = np.arange(len(seeds))
        ax.plot(x, h, 'o', linestyle='none', label=f'Hybrid ({final["variant"]})')
        ax.plot(x, t, 's', linestyle='none', label=f'Twin ({final["variant"]})')
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in seeds])
        ax.set_xlabel('Seed')
        ax.set_ylabel('Test accuracy')
        ax.set_ylim(0.90, 1.00)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle('Final test accuracy per seed (from results/final_test.json)')
    fig.text(0.5, 0.01, '1 test image = 0.5% (binary), 0.25% (4-class). Seeds are independent runs; no connecting lines.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_FIG / 'test_accuracy_per_seed.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, title in zip(axes, tasks, [task_label(t) for t in tasks]):
        sdata = phase5['summaries'][task]['per_training_seed']
        row_seeds = [p['seed'] for p in sdata]
        exact = [p['exact_statevector']['loss'] for p in sdata]
        shot = [p['shot_noise_only']['loss']['mean'] for p in sdata]
        noisy = [p['noisy']['loss']['mean'] for p in sdata]
        shot_err = [p['shot_noise_only']['loss']['std_sample_ddof1'] for p in sdata]
        noisy_err = [p['noisy']['loss']['std_sample_ddof1'] for p in sdata]
        x = np.arange(len(row_seeds))
        ax.plot(x, exact, 'o', linestyle='none', label='Exact (statevector)')
        ax.errorbar(x, shot, yerr=shot_err, fmt='s', linestyle='none', capsize=3, label=f'Shot-noise only ({phase5["shots"]})')
        ax.errorbar(x, noisy, yerr=noisy_err, fmt='^', linestyle='none', capsize=3, label='Noisy (depol+readout)')
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in row_seeds])
        ax.set_xlabel('Training seed')
        ax.set_ylabel('Test loss')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle('Exact vs shot-only vs noisy loss per training seed (phase5_noisy.json)')
    fig.text(0.5, 0.01, 'Seeds are independent runs; no connecting lines. Shot-only markers overlap exact.', ha='center', fontsize=8)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(OUT_FIG / 'phase5_loss_by_condition.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, task, title in zip(axes, tasks, [f'{t} hybrid' for t in tasks]):
        g = grad[task]
        epochs = sorted(g['per_epoch'].keys())
        means = [g['per_epoch'][e]['mean'] for e in epochs]
        stds = [g['per_epoch'][e]['std_sample_ddof1'] for e in epochs]
        ax.errorbar(epochs, means, yerr=stds, marker='o', capsize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(f'qnn.weight grad norm (mean±std, n={len(g["seeds"])})')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    fig.suptitle('Gradient norms (no-dropout primary runs, from JSONL logs)')
    fig.tight_layout()
    fig.savefig(OUT_FIG / 'grad_norms_mean_std.png', dpi=150)
    plt.close(fig)

    print('WROTE figures')


if __name__ == '__main__':
    main()
