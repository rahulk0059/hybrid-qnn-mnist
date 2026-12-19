# Partial / interrupted outputs

These files are NOT final results.

- `phase4_metrics.json`: quick smoke run only (2 seeds x 2 epochs, tiny subset). Not a full Phase 4 result.
- `phase4_metrics_full_partial.json`: captured console measurements from a full Phase 4 run that was interrupted by the tool 1-hour timeout. Contains only values observed before interruption; no fabricated numbers.
- `phase4_eval_from_saved_weights.json`: evaluation of saved 4-class weights produced during the interrupted full run (seed 0 hybrid complete; others incomplete/uncertain training provenance). Not a final Phase 4 result.
- `phase4_confusion_*.png`, `phase4_val_accuracy.png`: from quick/partial runs; not final.
- `fourclass_*_seed*.pt`: weights from interrupted/partial 4-class run. Do not treat as final.
- `binary_twin_weight_save_check.json`: reproduction check showing seed-0 twin did not exactly reproduce prior Phase 3 value (0.995 vs 1.0) before deterministic seeding fix.
- `det_run*.txt`, `diag_seed2_rerun.pt`: diagnostics.
- `phase4_hybrid_seed0_per_epoch_history`: not present. `phase4_metrics_full_partial.json` contains only the final seed-0 hybrid summary (`train_loss_last`, `val_loss_last`, `val_acc_last`, wall time), not the 12 per-epoch train/val loss/accuracy or quantum-weight gradient norms. No complete log file was saved for the interrupted full run. No values were fabricated; regenerate in a detached logged run if full history is required.

Reason moved: interrupted/partial runs and/or pre-determinism-fix artifacts that should not be mistaken for final reported results.
