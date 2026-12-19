# AGENTS.md

## Standing rules
- Every number in any file must come from an actual run recorded in `results/*.json` (or JSONL/checkpoint artifacts referenced by those results). Do not fabricate or estimate metrics.
- The test set is evaluated once. `results/final_test.json` (clean evaluation) is never regenerated (the evaluator refuses if it exists).
- Phase 5 evaluates the same frozen epoch-12 weights on the same test set under noise, writes a separate `results/phase5_noisy.json`, and must never be used to choose or change anything.
- Primary variant is no-dropout (documented validation-selected deviation from the handbook `Dropout2d p=0.5`). Spec-faithful dropout results are a labelled sensitivity check (`results/spec_faithful/`), not the primary result.
- Report mean +/- sample std (ddof=1, n=3). If the hybrid-minus-twin difference is smaller than the seed-to-seed std, write "no measurable difference"; never write "better", "faster" or "advantage" unless it holds under that rule.
- Long jobs run detached with logs, 4 threads each, <= 16 total.
- Work in phases, commit, show real output, and STOP for approval.
- Phase 5 and 6 spec is in `SPEC_PHASES_5_6.md`.
