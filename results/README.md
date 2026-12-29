# Published Summary Results & Artifact Location

This directory holds aggregate scores and selected reported intervals for Tables 1–3 and 5–16. Training outputs can be written here. The original dialogue-level artifacts are required to recompute uncertainty.

## Included Summary Files

| File | Paper Coverage | Example Command |
| --- | --- | --- |
| `table1_table6_placements.json` | Tables 1, 5, and 6 (placement scores, $R$, $E$, $J - \mathrm{GATE}$, prior systems) | — |
| `table7_rq2_summary.json` | Table 7, Table 8a point errors, Table 9 offset comparison (with `--kpath-json`), and Figs. 3–5 | `python scripts/evaluate.py recovery-accounts --input-json results/table7_rq2_summary.json --kpath-json results/table10_kpath_summary.json` |
| `table8_reliability_equivalence.json` | Published Table 8a decision errors and Table 8b 90% equivalence intervals | `python -m json.tool results/table8_reliability_equivalence.json` |
| `table10_kpath_summary.json` | Table 10 frozen and unfrozen encoders, frozen-encoder ranking pairs (`33/33`), Table 12 test replay, and Table 13 band sensitivity | `python scripts/evaluate.py recovery-accounts --kpath-json results/table10_kpath_summary.json` |
| `table11_check_28_settings.json` | Table 11a (28 settings: 18 accepted, 10 rejected), Table 11b (offset sources on non-probe pathways), accepted $K \ge 4$ summary, failure-inclusive budget | `python scripts/evaluate.py protocol-check --input-json results/table11_check_28_settings.json` |
| `table12_table16_designs.json` | Tables 3 & 12 validation-locked totals (`26/26` val-locked / `24/26` test-set agreement), Table 13 borderline bands, Table 14 final designs, Table 15 joint removals, and Table 16 dialogue acts (`10` decision / `15` final runs vs. `20` / `25`, `-40%`) | `python scripts/evaluate.py design-summary` |
| `seed_manifest.json` | Seed assignments (`42..46`, `42..56`, `42..44`), corpus test dialogue counts, and exported `confusion_matrices.json` layout | — |

## Table 6 and Table 11 provenance

For MELD-F with additive experts, Table 6 reports the retrained whole-summary placement contrast `J − GATE = −0.28` with 95% CI `[−0.47, −0.10]`. The earlier Table 11 JSON listed expert reliance `0.40` and recovery `0.44`, implying `−0.04`. The original matched arm scores and run records needed to verify `0.40` are unavailable. The Table 11 input uses the recoveries from Table 7 and the probe assignment from Appendix D.3 in rows where the paper gives no reliance. It also includes both frozen-attention rows and DailyDialog dialogue acts. This supports the check and offset comparisons. Pathway decisions and borderline budgets that require missing reliance are reported as unavailable.

The replay inputs use rounded scores. Derived estimates may differ in the last digit. `design-summary` shows the reported validation-locked totals and recomputes decisions from the six supplied aggregate score sets. It also counts the models at each training stage with and without priors (Table 14) and replays the borderline-band sweep (Table 13). GPU-hours are transcribed from the paper. Use paired validation and test runs to replay decisions at full precision.

## Regenerating Figures 3–8

```bash
python scripts/plot_figures.py --published --out-dir results/figures
```

The published renderer uses the plotting data and sources for Figures 3–8. To plot new runs, pass `--rq2-json` and optionally `--seeds-json`, `--fig7-json`, and `--fig8-json`.

For Figure 7, `cross_corpus` rows take `name`, `s5`, `meld_p`, and optional `category` and `ci_includes_zero`. Rows in `other_splits` take `name` and `delta_int`, with optional `wf1_input` and `wf1_gate` scores.

## Exporting Per-Dialogue Confusion Matrices & Running Bootstrap Analyses Directly

After running multi-seed training with `--save-dialogues`, export anonymized per-dialogue, per-seed confusion matrices and subset counts following `supplement/schema_confusion_matrix.json` and `supplement/schema_subset_counts.json`:

```bash
python scripts/evaluate.py export \
  --dialogues results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s42_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s43_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s44_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s45_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s46_dialogues.pk \
  --seeds 42 43 44 45 46 \
  --n-classes 6 \
  --out-dir results/exported/IEMOCAP_S5/GATE
```

The `compare`, `compare-contrast`, `reliability`, `redundancy-compare`, and `loo` commands accept raw `*_dialogues.pk` files or exported `confusion_matrices.json` files. Subset contrasts also accept an export containing subset confusion matrices.

```bash
# Table 8a reliability (10,000 crossed draws: both fixed-reference and paired per-draw rates)
python scripts/evaluate.py reliability \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Equal-budget redundancy estimator comparison: O_F vs. O_hat_all vs. O_hat_probe (paired & crossed CIs)
python scripts/evaluate.py redundancy-compare \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000
```
