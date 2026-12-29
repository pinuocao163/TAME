# Published Summary Results & Artifact Location

This directory holds aggregate scores and selected reported intervals for Tables 1, 2, and 4–13. Training outputs can be written here. The original dialogue-level artifacts are required to recompute uncertainty.

## Included Summary Files

| File | Paper Coverage | Example Command |
| --- | --- | --- |
| `table1_table5_placements.json` | Tables 1, 4, and 5 (placement scores, $R$, $E$, $J - \mathrm{GATE}$, prior systems) | — |
| `table6_rq2_summary.json` | Table 6, Table 7a point errors, Table 8 offset comparison (with `--kpath-json`), and Figs. 3–5 | `python scripts/evaluate.py recovery-accounts --input-json results/table6_rq2_summary.json --kpath-json results/table8_kpath_summary.json` |
| `table7_reliability_equivalence.json` | Published Table 7 decision probabilities and 90% equivalence intervals | `python -m json.tool results/table7_reliability_equivalence.json` |
| `table8_kpath_summary.json` | Table 9 frozen and unfrozen encoders, frozen-encoder ranking pairs (`33/33`), and Table 10c test replay | `python scripts/evaluate.py recovery-accounts --kpath-json results/table8_kpath_summary.json` |
| `table9_check_27_settings.json` | Table 10a (27 settings: 17 accepted, 10 rejected), Table 10b (offset sources on non-probe pathways), accepted $K \ge 4$ summary, failure-inclusive budget | `python scripts/evaluate.py protocol-check --input-json results/table9_check_27_settings.json` |
| `table10_table12_designs.json` | Table 10c validation-locked totals (`26/26` val-locked / `25/26` test-set agreement), Table 11 final designs, Table 12 joint removals, Table 13 dialogue acts (`10` decision / `15` final runs vs. `20` / `25`, `-40%`), and protocol bootstrap totals from Appendix D.3–D.4 | `python scripts/evaluate.py design-summary` |
| `seed_manifest.json` | Seed assignments (`42..46`, `42..56`, `42..44`), corpus test dialogue counts, and exported `confusion_matrices.json` layout | — |

## Table 5 and Table 10 provenance

For MELD-F with additive experts, Table 5 reports the retrained whole-summary placement contrast `J − GATE = −0.28` with 95% CI `[−0.47, −0.10]`. The earlier Table 10 JSON listed expert reliance `0.40` and recovery `0.44`, implying `−0.04`. The original matched arm scores and run records needed to verify `0.40` are unavailable. The Table 10 input uses the recoveries from Table 6 and the probe assignment from Appendix D.3 in rows where the paper gives no reliance. It also includes both frozen-attention rows. This supports the check and offset comparisons. Pathway decisions and borderline budgets that require missing reliance are reported as unavailable.

The replay inputs use rounded scores. Derived estimates may differ in the last digit. `design-summary` shows the reported validation-locked totals and recomputes decisions from the six supplied aggregate score sets. It also counts the models at each training stage with and without priors (Table 11). GPU-hours, the published validation flip rate, and the 15-seed acceptance rates are transcribed from the paper. Use paired validation and test runs to replay decisions at full precision.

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
# Table 7a reliability (10,000 crossed draws: both fixed-reference and paired per-draw rates)
python scripts/evaluate.py reliability \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Equal-budget redundancy estimator comparison: O_F vs. O_hat_all vs. O_hat_probe (paired & crossed CIs)
python scripts/evaluate.py redundancy-compare \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000
```
