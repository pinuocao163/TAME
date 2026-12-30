# Published Summary Results & Artifact Location

This directory holds aggregate scores and selected reported intervals for Tables 1–22 and Figs. 3–10 (filenames retain legacy table numbers for CLI compatibility). Training outputs can be written here. The original dialogue-level artifacts are required to recompute uncertainty.

## Included Summary Files

| File | Paper Coverage | Example Command |
| --- | --- | --- |
| `table1_table6_placements.json` | Tables 1, 5, and 6 (placement scores, $R$, $E$, $J - \mathrm{GATE}$, prior systems) | — |
| `table7_rq2_summary.json` | Table 8, Table 9a point errors, Fig. 8 offset comparison (with `--kpath-json`), and Figs. 3–5 | `python scripts/evaluate.py recovery-accounts --input-json results/table7_rq2_summary.json --kpath-json results/table10_kpath_summary.json` |
| `table8_reliability_equivalence.json` | Published Table 9a decision errors and Table 9b 90% equivalence intervals | `python -m json.tool results/table8_reliability_equivalence.json` |
| `table10_kpath_summary.json` | Table 10 frozen and unfrozen encoders, Table 2 worked example, frozen-encoder ranking pairs (`33/33`), Table 12 test replay, and Fig. 9 band sensitivity | `python scripts/evaluate.py recovery-accounts --kpath-json results/table10_kpath_summary.json` |
| `table11_check_28_settings.json` | Per-pathway inputs for 29 of the 33 settings in Table 14 (17 accepted, 12 rejected). The context-route, skip-connection and attention-head results for the remaining four settings are in the design summary file. | `python scripts/evaluate.py protocol-check --input-json results/table11_check_28_settings.json` |
| `table12_table18_designs.json` | Table 11c $P(\mathrm{Nec}\ge 0.15)$, Table 12 layer-wise unfreezing (`0/1/2/4/8/24`), Tables 3 & 14 validation-locked totals (`30/30` val / `28/30` test across 7 models), Fig. 10 bands, Table 15 designs, Table 16 pairs, Tables 17–19 DailyDialog DA / PubMed RCT / CoNLL-2003 NER ($K=8$, `-55.6%`), Table 20 & Appendix D.5 resampling, Appendix D.6 risk–compute trade-off, Table 4 components, and Appendix D.6 metrics | `python scripts/evaluate.py design-summary` |
| `seed_manifest.json` | Seed assignments (`42..46`, `42..56`, `42..44`), corpus test dialogue counts, and exported `confusion_matrices.json` layout | — |

## Table 6 and Table 11 provenance

For MELD-F with additive experts, Table 6 reports the retrained whole-summary placement contrast `J − GATE = −0.28` with 95% CI `[−0.47, −0.10]`. The earlier screening JSON listed expert reliance `0.40` and recovery `0.44`, implying `−0.04`. The original matched arm scores and run records needed to verify `0.40` are unavailable. The `table11_check_28_settings.json` input uses the recoveries from Table 8 and the probe assignment from Appendix D.3 in rows where the paper gives no reliance. It also includes both frozen-attention rows and DailyDialog dialogue acts. This supports the check and offset comparisons. Pathway decisions and borderline budgets that require missing reliance are reported as unavailable.

The replay inputs use rounded scores. Derived estimates may differ in the last digit. `design-summary` recomputes decisions from the seven supplied ERC settings and replays the PubMed and CoNLL residual-route designs. It also counts the models at each training stage with and without priors (Table 17) and replays the borderline-band sweep (Fig. 9). The joint costs in `design_search_stopping_bounds` are lower bounds implied by the reported stopping points in Table 17. GPU-hours are transcribed from the paper. Use paired validation and test runs to replay decisions at full precision.

The historical JSON keys `table14_designs`, `table15_joint_removals`, and `table16_dialogue_acts` through `table19_conll2003_ner_k8` include Table 17 designs, Table 18 pairs, Table 19 task results, and Table 20 resampling.

## Regenerating Figures 3–10

```bash
python scripts/plot_figures.py --published --out-dir results/figures
```

The published renderer uses the plotting data and sources for Figures 3–10 and two summary plots (resampling, risk–compute) that are not shown in the paper. To plot new runs, pass `--rq2-json` and optionally `--seeds-json`, `--fig7-json`, and `--fig8-json`.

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
# Table 9a reliability (10,000 crossed draws: both fixed-reference and paired per-draw rates)
python scripts/evaluate.py reliability \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Equal-budget redundancy estimator comparison: O_F vs. O_hat_all vs. O_hat_probe (paired & crossed CIs)
python scripts/evaluate.py redundancy-compare \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000
```
