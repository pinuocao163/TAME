# Published Summary Results & Artifact Location

This directory holds the structured summary files backing Tables 1, 2, 4, 5, 6, 7, 8, 9, and 10 of the paper (Appendix B.1), and serves as the default output directory (`--output-dir results`) for training checkpoints, per-dialogue prediction pickles (`*_dialogues.pk`), and exported per-dialogue, per-seed confusion matrices (`scripts/evaluate.py export`).

## Included Summary Files

| File | Paper Coverage | Example Command |
| --- | --- | --- |
| `table1_table5_placements.json` | Tables 1, 4, and 5 (placement scores, $R$, $E$, $J - \mathrm{GATE}$, prior systems) | — |
| `table6_rq2_summary.json` | All 8 rows of Table 2 (with `--kpath-json`), Table 6, Table 7a point errors, redundancy comparison ($O_F$ vs. $\hat{O}_{\text{all}}$ vs. $\hat{O}_{\text{probe}}$), Figs. 3–5 | `python scripts/evaluate.py recovery-accounts --input-json results/table6_rq2_summary.json --kpath-json results/table8_kpath_summary.json` |
| `table8_kpath_summary.json` | Table 8 ($K=4, 6$), Table 10 ($K=4$ unfrozen RoBERTa), ranking pairs (`32/33`), failure-inclusive $K \ge 4$ budget (`130` vs. `100` runs) | `python scripts/evaluate.py recovery-accounts --kpath-json results/table8_kpath_summary.json` |
| `table9_check_25_settings.json` | Table 9a (25 settings check: 15 accepted, 10 rejected), Table 9b (offset sources on non-probe pathways), accepted $K \ge 4$ summary, failure-inclusive budget | `python scripts/evaluate.py protocol-check --input-json results/table9_check_25_settings.json` |
| `seed_manifest.json` | Seed assignments (`42..46`, `42..56`, `42..44`), corpus test dialogue counts, and exported `confusion_matrices.json` layout | — |

## Regenerating Figures 3–8

```bash
python scripts/plot_figures.py \
  --rq2-json results/table6_rq2_summary.json \
  --out-dir results/figures
```

Pass `--seeds-json`, `--fig7-json`, and `--fig8-json` to also render `dynseeds.pdf` (Fig. 6), `placement_extra.pdf` (Fig. 7), and `controls.pdf` (Fig. 8).

## Exporting Per-Dialogue Confusion Matrices & Running Bootstrap Analyses Directly

After running multi-seed training with `--save-dialogues`, export anonymized per-dialogue, per-seed confusion matrices and subset counts following `supplement/schema_confusion_matrix.json` and `supplement/schema_subset_counts.json`:

```bash
python scripts/evaluate.py export \
  --dialogues results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s42_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s43_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s44_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s45_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s46_dialogues.pk \
  --n-classes 6 \
  --out-dir results/exported/IEMOCAP_S5/GATE
```

All dialogue-level bootstrap commands (`compare`, `compare-contrast`, `reliability`, `redundancy-compare`, and `loo`) accept **either** raw `*_dialogues.pk` files **or** exported `confusion_matrices.json` files directly:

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
