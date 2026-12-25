# Anonymous Supplement

This directory defines the artifact schemas referenced in Appendix B.1 of the paper:

- `schema_confusion_matrix.json`: per-dialogue, per-seed confusion matrices
- `schema_subset_counts.json`: diagnostic subset counts (speaker switches, emotion shifts, carryover set $\mathcal{E}$, and turn-length subsets)

## Exporting Supplement Artifacts

After completing 5-seed runs with `--save-dialogues`, export the confusion matrices and subset counts with:

```bash
python scripts/evaluate.py export \
  --dialogues results/iemocap/IEMOCAP_tamed_gate_additive_both_s42_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_additive_both_s43_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_additive_both_s44_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_additive_both_s45_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_additive_both_s46_dialogues.pk \
  --n-classes 6 \
  --out-dir supplement/exported
```

## Paired and Crossed Bootstrap Comparisons

```bash
python scripts/evaluate.py compare \
  --arm-a results/arm_a_s42_dialogues.pk ... results/arm_a_s46_dialogues.pk \
  --arm-b results/arm_b_s42_dialogues.pk ... results/arm_b_s46_dialogues.pk \
  --draws 10000 \
  --bonferroni-m 4 \
  --ni-margin 0.15
```

No raw copyrighted media or speaker-linked raw transcripts are distributed in this repository.
