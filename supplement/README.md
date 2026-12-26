# Supplement Artifact Schemas

This directory defines the artifact schemas referenced in Appendix B.1 of the paper:

- `schema_confusion_matrix.json`: per-dialogue, per-seed confusion matrices
- `schema_subset_counts.json`: subset counts (emotion shifts vs. stable turns, speaker switches vs. same-speaker turns)

## Exporting Artifacts

After completing 5-seed runs with `--save-dialogues`, export per-dialogue confusion matrices and subset counts with:

```bash
python scripts/evaluate.py export \
  --dialogues results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s42_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s43_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s44_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s45_dialogues.pk \
              results/iemocap/IEMOCAP_tamed_gate_dynamic_both_s46_dialogues.pk \
  --n-classes 6 \
  --out-dir results/exported/arm_a
```

## Paired and Crossed Bootstrap Comparisons

All dialogue-level bootstrap commands (`compare`, `compare-contrast`, `reliability`, `redundancy-compare`, and `loo`) accept either raw `*_dialogues.pk` pickles or exported `confusion_matrices.json` files directly:

```bash
python scripts/evaluate.py compare \
  --arm-a results/exported/arm_a/confusion_matrices.json \
  --arm-b results/exported/arm_b/confusion_matrices.json \
  --draws 10000 \
  --bonferroni-m 4 \
  --ni-margin 0.15
```

Note: turn-level subset contrasts (`scripts/evaluate.py subsets`) require raw `*_dialogues.pk` files with turn-level labels and speaker IDs. No raw copyrighted media or speaker-linked raw transcripts are distributed in this repository.
