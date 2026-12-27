# Artifact availability and export

This release contains schemas and export instructions. The original per-dialogue, per-seed predictions, confusion matrices, and subset data are unavailable in the release. The summaries in `results/` support point-summary checks. Recomputing the reported CIs, equivalence tests, and decision error probabilities requires the original predictions or reruns on the same data and splits.

- `schema_confusion_matrix.json`: per-dialogue, per-seed confusion matrices for full dialogue and subset analyses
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
  --seeds 42 43 44 45 46 \
  --n-classes 6 \
  --out-dir results/exported/arm_a
```

## Paired and Crossed Bootstrap Comparisons

Dialogue-level bootstrap commands `compare`, `compare-contrast`, `reliability`, `redundancy-compare`, and `loo` accept raw `*_dialogues.pk` or exported `confusion_matrices.json` files. Use matching seeds and dialogue IDs across arms.

```bash
python scripts/evaluate.py compare \
  --arm-a results/exported/arm_a/confusion_matrices.json \
  --arm-b results/exported/arm_b/confusion_matrices.json \
  --draws 10000 \
  --bonferroni-m 4 \
  --ni-margin 0.15
```

`scripts/evaluate.py subsets` accepts raw dialogue pickles or exports that include `subset_confusion_matrices`. Aggregate `subset_counts.json` alone provides the number of turns in each subset. The export contains counts, with no transcripts, media, or turn-level speaker sequences.
