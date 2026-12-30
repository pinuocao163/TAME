# Artifact Availability and Export

This release contains the full training, ablation, structural-check, and statistical evaluation codebase, together with published summary tables in `results/` and export schemas below. Original per-dialogue, per-seed prediction pickles (`*_dialogues.pk`) and raw per-dialogue confusion matrices are not included in this anonymous release due to third-party corpus redistribution constraints (IEMOCAP, MELD, M3ED) and unarchived intermediate prediction files.

- **Verifiable immediately (no GPU or corpus files)**: run `python scripts/verify_published.py` and `python scripts/replay_baselines.py` to verify all point summaries, recovery accounts, ranking pairs, validation-locked decisions, final designs, borderline-band sweeps, live PyTorch computational-graph structural checks (Table 14), and a synthetic self-test of the bootstrap/TOST/resampling statistical code.
- **Requires dialogue-level predictions from reruns**: recomputing the published dialogue-level bootstrap CIs, TOST equivalence intervals, and 10,000-draw protocol resampling rates (Tables 1, 5, 8, 10, 11, 16) requires running the training scripts with `--save-dialogues` on the respective corpora and passing the resulting pickles or exported confusion matrices to `scripts/evaluate.py`.

## Export Schemas

- `schema_confusion_matrix.json`: per-dialogue, per-seed confusion matrices for full dialogue and subset analyses
- `schema_subset_counts.json`: subset counts (emotion shifts vs. stable turns, speaker switches vs. same-speaker turns)

## Exporting Artifacts

After completing 5-seed runs with `--save-dialogues`, export anonymized per-dialogue confusion matrices and subset counts with:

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

Dialogue-level bootstrap commands `compare`, `compare-contrast`, `reliability`, `redundancy-compare`, `protocol-bootstrap`, and `loo` accept raw `*_dialogues.pk` or exported `confusion_matrices.json` files. Use matching seeds and dialogue IDs across arms.

```bash
python scripts/evaluate.py compare \
  --arm-a results/exported/arm_a/confusion_matrices.json \
  --arm-b results/exported/arm_b/confusion_matrices.json \
  --draws 10000 \
  --bonferroni-m 4 \
  --ni-margin 0.15
```

`scripts/evaluate.py subsets` accepts raw dialogue pickles or exports that include `subset_confusion_matrices`. `subset_counts.json` stores the corpus totals separately for each seed. The export contains counts only, with no transcripts, media, or turn-level speaker sequences.
