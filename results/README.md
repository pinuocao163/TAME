# Published Summary Results & Artifact Provenance

This directory holds aggregate paper summaries and reported uncertainty intervals for Tables 1–21 and Figures 3–7 (JSON filenames retain legacy table numbers for CLI backward compatibility). Training outputs and exported per-dialogue artifacts can also be written here.

## One-Command Audit of What Can Be Verified Immediately

Run the bundled verification suite (no GPU or corpus files required):

```bash
python scripts/verify_published.py
python scripts/replay_baselines.py
```

### Verification Scope Boundary

| Category | Verifiable directly from this release? | How to verify / reproduce |
| --- | --- | --- |
| Point estimates, recovery accounts, ranking pairs, offset comparisons (Tables 1–4, 8, 10–13, 15, 17–21; Figs. 3–7) | **Yes** (from `results/*.json`) | `python scripts/verify_published.py`, `python scripts/replay_baselines.py`, `python scripts/evaluate.py recovery-accounts`, `protocol-check`, `design-summary` |
| Pre-training computational-graph structural checks (Table 14) | **Yes** (live PyTorch models) | `python scripts/verify_published.py` or `python scripts/evaluate.py structural-check ...` |
| Bootstrap CI, TOST equivalence, and 10,000-draw protocol resampling **code** | **Yes** (synthetic self-test included) | `python scripts/verify_published.py` exercises `export`, `paired`/`crossed` bootstrap, TOST, NI, and `protocol-bootstrap` |
| Recomputing **published** dialogue-level CIs, TOST intervals, and 10,000-draw resampling rates (Tables 1, 5, 8, 10, 11, 16) | **No** — requires raw dialogue-level predictions or fresh reruns | Run training with `--save-dialogues` on the corpora (see `data/README.md` & `scripts/run_experiments.py`), export via `scripts/evaluate.py export`, then run `compare`, `compare-contrast`, `reliability`, and `protocol-bootstrap` |

Original per-dialogue prediction pickles (`*_dialogues.pk`) and raw per-dialogue confusion matrices are not bundled because IEMOCAP, MELD, and M3ED carry third-party corpus redistribution restrictions and intermediate prediction archives from early runs were not retained alongside the final summary tables. Every statistical command in `scripts/evaluate.py` accepts either raw `*_dialogues.pk` files or anonymized `confusion_matrices.json` exports produced by fresh runs (see `supplement/README.md`).

## Included Summary Files

| File | Current Paper Coverage | Example Command |
| --- | --- | --- |
| `table1_table6_placements.json` | Tables 1, 7, and 8 (placement scores, $R$, $E$, $J - \mathrm{GATE}$, prior systems) | — |
| `table7_rq2_summary.json` | Table 10, Table 11a point errors, Fig. 6 offset comparison (with `--kpath-json`), and Figs. 3–5 | `python scripts/evaluate.py recovery-accounts --input-json results/table7_rq2_summary.json --kpath-json results/table10_kpath_summary.json` |
| `table8_reliability_equivalence.json` | Reported Table 11a decision errors and Table 11b 90% TOST equivalence intervals | `python -m json.tool results/table8_reliability_equivalence.json` |
| `table10_kpath_summary.json` | Table 12 relative costs (`Rel`/`Nec`) for frozen and unfrozen $K\in\{4,6\}$ models, Table 2 worked example, ranking pairs (`33/33` accepted), Table 17 test replay, and Fig. 7 band sensitivity | `python scripts/evaluate.py recovery-accounts --kpath-json results/table10_kpath_summary.json` |
| `table11_check_28_settings.json` | Per-pathway inputs for 29 of the 33 settings in Table 15a–b (17 accepted, 12 rejected). The remaining 4 settings (PubMed RCT context routes, skip connections, attention heads; CoNLL-2003 context routes) are in `table12_table18_designs.json`. | `python scripts/evaluate.py protocol-check --input-json results/table11_check_28_settings.json` |
| `table12_table18_designs.json` | Table 12c validation costs & $P(\mathrm{Nec}\ge 0.15)$, Table 13 layer-wise unfreezing (`0/1/2/4/8/24`), Tables 3 & 17 validation-locked totals (`30/30` val / `28/30` test across 7 models), Fig. 7 bands, Table 18 designs, Table 19 joint pairs, Table 20 non-ERC tasks (DailyDialog DA, PubMed RCT, CoNLL-2003 $K=8$), Tables 5 & 16 resampling and 90% CIs, Table 21 stress test, and Appendix D.5 other metrics/components | `python scripts/evaluate.py design-summary` |
| `seed_manifest.json` | Seed assignments (`42..46`, `42..56`, `42..44`), corpus test dialogue counts, and exported `confusion_matrices.json` layout | — |

## Provenance Notes

### 1. Relative-difference schema in `table10_kpath_summary.json` (Table 12)

Table 12 of the paper reports pathway removal costs **relative to each model's intact W-F1** ($\mathrm{Rel}(k) = J - F_k$, $\mathrm{Nec}(k) = J - T_k$, $\mathrm{Rel}(S_{\mathrm{all}})$, $\mathrm{Nec}(S_{\mathrm{all}})$) rather than absolute intact scores $J$ for the $K\in\{4,6\}$ and unfrozen $K=4$ architectures. Accordingly, `table10_kpath_summary.json` stores `Rel_singles`, `Nec_singles`, `Rel_all`, and `Nec_all` directly (`"score_type": "relative_to_intact"`). An earlier revision of this JSON anchored reconstructed `F_singles`/`T_singles` to the $K=2$ baseline $J$ (`67.11` on MELD-F, `74.09` on IEMOCAP S5, `58.00` on M3ED), which made distinct architectures and unfrozen-encoder models appear to share identical absolute $J$; that synthetic anchoring has been removed. All evaluation helpers (`extract_kpath_differences`, `evaluate_kpath_calibration`, `evaluate.py`, and `replay_baselines.py`) support both this direct relative-difference schema and absolute `(J, F_singles, T_singles, F_all, T_all)` outputs from fresh runs.

### 2. MELD-F additive experts provenance (Tables 8, 10, and 15)

For MELD-F with additive experts and whole-summary removal, Table 8 reports the retrained placement contrast $\mathrm{Nec}(\text{experts}) = J - \mathrm{GATE} = -0.28$ (95% CI $[-0.47, -0.10]$), and Table 10 reports recovery only (`0.42` router, `0.44` experts, `0.41` both; `Rel` and `Nec` are marked `—` in Table 10). Accordingly, `table7_rq2_summary.json` and `table11_check_28_settings.json` store only the reported recoveries (`0.42`, `0.44`, `0.41`) and Table 8 necessity (`-0.28`), without an unverified `Rel_singles` field. An erroneous `0.40` expert-reliance entry from an earlier draft screening JSON (which conflicted with `-0.28` by implying `-0.04`) was removed because the original matched arm logs were not retained. To regenerate fresh matched 5-seed arm scores and dialogue-level predictions for this setting, run:

```bash
python scripts/run_experiments.py --suite source --dataset MELD --meld-split MELD-F
```

### 3. Rounding, recovery-only rows, and legacy JSON key names

- In `table11_check_28_settings.json`, rows where Table 10 reports recovery only (`frozen attention`, `separate attention`, `whole additive`) store `Rec_singles`, `Rec_all`, and `probe_key` from Appendix D.3 so the screening check and offset-source comparisons (Table 15a–b) run directly; pathway keep/drop decisions that depend on omitted reliance are reported as `null`.
- Replay inputs use the paper's two-decimal rounded summaries, so derived quantities may differ in the last displayed digit. `design-summary` recomputes decisions from the seven ERC settings, replays the DailyDialog DA / PubMed RCT / CoNLL-2003 designs, counts models with and without priors (Table 18), and replays the borderline-band sweep over the four accepted frozen models (294 decisions, Fig. 7). `design_search_stopping_bounds` stores lower bounds implied by the stopping steps of Table 18; GPU-hours are transcribed from the paper.
- Historical JSON key names inside `table12_table18_designs.json` (`table14_designs`, `table15_joint_removals`, `table16_dialogue_acts`–`table19_conll2003_ner_k8`, `table23_additional_checks`) are preserved for CLI compatibility and map to Tables 16–20 and Table 5 of the current paper.

## Regenerating Figures

```bash
python scripts/plot_figures.py --published --out-dir results/figures
```

Paper Figures 3–7 correspond to `relnec_large.pdf`, `recovery_large.pdf`, `calibration_costs.pdf`, `offsets_heatmap.pdf`, and `band_sensitivity.pdf` (additional diagnostic scripts in `scripts/paper_figures/` render auxiliary plots). To plot fresh runs, pass `--rq2-json` (and optionally `--seeds-json`, `--fig7-json`, `--fig8-json`).

## Exporting Per-Dialogue Confusion Matrices & Running Bootstrap Analyses

After multi-seed training with `--save-dialogues`, export anonymized per-dialogue, per-seed confusion matrices and subset counts following `supplement/schema_confusion_matrix.json` and `supplement/schema_subset_counts.json`:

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

The `compare`, `compare-contrast`, `reliability`, `redundancy-compare`, `protocol-bootstrap`, and `loo` commands accept raw `*_dialogues.pk` files or exported `confusion_matrices.json` files directly:

```bash
# Table 11a reliability (10,000 crossed draws: fixed-reference and paired per-draw rates)
python scripts/evaluate.py reliability \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Equal-budget redundancy estimator comparison: O_F vs. O_hat_all vs. O_hat_probe
python scripts/evaluate.py redundancy-compare \
  --dialogue-arms-json path/to/rq2_dialogue_arms.json \
  --draws 10000
```
