# When Ablation Misleads: Reliance, Necessity, and Shared Recovery in a Multimodal Mixture of Experts

Official companion implementation for *"When Ablation Misleads: Reliance, Necessity, and Shared Recovery in a Multimodal Mixture of Experts"*.

## Overview

Ablating a component of a trained model measures **reliance** (how much fixed weights depend on it), whereas architectural design depends on **necessity** (how much performance degrades after retraining without it). We study this gap through **recovery** ($\mathrm{Rec}(S) = T_S - F_S = \mathrm{Rel}(S) - \mathrm{Nec}(S)$) on context pathways in a multimodal Mixture of Experts (MoE) for emotion recognition in conversations (ERC).

This repository implements:

- **TAMED** (*Topology-Aware Mixture of Experts for Dialogue*, Section 3 & Appendix A.1) and controlled alternatives: dynamic and additive expert conditioning, six alternative conditioning mechanisms, matched-budget single-path and two-path dense FFNs, plain MoE heads, single-stream backbones, and an independent **sparse top-2 MoE** over eight feed-forward experts.
- **Controlled Context Placement (RQ1, Tables 1 & 6, Figs. 6–8)**: separating router access ($R = G(\text{JOINT}) - G(\text{INPUT})$) from expert removal ($E = G(\text{GATE}) - G(\text{JOINT})$), along with speaker permutation, stop-gradient load balancing (`--sg-balance`), normalization policies, frozen attention, one-pass baseline, and context-free experts reading single utterances ($U_i^q$).
- **Reliance vs. Necessity, Shared Recovery & Calibrated Ablation (RQ2 & RQ3, Tables 2–3 & 7–16, Figs. 3–5)**:
  - Fixed-weight ablation ($F_S$) vs. retrained evaluation ($T_S$) for bias removal ($h_\Phi \to h_0$) and whole-summary removal ($h = 0$).
  - Four accounts of recovery (**Takeover**, **Additive**, **Proportional**, **Shared**), repair overlap $\Omega = \mathrm{Rec}(a) + \mathrm{Rec}(b) - \mathrm{Rec}(ab) = O - O_F$, ratio $\gamma$, fixed-offset transfer ($0.20$), single-control calibration ($\hat{\eta} = \mathrm{Rec}(S_{\text{all}})$), control+probe pooled calibration ($\hat{\eta}_{\text{pool}} = \frac{1}{2}[\mathrm{Rec}(S_{\text{all}}) + \mathrm{Rec}(k^*)]$), and equal-budget redundancy comparison ($\hat{O}_{\text{all}} = O_F + \mathrm{Rec}(S_{\text{all}})$ vs. $\hat{O}_{\text{probe}} = O_F + \mathrm{Rec}(k^*)$).
  - Source controls include frozen or separate attention, and placebo perturbations at the router, experts, or both. The same-turn expert control keeps both modalities in a branch while masking other turns. The four-layer dense Transformer predicts DailyDialog dialogue acts with one independently removable bias per layer (Table 16).
  - The probe-first check retrains the largest-damage pathway. It skips the all-off control when the probe differs from the corpus's $K=2$ validation-set prior $\eta_0^{\text{val}}$ (`0.17` on MELD, `0.24` on IEMOCAP S5, `0.27` on M3ED; Table 7 caption) by more than `0.08`. Otherwise, it trains the control and checks the probe against it. The borderline retraining band is `[0.10, 0.20]`. Locked on validation data across the six $K \ge 4$ settings (Tables 3 & 12), the protocol agrees with validation-locked full retraining on `26/26` decisions and with test-set full retraining on `24/26` (matching full retraining on test scores as well, where all `12/12` calibration-only decisions and all `6/6` final designs agree). On DailyDialog dialogue acts (Table 16), decisions take `10` runs vs. `20`, and the full stepwise protocol including the final design takes `15` runs vs. `25` (`-40%`).
- **Encoders, Language Models & Statistical Inference (Appendix B.1–B.3, C.3 & D)**:
  - Feature extraction from frozen Chinese RoBERTa-wwm-ext, WavLM-Large, and CLIP ViT-L/14, or from fine-tuned RoBERTa-Large and EmoBERTa (`scripts/extract_features.py`). The Qwen2.5-Omni-7B entry point supports Thinker feature extraction, frozen heads, LoRA, and greedy generative evaluation (`scripts/train_omni.py`).
  - Paired and crossed whole-dialogue/seed bootstrap CIs (10,000 draws) accepting either `*_dialogues.pk` files or exported `confusion_matrices.json` directly, Bonferroni correction ($m = 4$, 98.75\% CIs), non-inferiority testing ($\delta_{\text{NI}} = 0.15$), TOST equivalence testing ($\pm 0.10$ at 90\% CI), Table 8a reliability and keep/drop decision error reporting both fixed full-sample reference and paired per-draw retrained reference, subset contrasts with class-proportion-matched reweighted confusion matrices, and fixed-weight routing stability bounds (Eq. 15, Appendix A.2).

The probe threshold and borderline band were fixed on the validation scores of the seven bias settings and held constant for the test evaluations and 21 additional settings (28 settings in total in Table 11a: 18 accepted, 10 rejected, including the two frozen-attention settings and DailyDialog dialogue acts). The release includes paper summaries and artifact export schemas. Recomputing the published confidence intervals, equivalence tests, and decision error rates requires the original dialogue-level records or fresh predictions from reruns. See [artifact availability and export](supplement/README.md).

## Methodology Summary

1. **Two Stages of Dialogue Context (Section 3.2)**: Modality projections with sinusoidal positions and local speaker embeddings form $U^m \in \mathbb{R}^{L \times d}$ ($m \in \{T, A, V\}$, $d = 128$; $d = 256$ single-stream). Nine directed 8-head attention branches compute utterance states $X^{p \to q} = U^q + \mathrm{Drop}(\mathrm{MHA}(U^q, U^p, U^p))$ (Eq. 1). A single-head second-stage attention layer builds summary $h_r = (A_r V)_i$ with relational bias $\Phi_{ij} = w_s \mathbf{1}[s_i = s_j] - w_t |i - j|$ ($w_s, w_t > 0$, softplus-parameterized, initialized at $1.0$ and $0.1$; $r = 0$ removes the bias while keeping content attention; Eqs. 2–3).
2. **Context-Routed Mixture of Experts (Section 3.3)**: A router $g(u) = \mathrm{softmax}(u W_g + b_g)$ weights $N = 8$ experts (four bottleneck experts $\mathcal{B}$ passing through a Gaussian VIB and four direct experts $\mathcal{D}$; Eq. 11) across three placements (Eq. 4): `input` (experts read $h$), `joint` (router and experts read $h$), and `gate` (router only reads $h$). By default, `input` and `joint` use dynamic experts reading $x + \sigma([x, h] U_d + b_d) \odot h$ (+0.30M params); `--expert-cond additive` keeps all placements at identical size.
3. **Calibrated Ablation & Two-Part Check (Section 4.4)**. Apply the offset to a single pathway or a joint removal $S$ using $\widehat{\mathrm{Nec}}(S) = \mathrm{Rel}(S) - \mathrm{Rec}(S_{\text{all}})$. Check parameter preservation and shared summary sources before training the probe and control. Retrain each pathway after a failed check. After acceptance, retrain borderline pathways individually. Add a removal to the final design only while the joint cost stays below `0.15`, then retrain the chosen design.

## Environment and Dependencies

- Python 3.9+
- PyTorch 2.1+ (CUDA recommended for multi-seed training)

Install core dependencies:

```bash
pip install -r requirements.txt
```

If running the unfrozen RoBERTa text-encoder control (`--unfreeze-text-encoder`, Tables 7, 10 & 11), also install `transformers>=4.35.0`.

## Project Structure

```text
.
├── configs/
│   ├── datasets.json                # Splits, feature dimensions, seeds, hyperparameters, and calibration defaults
│   └── encoders.json                # Encoder extraction and fine-tuning specs (Appendix B.1)
├── data/
│   └── README.md                    # Corpus acquisition, pickle schemas, and alignment notes
├── results/
│   ├── README.md                    # Published summary files and artifact export instructions (Appendix B.1)
│   ├── seed_manifest.json           # Seed assignments (42..46, 42..56, 42..44) and exported confusion-matrix layout
│   ├── table1_table6_placements.json# Published placement results (Tables 1, 5, and 6)
│   ├── table7_rq2_summary.json      # Table 7 (with validation priors), Table 8a point errors, full 8-row Table 9, and redundancy comparison
│   ├── table8_reliability_equivalence.json # Published Table 8a decision errors and Table 8b 90% TOST equivalence intervals
│   ├── table10_kpath_summary.json   # Table 10 per-pathway results for frozen and unfrozen encoders (plus Tables 2, 3, 12, 13 replays)
│   ├── table11_check_28_settings.json# Table 11a/b: 28 check settings (18 accepted, 10 rejected) & offset sources beyond the probe
│   └── table12_table16_designs.json # Table 12 validation-locked totals, Table 13 bands, Table 14 final designs, Table 15 joint pairs, Table 16 dialogue acts
├── scripts/
│   ├── paper_figures/               # Standalone scripts rendering exact paper Figures 3–8
│   ├── train.py                     # Unified training, validation selection, fixed-weight ablation, and --eval-valid CLI
│   ├── evaluate.py                  # Bootstrap CIs, TOST/NI, structural-check, redundancy-compare, val-frozen-protocol
│   ├── extract_features.py          # RoBERTa, Chinese RoBERTa, EmoBERTa, WavLM-Large, and CLIP ViT-L/14 pipelines (Appendix B.1)
│   ├── train_omni.py                # Qwen2.5-Omni-7B frozen 8-expert/matched dense heads, LoRA config, and greedy generative scoring
│   ├── run_experiments.py           # Experiment matrix runner (rq1, rq2, source, fourpath, fourpath_unfrozen, sixpath, new_corpora, rq3, sessions)
│   ├── prepare_m3ed.py              # M3ED timestamp alignment (±0.10 s, 1 fps) and 38/7/11 series-disjoint splits
│   ├── plot_figures.py              # Generates Figures 3–8 (relnec, recovery, calibration_all, dynseeds, placement_extra, controls)
│   ├── run_iemocap.sh               # 5-seed IEMOCAP S5 runner (TAMED GATE)
│   ├── run_meld.sh                  # 5-seed MELD-F runner (TAMED GATE)
│   └── run_m3ed.sh                  # 5-seed M3ED runner (TAMED GATE)
├── src/
│   ├── __init__.py
│   ├── data.py                      # IEMOCAP, MELD (MELD-F/C/P), M3ED, DailyDialog, EmoryNLP loaders & speaker permutation
│   ├── models.py                    # TAMEDModel (K=2/4/6), SingleStreamMoE, UnfrozenTextEncoder, fusion & losses (Eqs. 1-5, 11-14)
│   ├── metrics.py                   # Estimands, four accounts, two-part check, failure-inclusive budget, redundancy & reliability bootstrap
│   └── diagnostics.py               # Executable graph structural check, parameter/latency/memory profiling, and stability bound (Appendix A.2)
├── supplement/
│   ├── README.md                    # Per-dialogue confusion matrix and subset count export guide (Appendix B.1)
│   ├── schema_confusion_matrix.json # Per-dialogue, per-seed confusion matrix schema
│   └── schema_subset_counts.json    # Subset count schema (emotion shifts/stable, speaker switches/same)
├── LICENSE
├── README.md
└── requirements.txt
```

## Data Preparation

Prepare dataset feature pickles following [`data/README.md`](data/README.md). Default feature dimensions and training settings are loaded from [`configs/datasets.json`](configs/datasets.json) (Table 4):

| Dataset | Classes | Speakers | Split (Train / Valid / Test Dialogues) | Batch Size | Epochs | LR | $\kappa$ | Class Weights |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| IEMOCAP (S5) | 6 | 2 | 108 / 12 / 31 | 16 | 150 | $10^{-4}$ | 1.0 | Inverse freq. |
| MELD (`MELD-F`) | 7 | 9 | 1,039 / 114 / 280 | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| MELD (`MELD-C`) | 7 | 9 | 1,038 / 114 / 280 | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| MELD (`MELD-P`) | 7 | 9 | 1,037 / 115 / 280 | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| M3ED (Chinese) | 7 | 9 | 685 / 126 / 179 (38 / 7 / 11 series) | 8 | 60 | $2 \times 10^{-5}$ | 4.0 | None |
| DailyDialog | 7 | 2 | Official splits (text-only) | 16 | 50 | $10^{-4}$ | 1.0 | None |
| EmoryNLP | 7 | 9 | Official splits (text-only) | 8 | 50 | $2 \times 10^{-5}$ | 1.0 | None |

The downstream models use Adam (`weight_decay=1e-5`), `dropout=0.5`, $d = 128$ ($d = 256$ single-stream), 8 stage-1 heads, 1 stage-2 head, $N = 8$ experts, seeds `42..46` (15-seed equivalence checks use `42..56`), and validation W-F1 checkpoint selection. Pass each run the English RoBERTa features fine-tuned for its fold and seed via `--text-features` (Appendix B.1). M3ED uses frozen Chinese RoBERTa-wwm-ext features.

To assemble M3ED from aligned utterance features:

```bash
python scripts/prepare_m3ed.py \
  --metadata path/to/m3ed_metadata.json \
  --series-split-json path/to/paper_series_splits.json \
  --text-dir path/to/chinese_roberta \
  --audio-dir path/to/wavlm \
  --visual-dir path/to/clip \
  --out data/m3ed_multimodal_features.pkl
```

## Training and Ablation

Run 5-seed TAMED (`gate` placement, WavLM + CLIP default):

```bash
TEXT_FEATURES_TEMPLATE='path/to/iemocap_s{seed}.pt' bash scripts/run_iemocap.sh
TEXT_FEATURES_TEMPLATE='path/to/meld_s{seed}.pt' bash scripts/run_meld.sh
bash scripts/run_m3ed.sh
```

Or invoke `scripts/train.py` directly:

```bash
# TAMED (GATE) on IEMOCAP S5 with WavLM + CLIP features
python scripts/train.py \
  --dataset IEMOCAP --feature-set wavlm_clip \
  --text-features path/to/roberta_s42.pt \
  --placement gate --bias-mode both --seed 42 \
  --save-ckpt --save-dialogues --output-dir results/iemocap

# Dynamic JOINT on MELD-F (default expert conditioning is dynamic)
python scripts/train.py \
  --dataset MELD --meld-split MELD-F --feature-set wavlm_clip \
  --text-features path/to/meld_roberta_s42.pt \
  --placement joint --bias-mode both --seed 42 \
  --save-ckpt --save-dialogues --output-dir results/meld

# Fixed-weight bias removal (F_01: router bias set to r=0 at inference)
python scripts/train.py \
  --dataset MELD --meld-split MELD-F --feature-set wavlm_clip \
  --text-features path/to/meld_roberta_s42.pt \
  --placement joint --bias-mode both --seed 42 \
  --load-ckpt results/meld/MELD_tamed_joint_dynamic_both_s42.pt --eval-only \
  --eval-router-summary zero --eval-expert-summary phi \
  --save-dialogues --run-name meld_F01_s42 --output-dir results/meld

# Sparse top-2 MoE (single stream, d=256, 8 standard FFN experts, CE + L_bal)
python scripts/train.py \
  --dataset IEMOCAP --feature-set wavlm_clip \
  --backbone single_multimodal --hidden-dim 256 --num-experts 8 --top-k 2 \
  --placement gate --bias-mode both --seed 42 --save-dialogues

# Six-pathway intact model on MELD-F (Table 10, K=6)
python scripts/train.py \
  --dataset MELD --meld-split MELD-F --feature-set wavlm_clip \
  --placement joint --bias-mode both \
  --stage1-bias --stage1-text-summary phi --stage1-av-summary phi \
  --fusion-bias-mode phi --fusion-summary phi \
  --branch-gate-bias-mode phi --branch-gate-summary phi \
  --seed 42 --save-ckpt --save-dialogues
```

Each run writes `<run_name>.json` and, when `--save-dialogues` is set, per-dialogue predictions `<run_name>_dialogues.pk` for bootstrap evaluation.

## Evaluation and Figures

All statistical analyses, calibration checks, and figure generators are exposed through `scripts/evaluate.py` and `scripts/plot_figures.py`:

```bash
# Paired & crossed 95% CIs (10,000 draws), Bonferroni (m=4), NI (0.15), and TOST (±0.10)
python scripts/evaluate.py compare \
  --arm-a results/gate_s42_dialogues.pk ... results/gate_s46_dialogues.pk \
  --arm-b results/joint_s42_dialogues.pk ... results/joint_s46_dialogues.pk \
  --draws 10000 --bonferroni-m 4 --ni-margin 0.15

# Multi-arm linear contrast (R, E, Delta_int, Omega, or Rec(a) - Rec(ab))
python scripts/evaluate.py compare-contrast \
  --arms-json arms.json --weights-json weights.json --draws 10000 --tost-margin 0.10

# Recovery accounts, Table 9 offset comparison, K=4 / K=6 calibration (Table 10), Table 12-13 replays, and ranking pairs
python scripts/evaluate.py recovery-accounts \
  --input-json results/table7_rq2_summary.json \
  --kpath-json results/table10_kpath_summary.json --threshold 0.15

# Table 8a reliability via 10,000 crossed bootstrap draws (accepts *_dialogues.pk or confusion_matrices.json;
# reports both fixed full-sample reference and paired per-draw retrained reference rates)
python scripts/evaluate.py reliability \
  --dialogue-arms-json rq2_dialogue_arms.json --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Equal-budget redundancy comparison: O_F vs. O_hat_all vs. O_hat_probe (paired & crossed CIs)
python scripts/evaluate.py redundancy-compare \
  --dialogue-arms-json rq2_dialogue_arms.json --draws 10000

# Executable pre-training computational-graph structural check (Section 4.4 & Table 11a)
python scripts/evaluate.py structural-check \
  --dataset IEMOCAP --placement joint --expert-cond dynamic --removal-kind whole

# Validation-split probe selection & accept/reject with frozen test-split evaluation
python scripts/evaluate.py val-frozen-protocol --input-json val_test_split_protocol.json

# Table 11a/b two-part calibration check (28 settings), offset-source comparison, and failure-inclusive K>=4 budget
python scripts/evaluate.py protocol-check --input-json results/table11_check_28_settings.json

# Subset contrasts (emotion shifts vs. stable; speaker switches vs. same) + class-matched CIs (Appendix C.3)
python scripts/evaluate.py subsets --arms-json arms.json --weights-json weights.json

# Leave out each held-out dialogue in turn and recompute R (Appendix B.2)
python scripts/evaluate.py loo --arms-json placement_dialogue_arms.json --weights-json router_contrast.json

# Single-seed vs. 5-seed control calibration error (Appendix D.2)
python scripts/evaluate.py single-seed --input-json rq2_per_seed.json

# Parameter count, latency, and peak memory (Appendix C.3)
python scripts/evaluate.py profile --dataset IEMOCAP --feature-set cached --variant tamed

# Qwen2.5-Omni-7B matched dense vs. 8-expert head budget and greedy generative scoring
python scripts/train_omni.py head-summary --d-in 3584 --hidden-dim 256 --n-classes 6
python scripts/train_omni.py score-generative --predictions-json omni_preds.json

# Generate Figures 3–5 (and optionally Figs. 6–8 with --seeds-json, --fig7-json, --fig8-json)
python scripts/plot_figures.py --published --out-dir results/figures
```

## Reproducing Paper Experiments

Use `scripts/run_experiments.py` to preview (`--dry-run`) or train the TAMED experiment matrices. The prior-system comparisons in Table 5 use their respective external implementations.

| Suite (`--suite`) | Paper Coverage |
| --- | --- |
| `rq1` | Tables 1 & 6, Figs. 6–8: dynamic/additive placements, sparse top-2 MoE, context-free experts, `--sg-balance`, speaker permutation, normalization policies, frozen attention, one-pass baseline |
| `rq2` | Tables 7–9, Figs. 3–5: dynamic `joint` intact (`T11`), fixed-weight bias & whole-summary ablations, retrained counterparts, and sparse top-2 MoE bias removal (add `--fifteen-seeds` for 15-seed checks) |
| `source` | Tables 7, 9 & 11, Appendix D.1: frozen attention, separate second-stage attention, orthogonal placebo perturbation, additive whole-summary removal, additive context-free whole-summary removal, and unfrozen RoBERTa text encoder |
| `fourpath` | Tables 2, 3, 10–15: $K = 4$ bias pathways (router, experts, first-stage cross-modal attention, view fusion) |
| `fourpath_unfrozen` | Tables 2, 3, 10–14: $K = 4$ bias pathways with `--unfreeze-text-encoder` on MELD-F and IEMOCAP S5 |
| `sixpath` | Tables 3, 10–15: $K = 6$ bias pathways on MELD-F (router, experts, first-stage text only, first-stage audio/video, view fusion, branch gates) |
| `new_corpora` | Tables 7, 9 & 11, Appendix D.2: DailyDialog and EmoryNLP two-pathway bias removal set in advance |
| `dialogue_acts` | Tables 11 & 16, Appendix D.4: DailyDialog four-class dialogue-act prediction with a dense four-layer Transformer |
| `rq3` | Table 5, Figs. 7–8, Appendix C.2–C.3: head controls (`plain_moe`, `plain_moe_sup`, `dense_single`, `dense_two_path`), component ablations, expert count sweep ($N \in \{4, 8, 16, 32\}$), single-stream backbones, 6 conditioning alternatives, MELD-C learning-rate grid, M3ED AffectDenseFace |
| `sessions` | Appendix C.1: 5-fold IEMOCAP held-out session rotation (Sessions 1–5) |

Examples:

```bash
python scripts/run_experiments.py --suite rq1 --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite rq2 --dataset IEMOCAP --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite source --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite fourpath --dataset IEMOCAP --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite sixpath --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite new_corpora --dry-run
```

Pass `--text-features-template` for per-fold and per-seed snapshots. `--data-path-template`, `--audio-features-template`, and `--visual-features-template` accept the same `{dataset}`, `{feature_set}`, `{meld_split}`, `{session}`, and `{seed}` fields. MELD defaults to `MELD-F` for WavLM/CLIP and `MELD-P` for cached features. The `rq3` suite accepts `--emoberta-features-template` for the EmoBERTa control.

```bash
python scripts/run_experiments.py --suite fourpath --dataset MELD \
  --protocol valid --text-features-template 'features/{dataset}/{meld_split}/roberta_s{seed}.pt' \
  --output-dir results/meld_fourpath
```

For the leave-one-out check of $R$, use `{"J_phi": 1, "J_zero": -1, "I_phi": -1, "I_zero": 1}` as `router_contrast.json` and use the same arm names in the file mapping arms to dialogue records. For M3ED, pass `--group-json` with the dialogue-to-series mapping from preprocessing to leave out one entire test series at a time.

`--protocol valid` fixes the probe, check, borderline retrainings, and `keep` decisions on validation scores. Algorithm 1 visits paths in ascending order of single cost and stops at the first candidate that reaches the tolerance. Accepted settings estimate joint costs with fixed-weight ablations and the offset. Rejected settings retrain without the candidate set when its single costs sum to less than the tolerance. The runner fits the selected `final_design`, reusing any matching trained model, and reports Table 14's training stages. Add `--evaluate-test` to evaluate only that design after writing the validation report. `--protocol test` replays the retrospective test-score comparisons.

`--protocol-strategy prior-offset` checks the most damaging removal against an existing corpus prior and uses that prior to calibrate costs after acceptance. `--protocol-strategy drop-lowest-ranked` selects the pathway with the smallest reliance and trains only the final model after selection. The default full protocol uses a fresh control after the probe clears the prior screen. Use `--tolerance` to change the design threshold and move the borderline band with it.

The `fourpath`, `fourpath_unfrozen`, and `sixpath` suites use the paper's $K=2$ validation-set corpus priors $\eta_0^{\text{val}}$ of `0.17` (MELD), `0.24` (IEMOCAP), and `0.27` (M3ED) (Table 7 caption). For a new setting, use `--probe-first-offset` if a prior for the same removal is available, or `--no-corpus-prior` to compare the probe directly with the control. The fixed-offset comparison in Tables 3 and 12 uses `0.20`. The probe-first protocol uses `90` runs for pathway decisions versus `130` for full retraining. With final designs on test scores (Table 14), the totals are `105` versus `140` runs (`24.98` vs. `27.75` GPU-hours, `-10.0%`; `65` vs. `100` runs and `5.18` vs. `7.95` GPU-hours, `-34.8%`, on frozen encoders; `-24%` on frozen encoders locked on validation data, `70` vs. `90` runs and `5.50` vs. `7.25` GPU-hours). Full retraining and the protocol select the same six designs: dropping nothing on M3ED, two pathways (`experts` and `first_stage_av`) on MELD-F at $K=6$, and `experts` alone in the other four models (stepwise design-only search finds the same six designs in `60` runs / `13.05` GPU-hours).

Run `scripts/evaluate.py design-summary` to replay the validation decisions, borderline-band sweep, and final designs in Tables 3 and 12–16 using the supplied aggregate scores. `recovery-accounts --kpath-json results/table10_kpath_summary.json` replays the strategies in Table 12, the borderline-band sweep in Table 13, and the single-pathway tolerance sweep from `0.05` to `0.25`. The full `fourpath` and `sixpath` suites accept `--joint-pairs` for the paired removals in Table 15. Run the full matrix with `--eval-valid` and pass matching per-seed score JSONs to `scripts/evaluate.py val-frozen-protocol` to compare validation choices with held-out retraining.

For the Appendix D.1 speaker readout, add `--speaker-probe` to `train.py --eval-only --load-ckpt ...` with the intact joint model's data and architecture flags. The diagnostic fits a linear classifier on training dialogues for each of the three summaries and reports accuracy on held-out dialogues. It concatenates branch summaries before fitting.

### Qwen2.5-Omni-7B

Use a Transformers release with `Qwen2_5OmniThinkerForConditionalGeneration`, plus `qwen-omni-utils` and the media decoding dependencies. LoRA also requires PEFT. A manifest contains `label_names` and `dialogues`. Each dialogue contains `dialogue_id`, `split`, and an ordered `utterances` list. Each utterance contains `text`, `speaker`, integer `label`, and paths `audio` and `video` to its media clips. The frozen head accepts an exported Thinker feature map with the same dialogue IDs and turn order. Supply the frozen head's epochs, batch size, and learning rate explicitly. Its experts use the single-stream width by default. Set `--expert-width` to load a checkpoint trained with a different width.

```bash
python scripts/train_omni.py extract --manifest-json omni.json --out omni_features.pt
python scripts/train_omni.py lora --manifest-json omni.json --n-speakers 2 \
  --placement input --seed 42 --out omni_input_s42.pt
python scripts/train_omni.py lora --manifest-json omni.json --n-speakers 2 \
  --generative --seed 42 --out omni_gen_s42.pt
python scripts/train_omni.py generate --manifest-json omni.json --adapter omni_gen_s42.pt --out omni_preds.json
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

The nine-branch cross-modal attention backbone and gated view fusion build upon [SDT](https://github.com/butterfliesss/SDT) (Ma et al., 2024). We thank the creators of the IEMOCAP, MELD, M3ED, DailyDialog, and EmoryNLP corpora, as well as the open-source teams behind PyTorch, RoBERTa, Chinese RoBERTa-wwm-ext, WavLM, and CLIP.
