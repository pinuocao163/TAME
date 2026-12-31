# When Ablation Misleads: Reliance, Necessity, and Shared Recovery in a Multimodal Mixture of Experts

Official companion implementation for *"When Ablation Misleads: Reliance, Necessity, and Shared Recovery in a Multimodal Mixture of Experts"*.

## Overview

Ablating a component of a trained model measures **reliance** (how much fixed weights depend on it), whereas architectural design depends on **necessity** (how much performance degrades after retraining without it). We study this gap through **recovery** ($\mathrm{Rec}(S) = T_S - F_S = \mathrm{Rel}(S) - \mathrm{Nec}(S)$) on context pathways in a multimodal Mixture of Experts (MoE) for emotion recognition in conversations (ERC), and on plain and pretrained Transformers on three additional tasks.

This repository implements:

- **TAMED** (*Topology-Aware Mixture of Experts for Dialogue*, Section 3 & Appendix A.1) and controlled alternatives: dynamic and additive expert conditioning, six alternative conditioning mechanisms (Appendix C.2), matched-budget single-path and two-path dense FFNs, plain MoE heads, single-stream backbones, and an independent **sparse top-2 MoE** over eight feed-forward experts.
- **Controlled Context Placement (RQ1, Tables 1, 7, 8 & 9)**: separating router access ($R = G(\text{JOINT}) - G(\text{INPUT})$) from expert removal ($E = G(\text{GATE}) - G(\text{JOINT})$), along with speaker permutation, stop-gradient load balancing (`--sg-balance`), normalization policies, frozen attention, and context-free experts reading single utterances ($U_i^q$ or same-turn $j=i$ masked attention).
- **Reliance vs. Necessity, Shared Recovery & Calibrated Ablation (RQ2 & RQ3, Tables 2–5 & 10–22, Figs. 3–6)**:
  - Fixed-weight ablation ($F_S$) vs. retrained evaluation ($T_S$) for bias removal ($h_\Phi \to h_0$) and whole-summary removal ($h = 0$).
  - Four accounts of recovery (**Takeover**, **Additive**, **Proportional**, **Shared**), redundancy $O = \mathrm{Nec}(ab) - \mathrm{Nec}(a) - \mathrm{Nec}(b)$ vs. $O_F$, ratio $\gamma = \mathrm{Rec}(ab)/[\mathrm{Rec}(a) + \mathrm{Rec}(b)]$, fixed-offset transfer ($0.20$), single-control calibration ($\hat{\eta} = \mathrm{Rec}(S_{\text{all}})$), and control+probe pooled offset comparison (Tables 10, 11 & 15b, Fig. 6).
  - Source and saturation controls: frozen or separate second-stage attention, layer-wise unfreezing of top `0 / 1 / 2 / 4 / 8 / 24` RoBERTa-Large layers on MELD-F ($K=4$; Table 13), orthogonal placebo perturbations at `0.5x / 1x / 2x` scale (`--placebo-scale`), pathway dropout during training (`--pathway-dropout`), and `50% / 150%` retraining budgets (`--epoch-scale`, Appendix A.4 & Table 10). Plain and pretrained Transformers outside ERC cover DailyDialog dialogue acts ($K=4$ attention biases), PubMed RCT 20k sentence roles ($K=4$ residual context routes, skip connections, attention heads, unmodified RoBERTa-Large neighboring-sentence input masking, and unmodified decoder-only Qwen2.5-1.5B four 7-layer attention groups `L1-7`..`L22-28`), and CoNLL-2003 NER ($K=8$ residual context routes on frozen RoBERTa-Large; Tables 4 & 20).
  - **Calibrated ablation protocol (Section 4.4 & Algorithm 1)**: checks two structural conditions before training (nothing beyond scalars falls idle; pathways reading a summary share one module; Table 14), retrains the largest-damage pathway $k^*$ (probe) and the all-off control $S_{\text{all}}$, and accepts if the probe gap $\Gamma = |\mathrm{Rec}(k^*) - \hat{\eta}| \le 0.08$. Borderline pathways within $w_k = \max(0.05, \hat{s}_k)$ of $\tau = 0.15$ (where $\hat{s}_k$ is the paired bootstrap standard error) and the final design are always retrained. Optional corpus priors $\eta_0^{\text{val}}$ (`0.17` MELD, `0.24` IEMOCAP S5, `0.27` M3ED; Table 10 caption) can reject at the probe before training the control (`--use-corpus-prior`; used in Tables 5, 17, and 18).
  - Locked on validation data across the five frozen-encoder ERC models ($K \ge 4$, 22 pathways, no priors; Table 3), the full protocol agrees with full retraining on `22/22` validation labels (`12/12` calibrated, mean unretrained cost error `0.014` vs. `0.025` for `split, mean recovery`) and `21/22` test labels in `75` runs / `5.28` GPU-hours (vs. `110` runs / `8.35` GPU-hours). Across all seven ERC models with corpus priors (30 pathways; Table 17), it matches validation-locked full retraining on `30/30` validation and `28/30` test labels in `110` vs. `150` runs.
- **Encoders, Language Models & Statistical Inference (Appendix B.1–B.2, C & D)**:
  - Feature extraction from frozen Chinese RoBERTa-wwm-ext, WavLM-Large, and CLIP ViT-L/14, or from fine-tuned RoBERTa-Large and EmoBERTa (`scripts/extract_features.py`). The Qwen2.5-Omni-7B entry point supports Thinker feature extraction, frozen heads, and LoRA adaptation of `Q, K, V, O` (`scripts/train_omni.py`).
  - Paired and crossed whole-dialogue/seed bootstrap CIs (10,000 draws) accepting either `*_dialogues.pk` files or exported `confusion_matrices.json` directly (drawing from the union of per-seed validation dialogue IDs when validation splits differ across seeds, as on IEMOCAP S5 and MELD-P, and drawing whole sentences with BIO entity-level F1 on CoNLL-2003; Appendix B.2), Bonferroni correction ($m = 4$, 98.75% CIs), non-inferiority testing ($\tau = 0.15$), TOST equivalence testing ($\pm 0.10$ at 90% CI; Tables 11b & 16), Table 11a reliability and keep/drop decision error, Table 5 protocol resampling (with adaptive band and gray-zone 5$\to$15-seed upgrade), and subset contrasts with class-proportion-matched reweighted confusion matrices (Appendix C.3).

The probe tolerance (`0.08`) and smallest borderline band (`0.05`) were fixed on the validation scores of the seven core bias settings and held unchanged across all 35 independent screening settings in Table 15a (22 accepted and 13 rejected; Table 13's four intermediate unfreezing depths are a single-model boundary sweep and are not double-counted). Run `python scripts/verify_published.py` and `python scripts/replay_baselines.py` to audit all point summaries, cross-table consistency, validation-locked decisions (Tables 3 & 17), final designs (Table 18), label risks (Appendix D.3), stress tests (Table 21), 21-threshold sweeps (Table 22), Proposition 2(iii) excess bounds ($\nu=0.03$), and live PyTorch structural checks (Table 14) without GPU training. Recomputing the published dialogue-level confidence intervals, equivalence tests, and 10,000-draw resampling rates requires raw dialogue-level predictions from training runs. See [published results & provenance](results/README.md) and [artifact availability and export](supplement/README.md).

## Methodology Summary

1. **Utterance States and Dialogue Summary (Section 3.1)**: Modality projections with sinusoidal positions and local speaker embeddings form $U^m \in \mathbb{R}^{L \times d}$ ($m \in \{T, A, V\}$, $d = 128$; $d = 256$ single-stream). Nine directed 8-head attention branches compute utterance states $X^{p \to q} = U^q + \mathrm{Drop}(\mathrm{MHA}(U^q, U^p, U^p))$ (Eq. 1). A single-head second-stage attention layer builds summary $h_r = (A_r V)_i$ with relational bias $\Phi_{ij} = w_s \mathbf{1}[s_i = s_j] - w_t |i - j|$ ($w_s, w_t > 0$, softplus-parameterized, initialized at $1.0$ and $0.1$; $r = 0$ removes the bias while keeping content attention; Eqs. 2–3).
2. **Mixture of Experts and Placements (Section 3.2)**: A router $g(u) = \mathrm{softmax}(u W_g + b_g)$ weights $N = 8$ experts (four bottleneck experts $\mathcal{B}$ passing through a Gaussian bottleneck and four direct experts $\mathcal{D}$; Eq. 11) across three placements (Eq. 4): `input` (experts read $h$), `joint` (router and experts read $h$), and `gate` (router only reads $h$). By default, `input` and `joint` use dynamic experts reading $x + \sigma([x, h] U_d + b_d) \odot h$ (+0.30M params); `--expert-cond additive` keeps all placements at identical size.
3. **Calibrated Ablation (Section 4.4 & Algorithm 1)**: Check that no weight matrix falls idle and that pathways reading a summary share its module (Table 14). Retrain the largest-damage pathway $k^*$ (probe) and without all $K$ pathways (control, $\hat{\eta} = \mathrm{Rec}(S_{\text{all}})$). If $|\mathrm{Rec}(k^*) - \hat{\eta}| \le 0.08$, estimate $\widehat{\mathrm{Nec}}(S) = \mathrm{Rel}(S) - \hat{\eta}$ (Eq. 10), retrain only borderline pathways within $w_k = \max(0.05, \hat{s}_k)$ of $\tau = 0.15$, greedily build the dropped set $D$ while joint cost stays below $\tau$, and always retrain and confirm the final design.

## Environment and Dependencies

- Python 3.9+
- PyTorch 2.1+ (CUDA recommended for multi-seed training)

Install core dependencies:

```bash
pip install -r requirements.txt
```

If running the unfrozen RoBERTa text-encoder controls (`--unfreeze-text-encoder`, Tables 2, 10, 12, 13, 15, 17, 18) or pretrained PubMed RCT scripts (`scripts/train_pretrained_pubmed.py`, Table 4), also install `transformers>=4.35.0`.

## Project Structure

```text
.
├── configs/
│   ├── datasets.json                # Splits, feature dimensions, seeds, hyperparameters, and calibration defaults (Table 6 & App. D.4)
│   └── encoders.json                # Encoder extraction and fine-tuning specs (Appendix B.1)
├── data/
│   └── README.md                    # Corpus acquisition, pickle schemas, and alignment notes
├── results/
│   ├── README.md                    # Published summary files, verification boundary, and provenance notes
│   ├── seed_manifest.json           # Seed assignments (42..46, 42..56, 42..44) and exported confusion-matrix layout
│   ├── table1_table6_placements.json# Published placement & interaction results (Tables 1, 7, 8, and 9)
│   ├── table7_rq2_summary.json      # Table 10 (all 2-pathway settings incl. pooled & placebo, validation priors), Table 11a point errors, Fig. 6 offsets
│   ├── table8_reliability_equivalence.json # Reported Table 11a decision errors and Table 11b 90% TOST equivalence intervals
│   ├── table10_kpath_summary.json   # Table 12a-b relative costs (Rel/Nec) for frozen and unfrozen K>=4 models (plus Tables 2, 3, 17 replays)
│   ├── table11_check_28_settings.json# Table 15a (all 35 independent screening settings) & Table 15b (offset sources beyond the probe on ERC & dialogue acts)
│   ├── table12_table18_designs.json # Table 3, Table 12c validation costs & P(Nec>=0.15), Table 13 unfreezing, Tables 5 & 16-22 summaries
│   └── figures/                     # Published data figures: Figures 3-6 (relnec_large, recovery_large, calibration_costs, offsets_heatmap)
├── scripts/
│   ├── verify_published.py          # One-command audit of all Tables 1-22 summaries, cross-table checks, live PyTorch structural checks (Table 14), and synthetic bootstrap self-test
│   ├── paper_figures/               # Standalone scripts rendering paper Figures 3-6
│   ├── train.py                     # Unified training, validation selection, fixed-weight ablation, skip/head pathways, placebo_scale, pathway_dropout, --eval-train-ce
│   ├── train_pretrained_pubmed.py   # Unmodified RoBERTa-Large input masking and decoder-only Qwen2.5-1.5B layer-group context masking on PubMed RCT (Table 4 & App. D.4-D.5)
│   ├── evaluate.py                  # Bootstrap CIs, TOST/NI, structural-check (bias/whole/residual/skip/head), val-frozen-protocol, protocol-bootstrap, design-summary
│   ├── extract_features.py          # RoBERTa, Chinese RoBERTa, EmoBERTa, WavLM-Large, CLIP ViT-L/14, and CoNLL-2003 feature pipelines (Appendix B.1 & D.4)
│   ├── train_omni.py                # Qwen2.5-Omni-7B Thinker extraction, frozen 8-expert/matched dense heads, and LoRA (Appendix B.1 & C.3)
│   ├── run_experiments.py           # Experiment matrix & Algorithm 1 protocol runner (rq1, rq2, source, saturation, fourpath, fourpath_unfrozen, sixpath, new_corpora, dialogue_acts, pubmed_*, conll2003, rq3, sessions)
│   ├── prepare_m3ed.py              # M3ED timestamp alignment (±0.10 s, 1 fps) and 38/7/11 series-disjoint splits
│   ├── replay_baselines.py          # Replays of Tables 3, 17 & 22, 35-setting tolerance sweep, App. D.3 label risks, Table 21 stress test, Prop. 2(iii), Table 18 costs, variance shares, pooled CIs, App. A.4 additive check (no training)
│   ├── plot_figures.py              # Generates paper Figures 3-6 (from published sources or fresh run JSONs)
│   ├── run_iemocap.sh               # 5-seed IEMOCAP S5 runner (TAMED GATE)
│   ├── run_meld.sh                  # 5-seed MELD-F runner (TAMED GATE)
│   └── run_m3ed.sh                  # 5-seed M3ED runner (TAMED GATE)
├── src/
│   ├── __init__.py
│   ├── data.py                      # IEMOCAP, MELD (MELD-F/C/P), M3ED, DailyDialog, EmoryNLP, PubMed RCT, CoNLL-2003 loaders & speaker permutation
│   ├── models.py                    # TAMEDModel (K=2/4/6), SingleStreamMoE, DialogueActTransformer, UnfrozenTextEncoder, fusion & losses (Eqs. 1-5, 11-14)
│   ├── metrics.py                   # Estimands, four accounts, two-part check, failure-inclusive budget, redundancy & reliability bootstrap
│   └── diagnostics.py               # Executable graph structural check (Table 14), parameter/latency/memory profiling, and fixed-weight perturbation check
├── supplement/
│   ├── README.md                    # Per-dialogue confusion matrix and subset count export guide (Appendix B.2)
│   ├── schema_confusion_matrix.json # Per-dialogue, per-seed confusion matrix schema
│   └── schema_subset_counts.json    # Subset count schema (emotion shifts/stable, speaker switches/same)
├── LICENSE
├── README.md
└── requirements.txt
```

## Data Preparation

Prepare dataset feature pickles following [`data/README.md`](data/README.md). Default feature dimensions and training settings are loaded from [`configs/datasets.json`](configs/datasets.json) (Table 6 & Appendix D.4):

| Dataset | Classes | Speakers | Split (Train / Valid / Test) | Batch Size | Epochs | LR | $\kappa$ | Class Weights |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| IEMOCAP (S5) | 6 | 2 | 108 / 12 / 31 dialogues | 16 | 150 | $10^{-4}$ | 1.0 | Inverse freq. |
| MELD (`MELD-F`) | 7 | 9 | 1,039 / 114 / 280 dialogues | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| MELD (`MELD-C`) | 7 | 9 | 1,038 / 114 / 280 dialogues | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| MELD (`MELD-P`) | 7 | 9 | 1,037 / 115 / 280 dialogues | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| M3ED (Chinese) | 7 | 9 | 685 / 126 / 179 (38 / 7 / 11 series) | 8 | 60 | $2 \times 10^{-5}$ | 4.0 | None |
| DailyDialog (ERC) | 7 | 2 | Official splits (text-only) | 16 | 50 | $10^{-4}$ | 1.0 | None |
| EmoryNLP (ERC) | 7 | 9 | Official splits (text-only) | 8 | 50 | $2 \times 10^{-5}$ | 1.0 | None |
| DailyDialog (Acts) | 4 | 2 | Official splits (4-layer Transformer) | 16 | 50 | $10^{-4}$ | – | None |
| PubMed RCT 20k | 5 | – | Official splits (4-layer Transformer) | 32 | 40 | $10^{-4}$ | – | None |
| CoNLL-2003 (NER) | 9 | – | Official splits (8-layer Transformer) | 32 | 35 | $3 \times 10^{-4}$ (AdamW) | – | None |

ERC models use Adam (`weight_decay=1e-5`), `dropout=0.5`, $d = 128$ ($d = 256$ single-stream), 8 stage-1 heads, 1 stage-2 head, $N = 8$ experts, seeds `42..46` (15-seed checks use `42..56`), and validation W-F1 checkpoint selection. Pass each run the English RoBERTa features fine-tuned for its fold and seed via `--text-features` (Appendix B.1). M3ED uses frozen Chinese RoBERTa-wwm-ext features.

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

# Six-pathway intact model on MELD-F (Table 12, K=6)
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

All statistical analyses, calibration checks, and figure generators are exposed through `scripts/evaluate.py`, `scripts/replay_baselines.py`, `scripts/verify_published.py`, and `scripts/plot_figures.py`:

```bash
# Paired & crossed 95% CIs (10,000 draws), Bonferroni (m=4), NI (0.15), and TOST (±0.10)
python scripts/evaluate.py compare \
  --arm-a results/gate_s42_dialogues.pk ... results/gate_s46_dialogues.pk \
  --arm-b results/joint_s42_dialogues.pk ... results/joint_s46_dialogues.pk \
  --draws 10000 --bonferroni-m 4 --ni-margin 0.15

# Multi-arm linear contrast (R, E, Delta_int, or Rec(a) - Rec(ab))
python scripts/evaluate.py compare-contrast \
  --arms-json arms.json --weights-json weights.json --draws 10000 --tost-margin 0.10

# Recovery accounts, Fig. 6 offset comparison, K=4 / K=6 calibration (Table 12), Table 17 & App. D.3 replays, and ranking pairs
python scripts/evaluate.py recovery-accounts \
  --input-json results/table7_rq2_summary.json \
  --kpath-json results/table10_kpath_summary.json --threshold 0.15

# Table 11a reliability via 10,000 crossed bootstrap draws (accepts *_dialogues.pk or confusion_matrices.json)
python scripts/evaluate.py reliability \
  --dialogue-arms-json rq2_dialogue_arms.json --draws 10000 --threshold 0.15 --fixed-offset 0.20

# Executable pre-training computational-graph structural check (Section 4.4 & Table 14)
python scripts/evaluate.py structural-check \
  --dataset IEMOCAP --placement joint --expert-cond dynamic --removal-kind whole
python scripts/evaluate.py structural-check \
  --dataset PubMedRCT --backbone dialogue_act_transformer --removal-kind skip
python scripts/evaluate.py structural-check \
  --dataset PubMedRCT --backbone dialogue_act_transformer --removal-kind head

# Validation-split probe selection & accept/reject with frozen test-split evaluation
python scripts/evaluate.py val-frozen-protocol --input-json val_test_split_protocol.json

# Table 15a (all 35 settings + tolerance sweep 0.06/0.07/0.08/0.10) & Table 15b (offset sources on ERC & dialogue acts)
python scripts/evaluate.py protocol-check --input-json results/table11_check_28_settings.json

# Subset contrasts (emotion shifts vs. stable; speaker switches vs. same) + class-matched CIs (Appendix C.3)
python scripts/evaluate.py subsets --arms-json arms.json --weights-json weights.json

# Single-seed vs. 5-seed control calibration error (Appendix D.2)
python scripts/evaluate.py single-seed --input-json rq2_per_seed.json

# Parameter count, latency, and peak memory
python scripts/evaluate.py profile --dataset IEMOCAP --feature-set cached --variant tamed

# Qwen2.5-Omni-7B matched dense vs. 8-expert head budget (Appendix B.1 & C.3)
python scripts/train_omni.py head-summary --d-in 3584 --hidden-dim 256 --n-classes 6

# Generate published Figures 3-6 (relnec_large, recovery_large, calibration_costs, offsets_heatmap)
python scripts/plot_figures.py --published --out-dir results/figures
```

## Reproducing Paper Experiments

Use `scripts/run_experiments.py` to preview (`--dry-run`) or train the TAMED experiment matrices. The prior-system comparisons in Table 7 use their respective external implementations.

| Suite (`--suite`) | Paper Coverage |
| --- | --- |
| `rq1` | Tables 1, 8 & 9: dynamic/additive placements, sparse top-2 MoE, context-free & same-turn experts, `--sg-balance`, speaker permutation, normalization policies, frozen attention |
| `rq2` | Tables 10–11, Figs. 3–5: dynamic `joint` intact (`T11`), fixed-weight bias & whole-summary ablations, retrained counterparts, and sparse top-2 MoE bias removal (add `--fifteen-seeds` for 15-seed checks) |
| `source` | Tables 10 & 15, Fig. 6, Appendix D.1: frozen attention, separate second-stage attention, orthogonal placebo perturbation (`1x`, `0.5x`, `2x`), additive whole-summary removal, additive context-free whole-summary removal, and unfrozen RoBERTa text encoder |
| `saturation` | Appendix A.4: pathway dropout during training (`--pathway-dropout 0.25`) and `50% / 150%` retraining epoch budgets (`--epoch-scale`) |
| `fourpath` | Tables 2–3, 12 & 15–19: $K = 4$ bias pathways (router, experts, first-stage cross-modal attention, view fusion) |
| `fourpath_unfrozen` | Tables 2–3, 12–13 & 15–18: $K = 4$ bias pathways with `--unfreeze-text-encoder` and `--text-encoder-top-layers 1/2/4/8` on MELD-F and IEMOCAP S5 |
| `sixpath` | Tables 3, 12 & 15–19: $K = 6$ bias pathways on MELD-F (router, experts, first-stage text only, first-stage audio/video, view fusion, branch gates) |
| `new_corpora` | Tables 10 & 15, Fig. 6, Appendix D.2: DailyDialog and EmoryNLP two-pathway bias removal set in advance |
| `dialogue_acts` | Tables 4, 15 & 20, Appendix D.4: DailyDialog four-class dialogue-act prediction with a dense four-layer Transformer |
| `pubmed_rct` | Tables 4, 14–15 & 20: PubMed RCT 20k five-class sentence roles with four independently removable residual context routes (`15` vs. `20` runs) |
| `pubmed_skip` | Tables 4, 14–15: PubMed RCT 20k skip-connection removals (`K=4`, passes structural check) |
| `pubmed_heads` | Tables 4, 14–15: PubMed RCT 20k attention-head removals (`K=4`, rejected by structural check for dropped head matrices) |
| `pubmed_roberta` | Table 4 & Appendix D.5: unmodified RoBERTa-Large (top 2 layers trainable) with neighboring-sentence input masking (`K=4`, `15` vs. `20` runs) |
| `pubmed_qwen` | Table 4 & Appendix D.4: unmodified decoder-only Qwen2.5-1.5B (top 2 layers trainable) cutting preceding-sentence attention in four 7-layer groups (`L1-7`..`L22-28`, `20` vs. `25` runs) |
| `conll2003` | Tables 4, 14–15 & 20: CoNLL-2003 named entity recognition with eight residual routes and entity-level F1 (`20` vs. `45` runs on test scores, `25` vs. `45` on validation) |
| `rq3` | Tables 7 & 9, Appendix C.2–C.3: head controls (`plain_moe`, `plain_moe_sup`, `dense_single`, `dense_two_path`), component ablations, expert count sweep ($N \in \{4, 8, 16, 32\}$), single-stream backbones, 6 conditioning alternatives, M3ED AffectDenseFace |
| `sessions` | Appendix C.1: 5-fold IEMOCAP held-out session rotation (Sessions 1–5) |

Examples:

```bash
python scripts/run_experiments.py --suite rq1 --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite rq2 --dataset IEMOCAP --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite source --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite saturation --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite fourpath --dataset IEMOCAP --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite sixpath --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite new_corpora --dry-run
python scripts/run_experiments.py --suite pubmed_rct --protocol valid --evaluate-test --dry-run
python scripts/run_experiments.py --suite pubmed_skip --dry-run
python scripts/run_experiments.py --suite pubmed_heads --dry-run
python scripts/run_experiments.py --suite pubmed_roberta --manifest-json data/pubmed_rct20k_abstracts.json --protocol valid --dry-run
python scripts/run_experiments.py --suite pubmed_qwen --manifest-json data/pubmed_rct20k_abstracts.json --protocol valid --dry-run
python scripts/run_experiments.py --suite conll2003 --protocol valid --evaluate-test --dry-run
python scripts/run_experiments.py --suite fourpath --dataset IEMOCAP --context-free-experts --dry-run
python scripts/run_experiments.py --suite fourpath_unfrozen --dataset MELD --text-encoder-top-layers 4 --dry-run
```

Pass `--text-features-template` for per-fold and per-seed snapshots. `--data-path-template`, `--audio-features-template`, and `--visual-features-template` accept the same `{dataset}`, `{feature_set}`, `{meld_split}`, `{session}`, and `{seed}` fields. MELD defaults to `MELD-F` for WavLM/CLIP and `MELD-P` for cached features. The `rq3` suite accepts `--emoberta-features-template` for the EmoBERTa control.

```bash
python scripts/run_experiments.py --suite fourpath --dataset MELD \
  --protocol valid --text-features-template 'features/{dataset}/{meld_split}/roberta_s{seed}.pt' \
  --output-dir results/meld_fourpath
```

`--protocol valid` runs Algorithm 1 on validation scores: it fixes the probe, check, borderline retrainings (using the noise-aware band $w_k = \max(0.05, \hat{s}_k)$ by default, or fixed $w = 0.05$ with `--fixed-band`), pathway labels, and final design without touching the test split. Corpus priors are disabled by default (matching Section 4.4, Table 3, and Table 4); pass `--use-corpus-prior` to enable the $K = 2$ validation-set priors (`0.17` MELD, `0.24` IEMOCAP, `0.27` M3ED; Tables 5, 17, and 18) or `--probe-first-offset <val>` for a custom prior. Add `--gray-zone-seeds` for the 5$\to$15-seed gray-zone rule in Table 5 / Appendix D.5, and `--evaluate-test` to score the validation-selected design on test data. Use `--protocol test` for retrospective comparisons.

Use `--protocol-strategy full-retrain` to measure every single-path removal before searching, `--protocol-strategy stepwise-design` for the design-only baseline in Table 18, `--protocol-strategy prior-offset` (with `--use-corpus-prior` or `--probe-first-offset`), or `--protocol-strategy drop-lowest-ranked`. Use `--extra-probes 1`, `2` or `3` to probe the closest calibrated labels outside the final design (Table 21).

For Table 13, use `fourpath` on MELD-F for the frozen row (`0`). Use `fourpath_unfrozen` with `--text-encoder-top-layers 1`, `2`, `4` or `8` for partial unfreezing, or run `fourpath_unfrozen` without `--text-encoder-top-layers` to train all 24 blocks.

Run `python scripts/verify_published.py` to execute the full point-summary, cross-table, live structural-check, and synthetic bootstrap pipeline audit in one command, `python scripts/replay_baselines.py` for all Table 3 / Table 17 / label-risk / stress-test / cost / variance replays, or `python scripts/evaluate.py design-summary` to inspect validation-locked decisions, borderline-band sweeps, and final designs. The full `fourpath` and `sixpath` suites accept `--joint-pairs` for Table 19. Run the full matrix with `--eval-valid` and pass matching per-seed score JSONs to `scripts/evaluate.py val-frozen-protocol` to compare validation choices with held-out retraining. `scripts/evaluate.py protocol-bootstrap` reselects the probe in each of the 10,000 crossed and seed-only draws for Table 5 and Appendix D.5.

For the Appendix D.1 speaker readout, add `--speaker-probe` to `train.py --eval-only --load-ckpt ...` with the intact joint model's data and architecture flags. The diagnostic fits a linear classifier on training dialogues for each of the three summaries ($h_\Phi$, placebo, $h_0$) and reports accuracy on held-out dialogues.

For the 15-seed arm of the resampling in Table 5 / Appendix D.5, run the five-seed matrix first, then extend the same suite and output directory with `--seeds 47 48 49 50 51 52 53 54 55 56 --resampling-probe <pathway>`, using the five-seed full-sample probe.

### Qwen2.5-Omni-7B

Use a Transformers release with `Qwen2_5OmniThinkerForConditionalGeneration`, plus `qwen-omni-utils` and media decoding dependencies. LoRA also requires `peft`. A manifest contains `label_names` and `dialogues`, where each dialogue contains `dialogue_id`, `split`, and an ordered `utterances` list (`text`, `speaker`, integer `label`, and paths `audio` and `video`).

```bash
python scripts/train_omni.py extract --manifest-json omni.json --out omni_features.pt
python scripts/train_omni.py frozen-head --manifest-json omni.json --features omni_features.pt \
  --n-speakers 2 --placement gate --epochs 150 --batch-size 16 --lr 1e-4 --seed 42 --out omni_gate_s42.pt
python scripts/train_omni.py lora --manifest-json omni.json --n-speakers 2 \
  --placement gate --seed 42 --out omni_lora_gate_s42.pt
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

The nine-branch cross-modal attention backbone and gated view fusion build upon [SDT](https://github.com/butterfliesss/SDT) (Ma et al., 2023). We thank the creators of the IEMOCAP, MELD, M3ED, DailyDialog, EmoryNLP, PubMed 200k RCT, and CoNLL-2003 corpora, as well as the open-source teams behind PyTorch, RoBERTa, Chinese RoBERTa-wwm-ext, WavLM, CLIP, and Qwen2.5.
