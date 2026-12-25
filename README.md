# When Ablation Misleads: One Retrained Control Separates Reliance from Necessity in Multimodal Mixtures of Experts

Official companion implementation for the paper *"When Ablation Misleads: One Retrained Control Separates Reliance from Necessity in Multimodal Mixtures of Experts"*.

## Overview

In multimodal emotion recognition in conversation (ERC), a dialogue summary $h$ can enter a Mixture of Experts (MoE) through the router, through the experts, or through both. Evaluating these pathways by zeroing or ablating them in a trained checkpoint conflates **reliance** (how much fixed weights depend on a pathway) with **necessity** (how much performance degrades after retraining without it).

This repository implements:

- **TAMED** (Two-stage Attention Multimodal Expert Decomposition) and matched architectural controls (additive/dynamic/alternative expert conditioning, matched single-path and two-path dense FFNs, Lean TAMED, single-stream backbones, and an independent sparse top-2 MoE).
- **Controlled Context Placement (RQ1)**: isolating router access ($R = G(\text{Joint}) - G(\text{Input})$) and expert removal ($E = G(\text{Gate}) - G(\text{Joint})$), together with speaker-permutation, load-balancing stop-gradient, normalization-policy, frozen-attention, and context-free-expert controls.
- **Reliance vs. Necessity & Single-Control Calibration (RQ2 & RQ3)**: fixed-checkpoint ablation ($F_S$) vs. retrained evaluation ($T_S$), recovery-account comparisons (Takeover, Additive, Proportional, and Shared Recovery), shared-source controls (frozen attention and separate second-stage attention), and 4-pathway calibration (router, experts, first-stage cross-modal attention, and view fusion).
- **Statistical Testing & Diagnostics**: paired and crossed dialogue/seed bootstrap CIs (10,000 draws), Bonferroni multiplicity adjustment, non-inferiority testing ($\delta_{\text{NI}} = 0.15$), TOST equivalence testing ($\pm 0.10$ at 90\% CI), inverse-variance pooling, carryover and key-masking diagnostics, perturbation stability bounds, and exact rational LP feasibility certification.

## Methodology Summary

1. **Two-Stage Dialogue Context**: Modality-projected utterances $U^m \in \mathbb{R}^{L \times d}$ ($m \in \{T, A, V\}$, $d=128$) are contextualized across nine cross-modal branches via 8-head attention to form states $X^{p \to q}$. A single-head second-stage attention layer builds a summary $h_r = (A_r V)_i$ with relational bias $\Phi_{ij} = w_s \mathbf{1}[s_i = s_j] - w_t |i - j|$ ($w_s, w_t > 0$; $r = 0$ removes the bias while preserving content attention).
2. **Controlled Context Placement**: Eight experts ($N = 8$, split into four bottleneck experts $\mathcal{B}$ and four direct experts $\mathcal{D}$) operate under three placements: `Input` (experts read $h$), `Joint` (router and experts read $h$), and `Gate` (router only reads $h$). By default, `Input` and `Joint` use dynamic per-channel gating $x + \sigma([x, h] U_d + b_d) \odot h$; the additive variant keeps identical parameter counts across placements.
3. **Single-Control Calibrated Ablation**: For any non-empty subset of pathways $S$, reliance $\mathrm{Rel}(S) = J - F_S$, necessity $\mathrm{Nec}(S) = J - T_S$, and recovery $\mathrm{Rec}(S) = T_S - F_S$. Under shared recovery ($\mathrm{Rec}(S) = \eta + \epsilon_S$), a single retrained control without all studied pathways yields $\hat{\eta} = \mathrm{Rec}(S_{\text{all}})$, calibrating pathway costs and redundancy via $\widehat{\mathrm{Nec}}(a) = \mathrm{Rel}(a) - \hat{\eta}$ and $\hat{O} = O_F + \hat{\eta}$.

## Environment and Dependencies

- Python 3.9+
- PyTorch 2.1+ (CUDA recommended for multi-seed training)

Install required packages:

```bash
pip install -r requirements.txt
```

## Project Structure

```text
.
├── configs/
│   ├── datasets.json                # Dataset splits, feature dimensions, seeds, and default hyperparameters
│   └── encoders.json                # Pretrained encoder and extraction specifications (Appendix B.1)
├── data/
│   └── README.md                    # Dataset acquisition, expected pickle schemas, and alignment notes
├── scripts/
│   ├── train.py                     # Unified training, checkpoint selection, and fixed-weight ablation CLI
│   ├── evaluate.py                  # Bootstrap CIs, TOST/NI tests, recovery accounts, diagnostics, profiling
│   ├── run_experiments.py           # Full experiment suite dispatcher (RQ1, RQ2, source, fourpath, RQ3, tuning, sessions)
│   ├── prepare_m3ed.py              # M3ED timestamp alignment (±0.10 s, 1 fps) and 38/7/11 series-disjoint split builder
│   ├── plot_figures.py              # Generates Figures 4, 5, and 10 from RQ2 recovery results
│   ├── run_iemocap.sh               # 5-seed IEMOCAP runner
│   ├── run_meld.sh                  # 5-seed MELD runner
│   └── run_m3ed.sh                  # 5-seed M3ED runner
├── src/
│   ├── __init__.py
│   ├── data.py                      # IEMOCAP, MELD (MELD-F/C/P), M3ED loaders, deterministic speaker noise & permutation
│   ├── models.py                    # TAMEDModel, SingleStreamMoE, RelationalMoELayer, CrossModalAttention, fusion & losses
│   ├── metrics.py                   # Estimands, four recovery accounts, K-path calibration, bootstrap CIs, LP certification
│   └── diagnostics.py               # Model profiling, perturbation flip-rate and stability bound, key-mask builders
├── supplement/
│   ├── README.md                    # Supplement export instructions
│   ├── schema_confusion_matrix.json # Per-dialogue, per-seed confusion matrix schema
│   └── schema_subset_counts.json    # Diagnostic subset count schema
├── LICENSE
├── README.md
└── requirements.txt
```

## Data Preparation

Prepare dataset feature pickles following [`data/README.md`](data/README.md). Default feature dimensions and hyperparameters are loaded automatically from [`configs/datasets.json`](configs/datasets.json):

| Dataset | Classes | Speakers | Split (Train / Valid / Test Dialogues) | Batch Size | Epochs | LR | $\tau$ | Class Weights |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| IEMOCAP (S5) | 6 | 2 | 108 / 12 / 31 | 16 | 150 | $10^{-4}$ | 1.0 | Inverse freq. |
| MELD (`MELD-F`) | 7 | 9 | 1,039 / 114 / 280 | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| MELD (`MELD-P`) | 7 | 9 | 1,037 / 115 / 280 | 8 | 50 | $5 \times 10^{-6}$ | 8.0 | None |
| M3ED (Chinese) | 7 | 9 | 685 / 126 / 179 (38 / 7 / 11 series) | 8 | 60 | $2 \times 10^{-5}$ | 4.0 | None |

All runs use Adam (`weight_decay=1e-5`), `dropout=0.5`, $d=128$ ($d=256$ for single-stream models), 8 stage-1 heads, 1 stage-2 head, $N=8$ experts, seeds `42..46` (15-seed checks use `42..56`), and validation-W-F1 checkpoint selection.

To assemble M3ED from aligned utterance features:

```bash
python scripts/prepare_m3ed.py \
  --metadata path/to/m3ed_metadata.json \
  --text-dir path/to/chinese_roberta \
  --audio-dir path/to/wavlm \
  --visual-dir path/to/clip \
  --out data/m3ed_multimodal_features.pkl
```

## Training

Run 5-seed TAMED (`Gate` placement) using the convenience scripts:

```bash
bash scripts/run_iemocap.sh
bash scripts/run_meld.sh
bash scripts/run_m3ed.sh
```

Or invoke `scripts/train.py` directly for specific configurations:

```bash
# TAMED (Gate) on IEMOCAP Session 5 with WavLM + CLIP features
python scripts/train.py \
  --dataset IEMOCAP --feature-set wavlm_clip \
  --placement gate --bias-mode both --seed 42 \
  --save-ckpt --save-dialogues --output-dir results/iemocap

# Dynamic Joint on MELD-F
python scripts/train.py \
  --dataset MELD --meld-split MELD-F --feature-set wavlm_clip \
  --placement joint --expert-cond dynamic --bias-mode both --seed 42 \
  --save-ckpt --save-dialogues --output-dir results/meld

# Fixed-checkpoint bias ablation (F_01: router bias removed at inference)
python scripts/train.py \
  --dataset MELD --meld-split MELD-F --feature-set wavlm_clip \
  --placement joint --expert-cond dynamic --bias-mode both --seed 42 \
  --load-ckpt results/meld/MELD_tamed_joint_dynamic_both_s42.pt --eval-only \
  --eval-router-summary zero --eval-expert-summary phi \
  --save-dialogues --run-name meld_F01_s42 --output-dir results/meld

# Independent sparse top-2 MoE (single stream, d=256, 8 experts, top-2)
python scripts/train.py \
  --dataset IEMOCAP --feature-set wavlm_clip \
  --backbone single_multimodal --hidden-dim 256 --num-experts 8 --top-k 2 \
  --placement gate --bias-mode both --seed 42 --save-dialogues
```

Each run writes a structured summary JSON (`<run_name>.json`) and, when `--save-dialogues` is set, per-dialogue predictions (`<run_name>_dialogues.pk`) for downstream bootstrap inference.

## Evaluation and Diagnostics

All statistical tests, recovery-account comparisons, and diagnostics are exposed through `scripts/evaluate.py`:

```bash
# Paired & crossed 95% CIs (10,000 draws), Bonferroni correction, NI (0.15), and TOST (±0.10)
python scripts/evaluate.py compare \
  --arm-a results/gate_s42_dialogues.pk ... results/gate_s46_dialogues.pk \
  --arm-b results/joint_s42_dialogues.pk ... results/joint_s46_dialogues.pk \
  --draws 10000 --bonferroni-m 4 --ni-margin 0.15

# Multi-arm linear contrast (e.g., R = (J_phi - J_0) - (I_phi - I_0) or repair overlap Omega)
python scripts/evaluate.py compare-contrast \
  --arms-json arms.json --weights-json weights.json --draws 10000 --tost-margin 0.10

# Evaluate all four recovery accounts (Table 7, Fig. 4, 5, 10) and 4-pathway calibration (Table 9)
python scripts/evaluate.py recovery-accounts \
  --input-json rq2_cells.json --fourpath-json fourpath_cells.json --threshold 0.15

# Single-seed vs. 5-seed control calibration error (Section 4.3 & Appendix D)
python scripts/evaluate.py single-seed --input-json rq2_per_seed.json

# Carryover rate on set E and fixed-weight bias-switch repair rates (Appendix F)
python scripts/evaluate.py diagnostics \
  --zero-dialogues results/zero_s42_dialogues.pk ... \
  --phi-dialogues results/phi_s42_dialogues.pk ...

# Parameter count, latency (ms/dialogue), and peak memory (Appendix C.3)
python scripts/evaluate.py profile --dataset IEMOCAP --feature-set sdt --variant tamed

# Exact rational LP feasibility certification (Appendix A.2 & F)
python scripts/evaluate.py feasibility --margins-json turn_margins.json

# Plot Figures 4, 5, and 10
python scripts/plot_figures.py --rq2-json rq2_cells.json --out-dir results/figures
```

## Reproducing Paper Experiments

Use `scripts/run_experiments.py` to generate (with `--dry-run`) or execute the exact experiment matrices corresponding to every table and figure in the paper:

| Suite (`--suite`) | Paper Coverage |
| --- | --- |
| `rq1` | Table 1, Table 10, Table 11, Fig. 6, Fig. 8: dynamic/additive placements, sparse top-2 MoE, context-free experts, stop-gradient (`--sg-balance`), speaker permutation, normalization policies, frozen attention, one-pass baseline |
| `rq2` | Table 4, Table 5, Table 6, Table 7, Fig. 3, Fig. 4, Fig. 5, Fig. 10: dynamic `Joint` intact (`T11`), checkpoint ablations (`F01/F10/F00`, whole-summary drops, mean/resample controls), retrained counterparts, and sparse top-2 MoE calibration |
| `source` | Table 8: shared-source controls (frozen attention from `dense_single`, `--separate-stage2` attention) and equal-size whole-summary removal with additive experts |
| `fourpath` | Table 9: 4-pathway bias calibration (router, experts, first-stage cross-modal attention, and view fusion) |
| `rq3` | Table 3, Fig. 8, Fig. 9, Fig. 11, Fig. 12: Lean TAMED, matched dense FFNs (`dense_single`, `dense_two_path`), component ablations, speaker noise (5/10/15\%), expert count sweep ($N \in \{4, 8, 16, 32\}$), single-stream backbones, 6 conditioning alternatives, M3ED AffectDenseFace |
| `tuning` | Appendix C.2: learning-rate grid ($5 \times 10^{-6}$ to $10^{-4}$), gate LR multipliers ($1\times, 10\times, 100\times$), and learnable $h$-scaling |
| `sessions` | Appendix B.2: 5-fold IEMOCAP held-out session rotation (`--session-cond dynamic` or `additive`) |

Example (preview commands with `--dry-run`, add `--fifteen-seeds` for 15-seed equivalence checks):

```bash
python scripts/run_experiments.py --suite rq1 --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite rq2 --dataset IEMOCAP --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite source --dataset MELD --meld-split MELD-F --feature-set wavlm_clip --dry-run
python scripts/run_experiments.py --suite fourpath --dataset IEMOCAP --feature-set wavlm_clip --dry-run
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

The nine-branch cross-modal attention backbone and gated view fusion build upon [SDT](https://github.com/butterfliesss/SDT) (Ma et al., 2023). We thank the creators of the IEMOCAP, MELD, and M3ED corpora, as well as the open-source teams behind PyTorch, RoBERTa, Chinese RoBERTa-wwm-ext, WavLM, and CLIP.
