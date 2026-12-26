# Data Preparation

Raw datasets and pre-extracted feature binaries are not bundled in this repository due to dataset licensing and file size constraints. Place prepared feature pickles under `data/` (or pass `--data-dir <path>` / `--data-path <file>` to `scripts/train.py`).

## Expected Files

| Dataset | Default Pickle Filename | Feature Sets (`configs/datasets.json`) |
| --- | --- | --- |
| IEMOCAP | `data/iemocap_multimodal_features.pkl` | `wavlm_clip` (`1024/1024/768`), `cached` / `sdt` (`1024/1582/342`) |
| MELD | `data/meld_multimodal_features.pkl` | `wavlm_clip` (`1024/1024/768`), `cached` / `sdt` (`1024/300/342`) |
| M3ED | `data/m3ed_multimodal_features.pkl` | `wavlm_clip` (`768/1024/768`), `affectdenseface` (`768/1024/342`) |
| DailyDialog | `data/dailydialog_features.pkl` | `roberta` (`1024`, text-only) |
| EmoryNLP | `data/emorynlp_features.pkl` | `roberta` (`1024`, text-only) |

## Obtaining Datasets and Features

1. **IEMOCAP**: Request access from the SAIL Lab at USC (https://sail.usc.edu/iemocap/). The primary test split holds out Session 5 (31 dialogues, 1,623 utterances; 6 classes), splitting the remaining 120 dialogues 108/12 per seed; `--test-session 1..5` enables 5-fold session rotation.
2. **MELD**: Download from the official MELD release (https://affective-meld.github.io/). Supported splits are `MELD-F` (official 1,039/114/280), `MELD-C` (SDT cache aligned to official splits, 1,038/114/280), and `MELD-P` (pooled train+valid repartitioned 1,037/115 per seed; 280 test dialogues, 2,610 utterances, 7 classes).
3. **M3ED**: Request access from the official M3ED repository (https://github.com/AIM3-RUC/RUCM3ED). Use `scripts/prepare_m3ed.py` to align utterance timestamps ($\pm 0.10$\,s, 1\,fps, midpoint fallback for clips $< 1$\,s, zero-fill for missing media) and construct the 38/7/11 series-disjoint dialogue split (685/126/179 dialogues, 4,201 test utterances, 7 classes).
4. **DailyDialog & EmoryNLP**: Two text-only ERC corpora set in advance for testing fixed-offset vs. control calibration (Section 5.3, Table 2, Appendix D.2, Table 9). DailyDialog has 2 speaker roles and 7 emotion classes; EmoryNLP has 7 emotion classes and local speaker indices in first-appearance order per dialogue.

## Pickle Schemas

- **IEMOCAP / MELD**: Standard 12-tuple (or 13-tuple with `valid_vid`) matching the SDT multimodal feature convention:
  `(video_ids, video_speakers, video_labels, video_text, roberta2, roberta3, roberta4, video_audio, video_visual, video_sentence, train_vid, test_vid[, valid_vid])`.
  Because RoBERTa-Large is tuned separately for each fold and seed, pass each run its own text features via `--text-features` (and optionally `--audio-features` / `--visual-features`, each a PyTorch `.pt` dictionary keyed by dialogue ID). When `--unfreeze-text-encoder` is set, raw utterances from `video_sentence` are encoded live during training.
- **M3ED**: Dictionary produced by `scripts/prepare_m3ed.py` with keys `text`, `audio`, `visual`, `speakers`, `labels`, `series`, `train_ids`, `valid_ids`, `test_ids`.
- **DailyDialog / EmoryNLP**: Dictionary with keys `text`, `speakers`, `labels`, `train_ids`, `valid_ids`, `test_ids` (and optional `sentences`).

## Feature Extraction Specifications

Exact backbone identifiers, layers, pooling rules, and fine-tuning hyperparameters for RoBERTa-Large, Chinese RoBERTa-wwm-ext, WavLM-Large, CLIP ViT-L/14, EmoBERTa, and Qwen2.5-Omni-7B are recorded in `configs/encoders.json` and Appendix B.1 of the paper.
