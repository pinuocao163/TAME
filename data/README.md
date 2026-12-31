# Data Preparation

Raw datasets and pre-extracted feature binaries are not bundled in this repository due to dataset licensing and file size constraints. Place prepared feature pickles under `data/` (or pass `--data-dir <path>` / `--data-path <file>` to `scripts/train.py`).

## Expected Files

| Dataset | Default Pickle Filename | Feature Sets (`configs/datasets.json`) |
| --- | --- | --- |
| IEMOCAP | `data/iemocap_multimodal_features.pkl` | `wavlm_clip` (`1024/1024/768`), `cached` / `sdt` (`1024/1582/342`) |
| MELD | `data/meld_multimodal_features.pkl` | `wavlm_clip` (`1024/1024/768`), `cached` / `sdt` (`1024/300/342`) |
| M3ED | `data/m3ed_multimodal_features.pkl` | `wavlm_clip` (`768/1024/768`), `affectdenseface` (`768/1024/342`) |
| DailyDialog | `data/dailydialog_features.pkl` | `roberta` (`1024`, text-only) |
| DailyDialog dialogue acts | `data/dailydialog_act_features.pkl` | `roberta` (`1024`, text-only) |
| PubMed RCT 20k | `data/pubmed_rct20k_features.pkl` | `roberta` (`1024`, text-only) |
| CoNLL-2003 | `data/conll2003_features.pkl` | `roberta` (`1024`, text-only) |
| EmoryNLP | `data/emorynlp_features.pkl` | `roberta` (`1024`, text-only) |

## Obtaining Datasets and Features

1. **IEMOCAP**: Request access from the SAIL Lab at USC (https://sail.usc.edu/iemocap/). The primary test split holds out Session 5 (31 dialogues, 1,623 utterances; 6 classes), splitting the remaining 120 dialogues 108/12 per seed; `--test-session 1..5` enables 5-fold session rotation.
2. **MELD**: Download from the official MELD release (https://affective-meld.github.io/). Supported splits are `MELD-F` (official 1,039/114/280), `MELD-C` (SDT cache aligned to official splits, 1,038/114/280), and `MELD-P` (pooled train+valid repartitioned 1,037/115 per seed; 280 test dialogues, 2,610 utterances, 7 classes).
3. **M3ED**: Request access from the official M3ED repository (https://github.com/AIM3-RUC/RUCM3ED). Pass the original run's `train_series`, `valid_series`, and `test_series` to `scripts/prepare_m3ed.py --series-split-json` to reproduce membership in the fixed 38/7/11 split (685/126/179 dialogues, 4,201 test utterances, 7 classes). A seeded alternative is available when building a fresh split.
4. **DailyDialog & EmoryNLP**: Two text-only ERC corpora set in advance for testing fixed-offset vs. control calibration (Section 5.3, Tables 10 and 15, Fig. 6, Appendix D.2). DailyDialog has 2 speaker roles and 7 emotion classes; EmoryNLP has 7 emotion classes and local speaker indices in first-appearance order per dialogue.

## Pickle Schemas

- **IEMOCAP / MELD**: Standard 12-tuple (or 13-tuple with `valid_vid`) matching the SDT multimodal feature convention:
  `(video_ids, video_speakers, video_labels, video_text, roberta2, roberta3, roberta4, video_audio, video_visual, video_sentence, train_vid, test_vid[, valid_vid])`.
  MELD-F and MELD-C require the fixed `valid_vid` list. MELD-P repartitions the pooled train and validation dialogues, so an older tuple can be used if its training partition contains the entire non-test pool. RoBERTa-Large is tuned separately for each fold and seed. Pass each run its own text features via `--text-features`, and optionally `--audio-features` and `--visual-features`. Each file contains a PyTorch `.pt` dictionary keyed by dialogue ID. With `--unfreeze-text-encoder`, raw utterances from `video_sentence` are encoded during training.
- **M3ED**: Dictionary produced by `scripts/prepare_m3ed.py` with dialogue-keyed `text`, `audio`, `visual`, `speakers`, `labels`, `series`, and optional raw `sentences`, plus the split lists. The script accepts feature `.pt` dictionaries or directories of per-utterance `.npy` files.
- **DailyDialog / EmoryNLP**: Dictionary with keys `text`, `speakers`, `labels`, `train_ids`, `valid_ids`, `test_ids` (and optional `sentences`).
- **DailyDialog dialogue acts**: Use the same dialogue-keyed feature format and official split. Put zero-based dialogue-act labels (`0` through `3`) in `labels`. Training follows Appendix D.4: four layers, four attention heads, FFN width 1,024, 16 dialogues/batch, 50 epochs, Adam (`lr=1e-4`, `weight_decay=1e-5`), and dropout `0.5`.
- **PubMed RCT 20k**: For the dense 4-layer Transformer (context routes, skip connections, attention heads; Tables 4 & 20), use a dictionary with `text`, `labels`, `train_ids`, `valid_ids` and `test_ids` from the official split, keyed by abstract ID in original sentence order (one 1024-d frozen RoBERTa-Large feature row per sentence, roles mapped to `0`–`4`; 32 abstracts/batch, 40 epochs, dropout `0.3`). For the unmodified RoBERTa-Large and Qwen2.5-1.5B experiments (Table 4 & `scripts/train_pretrained_pubmed.py`), provide a raw-text JSON manifest (`data/pubmed_rct20k_abstracts.json`) of abstracts with `id`, `split`, `sentences`, and `labels`.
- **CoNLL-2003**: Use the same dictionary with the official split. Key `text` and `labels` by original sentence ID. Each word's feature is the 1024-dimensional final RoBERTa-Large state of its first subword. Include `label_names` in integer label order with `O` and the `B-`/`I-` tags for PER, ORG, LOC and MISC. The runner windows the word rows at 128 and rejoins their labels and predictions before computing exact entity-span F1.

```bash
python scripts/extract_features.py conll2003 --train eng.train --valid eng.testa --test eng.testb --out data/conll2003_features.pkl
```

## Feature Extraction Specifications

Exact backbone identifiers, layers, pooling rules, and fine-tuning hyperparameters for RoBERTa-Large, Chinese RoBERTa-wwm-ext, WavLM-Large, CLIP ViT-L/14, EmoBERTa, and Qwen2.5-Omni-7B are recorded in `configs/encoders.json` and Appendix B.1 of the paper.

Use `extract_features.py chinese_roberta --dialogues-json m3ed.json --out m3ed_text.pt` for the frozen M3ED text features. The extraction reads the text and dialogue IDs from the metadata.

To extract CLIP features from M3ED broadcast files, put `video_path` and `video_duration` on each dialogue in the metadata. Each utterance needs its `utt_id` and start and end times in seconds. The manifest keeps utterance order and uses the paper's 0.10 s tolerance and 1 fps sampling. Unavailable frames produce zero feature rows.

```bash
python scripts/prepare_m3ed.py --metadata m3ed.json --clip-manifest-out m3ed_clip.json
python scripts/extract_features.py clip --manifest-json m3ed_clip.json --out m3ed_clip.pt
```
