"""Feature extraction and text-encoder fine-tuning script (Appendix B.1 & configs/encoders.json).

Supports:
  - roberta: Fine-tune RoBERTa-Large on single training turns per fold and seed,
    then export frozen CLS features (128 tokens, AdamW lr=2e-5, batch=16, 3 epochs).
  - chinese_roberta: Export frozen Chinese RoBERTa-wwm-ext CLS features for M3ED.
  - emoberta: Fine-tune EmoBERTa with speaker markers and up to 3 turns per side (256 tokens,
    AdamW lr=1e-5, batch=16, 3 epochs) and export frozen CLS features (Figure 7a).
  - wavlm: Average frozen WavLM-Large layer-24 hidden states over time (1024-d, 16 kHz).
  - clip: Average frozen CLIP ViT-L/14 CLS tokens sampled at 1 fps (short edge 224 px, center crop
    224x224, midpoint frame if clip < 1 s, zero fill on corrupt/missing media).
"""

import argparse
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENCODERS_CFG = str(REPO_ROOT / 'configs' / 'encoders.json')


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_encoders_config(path=DEFAULT_ENCODERS_CFG):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_emoberta_window_texts(utterances, speakers, context_turns=3):
    """Format each turn with speaker markers and up to `context_turns` turns per side (Appendix B.1)."""
    formatted = []
    n = len(utterances)
    for i in range(n):
        lo = max(0, i - context_turns)
        hi = min(n, i + context_turns + 1)
        left = [f'{speakers[j]}: {utterances[j]}' for j in range(lo, i)]
        center = f'{speakers[i]}: {utterances[i]}'
        right = [f'{speakers[j]}: {utterances[j]}' for j in range(i + 1, hi)]
        parts = []
        if left:
            parts.append(' '.join(left))
        parts.append(center)
        if right:
            parts.append(' '.join(right))
        formatted.append(' </s> '.join(parts))
    return formatted


class _UtteranceTextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], int(self.labels[idx])


def _finetune_and_extract_text(args, spec):
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise ImportError('transformers is required for text feature extraction.') from exc

    seed_everything(args.seed)
    device = torch.device('cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu')
    model_name = args.model_name or spec['model_name']
    max_length = args.max_length or int(spec['max_length'])
    batch_size = args.batch_size or int(spec['batch_size'])
    target_layer = int(spec.get('layer', -1))
    frozen = args.frozen or spec.get('frozen', False)
    if not frozen and args.n_classes is None:
        raise ValueError('Fine-tuning requires --n-classes')

    with open(args.dialogues_json, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    train_texts, train_labels = [], []
    all_dlg_texts = {}
    is_emoberta = args.cmd == 'emoberta'
    ctx_turns = int(spec.get('context_turns_per_side', 3))

    for dlg in meta['dialogues']:
        vid = str(dlg['dialogue_id'])
        utts = [str(u['text']) for u in dlg['utterances']]
        texts = utts
        if is_emoberta:
            spks = [str(u.get('speaker', 'S0')) for u in dlg['utterances']]
            texts = build_emoberta_window_texts(utts, spks, ctx_turns)
        all_dlg_texts[vid] = texts
        if not frozen and dlg.get('split') == 'train':
            train_texts.extend(texts)
            train_labels.extend(int(u['label']) for u in dlg['utterances'])

    if not frozen and not train_texts:
        raise ValueError('Fine-tuning requires dialogues marked with split="train"')
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name).to(device)
    hidden_size = int(encoder.config.hidden_size)

    if not frozen:
        head = nn.Linear(hidden_size, args.n_classes).to(device)
        ds = _UtteranceTextDataset(train_texts, train_labels)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
        lr = args.lr if args.lr is not None else float(spec['lr'])
        epochs = args.epochs or int(spec['epochs'])
        opt = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=lr)
        ce = nn.CrossEntropyLoss()
        encoder.train()
        head.train()
        for _ in range(epochs):
            for batch_texts, batch_labels in loader:
                opt.zero_grad()
                enc = tokenizer(
                    list(batch_texts),
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors='pt',
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                out = encoder(**enc, output_hidden_states=True)
                cls = (
                    out.hidden_states[target_layer][:, 0, :]
                    if target_layer > 0 and target_layer < len(out.hidden_states)
                    else out.last_hidden_state[:, 0, :]
                )
                loss = ce(head(cls), batch_labels.to(device))
                loss.backward()
                opt.step()

    encoder.eval()
    extracted = {}
    with torch.no_grad():
        for vid, texts in all_dlg_texts.items():
            rows = []
            for start in range(0, len(texts), batch_size):
                enc = tokenizer(
                    texts[start:start + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors='pt',
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                out = encoder(**enc, output_hidden_states=True)
                cls = (
                    out.hidden_states[target_layer][:, 0, :]
                    if target_layer > 0 and target_layer < len(out.hidden_states)
                    else out.last_hidden_state[:, 0, :]
                )
                rows.append(cls.cpu().numpy().astype(np.float32))
            extracted[vid] = np.concatenate(rows, axis=0) if rows else np.zeros((0, hidden_size), dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({key: torch.from_numpy(value) for key, value in extracted.items()}, args.out)
    return {'out': args.out, 'n_dialogues': len(extracted), 'dim': hidden_size, 'model': model_name}


def _extract_wavlm(args, spec):
    try:
        import torchaudio
        from transformers import AutoModel
    except ImportError as exc:
        raise ImportError('transformers and torchaudio are required for WavLM feature extraction.') from exc

    device = torch.device('cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu')
    model_name = args.model_name or spec['model_name']
    target_sr = int(spec.get('sample_rate', 16000))
    target_layer = int(spec.get('layer', 24))
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    dim = int(model.config.hidden_size)
    min_samples = 1
    for kernel, stride in reversed(list(zip(model.config.conv_kernel, model.config.conv_stride))):
        min_samples = (min_samples - 1) * stride + kernel
    with open(args.manifest_json, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    extracted = {}
    corrupt = 0
    total = 0
    with torch.no_grad():
        for vid, audio_paths in manifest.items():
            rows = []
            for apath in audio_paths:
                total += 1
                try:
                    if not apath or not os.path.exists(apath):
                        raise FileNotFoundError(apath)
                    wav, sr = torchaudio.load(apath)
                    if wav.size(0) > 1:
                        wav = wav.mean(dim=0, keepdim=True)
                    if sr != target_sr:
                        wav = torchaudio.functional.resample(wav, sr, target_sr)
                    if wav.size(-1) < min_samples or not torch.isfinite(wav).all():
                        raise ValueError('Audio is too short or contains invalid samples')
                except (OSError, RuntimeError, ValueError):
                    corrupt += 1
                    rows.append(np.zeros(dim, dtype=np.float32))
                    continue
                out = model(wav.to(device), output_hidden_states=True)
                hs = out.hidden_states[target_layer]
                rows.append(hs.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32))
            extracted[str(vid)] = np.asarray(rows, dtype=np.float32).reshape(-1, dim)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({key: torch.from_numpy(value) for key, value in extracted.items()}, args.out)
    return {'out': args.out, 'n_dialogues': len(extracted), 'total_utts': total, 'zero_filled': corrupt}


def _extract_clip(args, spec):
    try:
        import cv2
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise ImportError('transformers, pillow, and opencv-python are required for CLIP extraction.') from exc

    device = torch.device('cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu')
    model_name = args.model_name or spec['model_name']
    fps_sample = float(spec.get('fps', 1.0))
    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    dim = int(model.config.projection_dim)

    with open(args.manifest_json, 'r', encoding='utf-8') as f:
        manifest = json.load(f)

    extracted = {}
    corrupt = 0
    total = 0
    with torch.no_grad():
        for vid, video_paths in manifest.items():
            rows = []
            for entry in video_paths:
                total += 1
                vpath = entry['path'] if isinstance(entry, dict) else entry
                timestamps = entry['timestamps'] if isinstance(entry, dict) else None
                cap = None
                try:
                    if not vpath or not os.path.exists(vpath):
                        raise FileNotFoundError(vpath)
                    cap = cv2.VideoCapture(vpath)
                    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    vid_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
                    duration = n_frames / max(vid_fps, 1e-6)
                    if n_frames <= 0:
                        raise ValueError('Empty video')
                    if timestamps is not None:
                        frame_indices = [min(n_frames - 1, max(0, int(round(ts * vid_fps)))) for ts in timestamps]
                    elif duration < 1.0 / fps_sample:
                        frame_indices = [n_frames // 2]
                    else:
                        n_picks = max(1, int(np.floor(duration * fps_sample)))
                        frame_indices = [
                            min(n_frames - 1, int(round((k + 0.5) / fps_sample * vid_fps)))
                            for k in range(n_picks)
                        ]
                    pil_frames = []
                    for fidx in frame_indices:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            pil_frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    if not pil_frames:
                        raise ValueError('No readable frames')
                except (OSError, ValueError, cv2.error):
                    corrupt += 1
                    rows.append(np.zeros(dim, dtype=np.float32))
                    continue
                finally:
                    if cap is not None:
                        cap.release()
                inputs = processor(
                    images=pil_frames, return_tensors='pt',
                    size={'shortest_edge': int(spec['short_edge_px'])},
                    crop_size={axis: int(spec['center_crop_px']) for axis in ('height', 'width')},
                )
                vision_out = model.vision_model(pixel_values=inputs['pixel_values'].to(device))
                cls_tokens = model.visual_projection(vision_out.pooler_output)
                # Missing frames in an aligned M3ED segment contribute zero vectors.
                frame_count = len(frame_indices) if timestamps is not None else len(pil_frames)
                rows.append((cls_tokens.sum(dim=0) / frame_count).cpu().numpy().astype(np.float32))
            extracted[str(vid)] = np.asarray(rows, dtype=np.float32).reshape(-1, dim)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({key: torch.from_numpy(value) for key, value in extracted.items()}, args.out)
    return {'out': args.out, 'n_dialogues': len(extracted), 'total_utts': total, 'zero_filled': corrupt}


def _conll_sentences(path):
    words, tags = [], []
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            cols = line.split()
            if not cols or cols[0] == '-DOCSTART-':
                if words:
                    yield words, tags
                    words, tags = [], []
            elif len(cols) == 4:
                words.append(cols[0])
                tags.append(cols[-1])
            else:
                raise ValueError(f'Expected four CoNLL columns in {path}')
    if words:
        yield words, tags


def _extract_conll(args, spec):
    from transformers import AutoModel, AutoTokenizer

    model_name = args.model_name or spec['model_name']
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, add_prefix_space=True)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    tags = ['O', *(f'{prefix}-{kind}' for kind in ('PER', 'ORG', 'LOC', 'MISC') for prefix in ('B', 'I'))]
    tag_ids = {tag: i for i, tag in enumerate(tags)}
    payload = {'text': {}, 'labels': {}, 'label_names': tags}

    def encode_windows(windows, keys, sentence_rows):
        enc = tokenizer(windows, is_split_into_words=True, padding=True, return_tensors='pt')
        if enc['input_ids'].shape[1] > tokenizer.model_max_length:
            if len(windows) > 1:
                for window, key in zip(windows, keys):
                    encode_windows([window], [key], sentence_rows)
                return
            window = windows[0]
            if len(window) == 1:
                raise ValueError(f'A word in {keys[0]} exceeds the encoder token limit')
            mid = len(window) // 2
            for segment in (window[:mid], window[mid:]):
                encode_windows([segment], keys, sentence_rows)
            return
        with torch.inference_mode():
            hidden = model(**{key: value.to(device) for key, value in enc.items()}).last_hidden_state
            for row, (key, words) in enumerate(zip(keys, windows)):
                first = {}
                for pos, word in enumerate(enc.word_ids(batch_index=row)):
                    if word is not None:
                        first.setdefault(word, pos)
                if len(first) != len(words):
                    raise ValueError(f'Tokenization lost a CoNLL word in {key}')
                sentence_rows.setdefault(key, []).append(hidden[row, list(first.values())].float().cpu().numpy())

    for split in ('train', 'valid', 'test'):
        ids, windows, window_keys = [], [], []
        sentence_rows = {}
        for index, (words, labels) in enumerate(_conll_sentences(getattr(args, split))):
            key = f'{split}:{index}'
            ids.append(key)
            payload['labels'][key] = [tag_ids[label] for label in labels]
            for start in range(0, len(words), 128):
                windows.append(words[start:start + 128])
                window_keys.append(key)
                if len(windows) == args.batch_size:
                    encode_windows(windows, window_keys, sentence_rows)
                    windows, window_keys = [], []
        if windows:
            encode_windows(windows, window_keys, sentence_rows)
        if not ids:
            raise ValueError(f'No sentences found in the {split} split')
        payload['text'].update({key: np.concatenate(rows) for key, rows in sentence_rows.items()})
        payload[f'{split}_ids'] = ids

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('wb') as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return {'out': args.out, 'split_sizes': {s: len(payload[f'{s}_ids']) for s in ('train', 'valid', 'test')}}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoders-config', default=DEFAULT_ENCODERS_CFG)
    sub = parser.add_subparsers(dest='cmd', required=True)

    for name in ('roberta', 'chinese_roberta', 'emoberta'):
        p = sub.add_parser(name)
        p.add_argument('--dialogues-json', required=True)
        p.add_argument('--n-classes', type=int, help='Number of classes when fine-tuning')
        p.add_argument('--out', required=True)
        p.add_argument('--model-name', default=None)
        p.add_argument('--max-length', type=int, default=None)
        p.add_argument('--lr', type=float, default=None)
        p.add_argument('--batch-size', type=int, default=None)
        p.add_argument('--epochs', type=int, default=None)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--frozen', action='store_true')
        p.add_argument('--no-cuda', action='store_true')

    for name in ('wavlm', 'clip'):
        p = sub.add_parser(name)
        p.add_argument('--manifest-json', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--model-name', default=None)
        p.add_argument('--no-cuda', action='store_true')

    conll = sub.add_parser('conll2003')
    for split in ('train', 'valid', 'test'):
        conll.add_argument(f'--{split}', required=True, help=f'Local CoNLL four-column {split} file')
    conll.add_argument('--out', required=True)
    conll.add_argument('--model-name', default=None)
    conll.add_argument('--batch-size', type=int, default=16)
    conll.add_argument('--no-cuda', action='store_true')

    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_encoders_config(args.encoders_config)
    if args.cmd == 'roberta':
        res = _finetune_and_extract_text(args, cfg['roberta_large'])
    elif args.cmd == 'chinese_roberta':
        res = _finetune_and_extract_text(args, cfg['chinese_roberta_wwm_ext'])
    elif args.cmd == 'emoberta':
        res = _finetune_and_extract_text(args, cfg['emoberta'])
    elif args.cmd == 'conll2003':
        if args.batch_size <= 0:
            raise ValueError('--batch-size must be positive')
        res = _extract_conll(args, cfg['roberta_large'])
    elif args.cmd == 'wavlm':
        res = _extract_wavlm(args, cfg['wavlm_large'])
    else:
        res = _extract_clip(args, cfg['clip_vit_l14'])
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
