import argparse
import json
import os
import pickle
import numpy as np


EMOTION_LABELS = ['Neutral', 'Happy', 'Sad', 'Anger', 'Fear', 'Disgust', 'Surprise']
EMOTION_TO_ID = {name.lower(): idx for idx, name in enumerate(EMOTION_LABELS)}


def resolve_primary_label(raw_label):
    if isinstance(raw_label, int):
        return raw_label
    if isinstance(raw_label, (list, tuple)):
        raw_label = raw_label[0]
    key = str(raw_label).strip().lower()
    if key in EMOTION_TO_ID:
        return EMOTION_TO_ID[key]
    raise ValueError(f'Unknown M3ED emotion label: {raw_label}')


def split_by_series(series_to_dialogues, n_train=38, n_valid=7, n_test=11, seed=42, series_splits=None):
    all_series = sorted(series_to_dialogues.keys())
    if len(all_series) != n_train + n_valid + n_test:
        raise ValueError(f'Expected {n_train + n_valid + n_test} series, found {len(all_series)}')
    if series_splits is None:
        rng = np.random.RandomState(seed)
        perm = list(all_series)
        rng.shuffle(perm)
        train_s = set(perm[:n_train])
        valid_s = set(perm[n_train:n_train + n_valid])
        test_s = set(perm[n_train + n_valid:])
    else:
        train_s, valid_s, test_s = (set(map(str, series_splits[f'{split}_series'])) for split in ('train', 'valid', 'test'))
        if (len(train_s), len(valid_s), len(test_s)) != (n_train, n_valid, n_test):
            raise ValueError('Series manifest counts do not match the configured split')
        if train_s | valid_s | test_s != set(all_series):
            raise ValueError('Series manifest must cover each annotated series exactly once')
    train_ids, valid_ids, test_ids = [], [], []
    for s, dlgs in series_to_dialogues.items():
        if s in train_s:
            train_ids.extend(dlgs)
        elif s in valid_s:
            valid_ids.extend(dlgs)
        else:
            test_ids.extend(dlgs)
    return {
        'train_series': sorted(train_s),
        'valid_series': sorted(valid_s),
        'test_series': sorted(test_s),
        'train_ids': sorted(train_ids),
        'valid_ids': sorted(valid_ids),
        'test_ids': sorted(test_ids),
    }


def align_timestamps(utterances, video_duration, tolerance_sec=0.10, fps=1.0):
    aligned = []
    valid_frames = 0
    for utt in utterances:
        start = float(utt['start'])
        end = float(utt['end'])
        if (not np.isfinite([start, end]).all() or end <= start or end <= 0 or start >= video_duration
                or start < -tolerance_sec or end > video_duration + tolerance_sec):
            aligned.append({'utt_id': utt['utt_id'], 'timestamps': [], 'valid': False})
            continue
        clamped_start = max(0.0, start)
        clamped_end = min(video_duration, end)
        duration = clamped_end - clamped_start
        if duration < 1.0 / fps:
            ts = [0.5 * (clamped_start + clamped_end)]
        else:
            n_frames = max(1, int(np.floor(duration * fps)))
            ts = [clamped_start + (k + 0.5) / fps for k in range(n_frames)]
        aligned.append({'utt_id': utt['utt_id'], 'timestamps': ts, 'valid': True})
        valid_frames += 1
    total = max(len(utterances), 1)
    return aligned, {'valid_utterances': valid_frames, 'total_utterances': len(utterances), 'valid_rate': valid_frames / total}


def write_clip_manifest(metadata_path, out_path):
    with open(metadata_path, encoding='utf-8') as stream:
        meta = json.load(stream)
    manifest = {}
    valid, total = 0, 0
    for dialogue in meta['dialogues']:
        aligned, counts = align_timestamps(dialogue['utterances'], float(dialogue['video_duration']))
        manifest[str(dialogue['dialogue_id'])] = [
            {'path': dialogue['video_path'], 'timestamps': entry['timestamps']} for entry in aligned
        ]
        valid += counts['valid_utterances']
        total += counts['total_utterances']
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as stream:
        json.dump(manifest, stream)
    return {'clip_manifest': out_path, 'valid_utterances': valid, 'total_utterances': total}


def _load_feature_source(source):
    if os.path.isdir(source):
        return source
    import torch
    return torch.load(source, map_location='cpu', weights_only=False)


def _dialogue_features(source, vid, utterances, width):
    if isinstance(source, dict):
        rows = np.asarray(source[vid], dtype=np.float32)
    else:
        rows = np.zeros((len(utterances), width), dtype=np.float32)
        for i, utterance in enumerate(utterances):
            path = os.path.join(source, f"{utterance['utt_id']}.npy")
            if os.path.isfile(path):
                rows[i] = np.load(path)
    if rows.shape != (len(utterances), width):
        raise ValueError(f'{vid}: expected {(len(utterances), width)} feature shape, got {rows.shape}')
    return rows


def build_m3ed_pickle(
    metadata_path,
    text_dir,
    audio_dir,
    visual_dir,
    out_path,
    d_text=768,
    d_audio=1024,
    d_visual=768,
    n_train_series=38,
    n_valid_series=7,
    n_test_series=11,
    seed=42,
    series_splits=None,
):
    with open(metadata_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    series_to_dlgs = {}
    text_map, audio_map, visual_map = {}, {}, {}
    speakers_map, labels_map, series_map, sentences_map = {}, {}, {}, {}
    text_source, audio_source, visual_source = map(_load_feature_source, (text_dir, audio_dir, visual_dir))

    for dlg in meta['dialogues']:
        vid = str(dlg['dialogue_id'])
        series = str(dlg['series_id'])
        if vid in series_map:
            raise ValueError(f'Duplicate M3ED dialogue ID {vid!r}')
        series_to_dlgs.setdefault(series, []).append(vid)
        series_map[vid] = series

        utts = dlg['utterances']
        spk_table = {}
        spks, labs = [], []
        for u in utts:
            sname = str(u['speaker'])
            if sname not in spk_table:
                spk_table[sname] = len(spk_table)
            spks.append(spk_table[sname])
            labs.append(resolve_primary_label(u['emotion']))

        text_map[vid] = _dialogue_features(text_source, vid, utts, d_text)
        audio_map[vid] = _dialogue_features(audio_source, vid, utts, d_audio)
        visual_map[vid] = _dialogue_features(visual_source, vid, utts, d_visual)
        speakers_map[vid] = spks
        labels_map[vid] = labs
        if all('text' in u for u in utts):
            sentences_map[vid] = [str(u['text']) for u in utts]

    splits = split_by_series(
        series_to_dlgs,
        n_train=n_train_series,
        n_valid=n_valid_series,
        n_test=n_test_series,
        seed=seed,
        series_splits=series_splits if series_splits is not None else meta.get('series_splits'),
    )
    payload = {
        'text': text_map,
        'audio': audio_map,
        'visual': visual_map,
        'speakers': speakers_map,
        'labels': labels_map,
        'series': series_map,
        'sentences': sentences_map,
        **splits,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(payload, f)
    return {
        'out_path': out_path,
        'train_dialogues': len(splits['train_ids']),
        'valid_dialogues': len(splits['valid_ids']),
        'test_dialogues': len(splits['test_ids']),
        'test_utterances': sum(len(labels_map[vid]) for vid in splits['test_ids']),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', required=True)
    for modality in ('text', 'audio', 'visual'):
        parser.add_argument(f'--{modality}-dir', help='Directory with per-utterance .npy files or dialogue-keyed .pt file')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', help='Build the feature pickle')
    mode.add_argument('--clip-manifest-out', help='Export aligned broadcast video timestamps for extract_features.py clip')
    parser.add_argument('--series-split-json', help='Exact train_series, valid_series, and test_series from the paper runs')
    parser.add_argument('--d-text', type=int, default=768)
    parser.add_argument('--d-audio', type=int, default=1024)
    parser.add_argument('--d-visual', type=int, default=768)
    parser.add_argument('--n-train-series', type=int, default=38)
    parser.add_argument('--n-valid-series', type=int, default=7)
    parser.add_argument('--n-test-series', type=int, default=11)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.out and not all((args.text_dir, args.audio_dir, args.visual_dir)):
        parser.error('--out requires --text-dir, --audio-dir, and --visual-dir')
    return args


def main():
    args = parse_args()
    if args.clip_manifest_out:
        print(json.dumps(write_clip_manifest(args.metadata, args.clip_manifest_out), indent=2))
        return
    series_splits = None
    if args.series_split_json:
        with open(args.series_split_json, encoding='utf-8') as stream:
            series_splits = json.load(stream)
    summary = build_m3ed_pickle(
        args.metadata,
        args.text_dir,
        args.audio_dir,
        args.visual_dir,
        args.out,
        d_text=args.d_text,
        d_audio=args.d_audio,
        d_visual=args.d_visual,
        n_train_series=args.n_train_series,
        n_valid_series=args.n_valid_series,
        n_test_series=args.n_test_series,
        seed=args.seed,
        series_splits=series_splits,
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
