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


def split_by_series(series_to_dialogues, n_train=38, n_valid=7, n_test=11, seed=42):
    all_series = sorted(series_to_dialogues.keys())
    if len(all_series) != n_train + n_valid + n_test:
        raise ValueError(f'Expected {n_train + n_valid + n_test} series, found {len(all_series)}')
    rng = np.random.RandomState(seed)
    perm = list(all_series)
    rng.shuffle(perm)
    train_s = set(perm[:n_train])
    valid_s = set(perm[n_train:n_train + n_valid])
    test_s = set(perm[n_train + n_valid:])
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
        if end < start or start < -tolerance_sec or end > video_duration + tolerance_sec:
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
):
    with open(metadata_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    series_to_dlgs = {}
    text_map, audio_map, visual_map = {}, {}, {}
    speakers_map, labels_map, series_map = {}, {}, {}

    for dlg in meta['dialogues']:
        vid = str(dlg['dialogue_id'])
        series = str(dlg['series_id'])
        series_to_dlgs.setdefault(series, []).append(vid)
        series_map[vid] = series

        utts = dlg['utterances']
        spk_table = {}
        spks, labs = [], []
        t_rows, a_rows, v_rows = [], [], []
        for u in utts:
            uid = str(u['utt_id'])
            sname = str(u['speaker'])
            if sname not in spk_table:
                spk_table[sname] = len(spk_table)
            spks.append(spk_table[sname])
            labs.append(resolve_primary_label(u['emotion']))

            t_path = os.path.join(text_dir, f'{uid}.npy')
            a_path = os.path.join(audio_dir, f'{uid}.npy')
            v_path = os.path.join(visual_dir, f'{uid}.npy')
            t_rows.append(np.load(t_path) if os.path.exists(t_path) else np.zeros(d_text, dtype=np.float32))
            a_rows.append(np.load(a_path) if os.path.exists(a_path) else np.zeros(d_audio, dtype=np.float32))
            v_rows.append(np.load(v_path) if os.path.exists(v_path) else np.zeros(d_visual, dtype=np.float32))

        text_map[vid] = np.asarray(t_rows, dtype=np.float32)
        audio_map[vid] = np.asarray(a_rows, dtype=np.float32)
        visual_map[vid] = np.asarray(v_rows, dtype=np.float32)
        speakers_map[vid] = spks
        labels_map[vid] = labs

    splits = split_by_series(
        series_to_dlgs,
        n_train=n_train_series,
        n_valid=n_valid_series,
        n_test=n_test_series,
        seed=seed,
    )
    payload = {
        'text': text_map,
        'audio': audio_map,
        'visual': visual_map,
        'speakers': speakers_map,
        'labels': labels_map,
        'series': series_map,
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
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--text-dir', required=True)
    parser.add_argument('--audio-dir', required=True)
    parser.add_argument('--visual-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--d-text', type=int, default=768)
    parser.add_argument('--d-audio', type=int, default=1024)
    parser.add_argument('--d-visual', type=int, default=768)
    parser.add_argument('--n-train-series', type=int, default=38)
    parser.add_argument('--n-valid-series', type=int, default=7)
    parser.add_argument('--n-test-series', type=int, default=11)
    parser.add_argument('--seed', type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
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
    )
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
