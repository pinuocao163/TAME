import hashlib
import pickle
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def _dialogue_rng(seed, vid):
    digest = hashlib.sha256(f'{int(seed)}:{vid}'.encode('utf-8')).digest()
    return np.random.RandomState(int.from_bytes(digest[:4], 'little'))


def build_permuted_speaker_indices(qmask, dia_len, dialogue_ids, seed, pad_idx):
    spk_idx = torch.argmax(qmask, dim=-1).clone()
    out = spk_idx.clone()
    for b, (length, vid) in enumerate(zip(dia_len, dialogue_ids)):
        n = int(length)
        if n > 1:
            rng = _dialogue_rng(seed, vid)
            perm = torch.as_tensor(rng.permutation(n), dtype=torch.long, device=out.device)
            out[b, :n] = spk_idx[b, perm]
        out[b, n:] = pad_idx
    return out


def apply_speaker_noise(qmask_tensor, noise_rate, n_speakers, rng=None):
    if noise_rate <= 0.0:
        return qmask_tensor
    if rng is None:
        rng = np.random.RandomState(0)
    out = qmask_tensor.clone()
    for i in range(out.size(0)):
        if rng.rand() < noise_rate:
            cur = int(torch.argmax(out[i]).item())
            choices = [s for s in range(n_speakers) if s != cur]
            if choices:
                new_s = choices[rng.randint(len(choices))]
                out[i].zero_()
                out[i, new_s] = 1.0
    return out


class IEMOCAPDataset(Dataset):
    def __init__(
        self,
        path,
        train=True,
        split=None,
        test_session=5,
        text_feature_path=None,
        audio_feature_path=None,
        visual_feature_path=None,
        speaker_noise=0.0,
        seed=42,
    ):
        with open(path, 'rb') as f:
            (
                self.video_ids,
                self.video_speakers,
                self.video_labels,
                self.video_text,
                self.roberta2,
                self.roberta3,
                self.roberta4,
                self.video_audio,
                self.video_visual,
                self.video_sentence,
                self.train_vid,
                self.test_vid,
            ) = pickle.load(f, encoding='latin1')

        self.data_t = torch.load(text_feature_path, map_location='cpu') if text_feature_path else self.video_text
        self.data_a = torch.load(audio_feature_path, map_location='cpu') if audio_feature_path else self.video_audio
        self.data_v = torch.load(visual_feature_path, map_location='cpu') if visual_feature_path else self.video_visual
        self.speaker_noise = float(speaker_noise)
        self.seed = int(seed)

        if split == 'all':
            self.keys = sorted(list(set(self.train_vid) | set(self.test_vid)))
        elif test_session != 5:
            all_vids = sorted(list(set(self.train_vid) | set(self.test_vid)))
            ses_prefix = f'Ses0{int(test_session)}'
            if train:
                self.keys = [v for v in all_vids if not str(v).startswith(ses_prefix)]
            else:
                self.keys = [v for v in all_vids if str(v).startswith(ses_prefix)]
        else:
            self.keys = list(self.train_vid if train else self.test_vid)

        self.len = len(self.keys)

    def __getitem__(self, index):
        vid = self.keys[index]
        qmask = torch.FloatTensor([[1, 0] if x == 'M' else [0, 1] for x in self.video_speakers[vid]])
        if self.speaker_noise > 0.0:
            qmask = apply_speaker_noise(
                qmask, self.speaker_noise, n_speakers=2, rng=_dialogue_rng(self.seed, vid)
            )
        return (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.video_labels[vid])),
            torch.LongTensor(self.video_labels[vid]),
            vid,
        )

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        dat = pd.DataFrame(data)
        return [
            pad_sequence(dat[i]) if i < 3 else pad_sequence(dat[i], True) if i < 6 else dat[i].tolist()
            for i in dat
        ]


class MELDDataset(Dataset):
    def __init__(
        self,
        path,
        text_feature_path=None,
        audio_feature_path=None,
        visual_feature_path=None,
        train=True,
        split=None,
        speaker_noise=0.0,
        seed=42,
    ):
        with open(path, 'rb') as f:
            unpacked = pickle.load(f)
        (
            self.video_ids,
            self.video_speakers,
            self.video_labels,
            self.video_text,
            self.roberta2,
            self.roberta3,
            self.roberta4,
            self.video_audio,
            self.video_visual,
            self.video_sentence,
            self.train_vid,
            self.test_vid,
        ) = unpacked[:12]
        self.valid_vid = unpacked[12] if len(unpacked) > 12 else None

        self.data_t = torch.load(text_feature_path, map_location='cpu') if text_feature_path else self.video_text
        self.data_a = torch.load(audio_feature_path, map_location='cpu') if audio_feature_path else self.video_audio
        self.data_v = torch.load(visual_feature_path, map_location='cpu') if visual_feature_path else self.video_visual
        self.speaker_noise = float(speaker_noise)
        self.seed = int(seed)

        if split == 'valid' and self.valid_vid is not None:
            self.keys = list(self.valid_vid)
        elif split == 'test':
            self.keys = list(self.test_vid)
        elif split == 'train':
            self.keys = list(self.train_vid)
        elif train:
            pool = list(self.train_vid)
            if self.valid_vid is not None:
                seen = set(pool)
                pool.extend([x for x in self.valid_vid if x not in seen])
            self.keys = pool
        else:
            self.keys = list(self.test_vid)

        self.len = len(self.keys)

    def __getitem__(self, index):
        vid = self.keys[index]
        qmask = torch.FloatTensor(self.video_speakers[vid])
        if self.speaker_noise > 0.0:
            qmask = apply_speaker_noise(
                qmask, self.speaker_noise, n_speakers=qmask.size(-1), rng=_dialogue_rng(self.seed, vid)
            )
        return (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.video_labels[vid])),
            torch.LongTensor(self.video_labels[vid]),
            vid,
        )

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        dat = pd.DataFrame(data)
        return [
            pad_sequence(dat[i]) if i < 3 else pad_sequence(dat[i], True) if i < 6 else dat[i].tolist()
            for i in dat
        ]


class M3EDDataset(Dataset):
    def __init__(
        self,
        path,
        split='train',
        n_speakers=9,
        speaker_noise=0.0,
        seed=42,
        text_feature_path=None,
        audio_feature_path=None,
        visual_feature_path=None,
    ):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        self.data_t = torch.load(text_feature_path, map_location='cpu') if text_feature_path else payload['text']
        self.data_a = torch.load(audio_feature_path, map_location='cpu') if audio_feature_path else payload['audio']
        self.data_v = torch.load(visual_feature_path, map_location='cpu') if visual_feature_path else payload['visual']
        self.speakers = payload['speakers']
        self.labels = payload['labels']
        self.series = payload.get('series', {})
        self.n_speakers = n_speakers
        self.speaker_noise = float(speaker_noise)
        self.seed = int(seed)

        key_map = {'train': 'train_ids', 'valid': 'valid_ids', 'test': 'test_ids'}
        self.keys = list(payload[key_map[split]])
        self.len = len(self.keys)

    def __getitem__(self, index):
        vid = self.keys[index]
        spk = self.speakers[vid]
        if isinstance(spk, np.ndarray) and spk.ndim == 2:
            qmask = torch.FloatTensor(spk)
        elif isinstance(spk, list) and len(spk) > 0 and isinstance(spk[0], (list, tuple, np.ndarray)):
            qmask = torch.FloatTensor(spk)
        else:
            qmask = torch.zeros(len(spk), self.n_speakers, dtype=torch.float32)
            for i, s in enumerate(spk):
                qmask[i, int(s) % self.n_speakers] = 1.0
        if self.speaker_noise > 0.0:
            qmask = apply_speaker_noise(
                qmask, self.speaker_noise, n_speakers=self.n_speakers, rng=_dialogue_rng(self.seed, vid)
            )
        return (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.labels[vid])),
            torch.LongTensor(self.labels[vid]),
            vid,
        )

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        dat = pd.DataFrame(data)
        return [
            pad_sequence(dat[i]) if i < 3 else pad_sequence(dat[i], True) if i < 6 else dat[i].tolist()
            for i in dat
        ]
