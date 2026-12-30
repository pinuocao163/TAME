import hashlib
import pickle
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def _load_feature_map(path):
    # Older extraction runs saved NumPy arrays in the dialogue-keyed PyTorch file.
    return torch.load(path, map_location='cpu', weights_only=False)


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


def _encode_local_speakers(raw_speakers, n_speakers):
    if isinstance(raw_speakers, np.ndarray) and raw_speakers.ndim == 2:
        raw_speakers = raw_speakers.argmax(axis=1)
    elif isinstance(raw_speakers, list) and len(raw_speakers) > 0 and isinstance(
        raw_speakers[0], (list, tuple, np.ndarray)
    ):
        raw_speakers = np.asarray(raw_speakers).argmax(axis=1)
    table = {}
    qmask = torch.zeros(len(raw_speakers), n_speakers, dtype=torch.float32)
    for i, spk in enumerate(raw_speakers):
        key = str(spk)
        if key not in table:
            table[key] = len(table)
        if table[key] >= n_speakers:
            raise ValueError(f'Dialogue has more than {n_speakers} distinct local speakers')
        qmask[i, table[key]] = 1.0
    return qmask


def _collate_erc_batch(data):
    dat = pd.DataFrame(data)
    out = []
    for i in dat:
        if i < 3:
            out.append(pad_sequence(dat[i]))
        elif i < 6:
            out.append(pad_sequence(dat[i], True))
        else:
            out.append(dat[i].tolist())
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
        return_sentences=False,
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

        self.data_t = _load_feature_map(text_feature_path) if text_feature_path else self.video_text
        self.data_a = _load_feature_map(audio_feature_path) if audio_feature_path else self.video_audio
        self.data_v = _load_feature_map(visual_feature_path) if visual_feature_path else self.video_visual
        self.return_sentences = bool(return_sentences)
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
        item = (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.video_labels[vid])),
            torch.LongTensor(self.video_labels[vid]),
            vid,
        )
        if self.return_sentences:
            sents = [str(s) for s in self.video_sentence[vid]]
            return item + (sents,)
        return item

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        return _collate_erc_batch(data)


class MELDDataset(Dataset):
    def __init__(
        self,
        path,
        text_feature_path=None,
        audio_feature_path=None,
        visual_feature_path=None,
        train=True,
        split=None,
        return_sentences=False,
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

        self.data_t = _load_feature_map(text_feature_path) if text_feature_path else self.video_text
        self.data_a = _load_feature_map(audio_feature_path) if audio_feature_path else self.video_audio
        self.data_v = _load_feature_map(visual_feature_path) if visual_feature_path else self.video_visual
        self.return_sentences = bool(return_sentences)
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
        qmask = _encode_local_speakers(self.video_speakers[vid], n_speakers=9)
        item = (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.video_labels[vid])),
            torch.LongTensor(self.video_labels[vid]),
            vid,
        )
        if self.return_sentences:
            sents = [str(s) for s in self.video_sentence[vid]]
            return item + (sents,)
        return item

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        return _collate_erc_batch(data)


class M3EDDataset(Dataset):
    def __init__(
        self,
        path,
        split='train',
        n_speakers=9,
        seed=42,
        text_feature_path=None,
        audio_feature_path=None,
        visual_feature_path=None,
        return_sentences=False,
    ):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        self.data_t = _load_feature_map(text_feature_path) if text_feature_path else payload['text']
        self.data_a = _load_feature_map(audio_feature_path) if audio_feature_path else payload['audio']
        self.data_v = _load_feature_map(visual_feature_path) if visual_feature_path else payload['visual']
        self.speakers = payload['speakers']
        self.labels = payload['labels']
        self.series = payload.get('series', {})
        self.sentences = payload.get('sentences', {})
        self.n_speakers = n_speakers
        self.return_sentences = bool(return_sentences)
        self.seed = int(seed)

        key_map = {'train': 'train_ids', 'valid': 'valid_ids', 'test': 'test_ids'}
        self.keys = list(payload[key_map[split]])
        self.len = len(self.keys)

    def __getitem__(self, index):
        vid = self.keys[index]
        qmask = _encode_local_speakers(self.speakers[vid], n_speakers=self.n_speakers)
        item = (
            torch.FloatTensor(self.data_t[vid]),
            torch.FloatTensor(self.data_v[vid]),
            torch.FloatTensor(self.data_a[vid]),
            qmask,
            torch.FloatTensor([1] * len(self.labels[vid])),
            torch.LongTensor(self.labels[vid]),
            vid,
        )
        if self.return_sentences:
            sents = [str(s) for s in self.sentences.get(vid, [''] * len(self.labels[vid]))]
            return item + (sents,)
        return item

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        return _collate_erc_batch(data)


class TextERCDataset(Dataset):
    """Text-only dialogue ERC dataset loader for DailyDialog and EmoryNLP."""

    def __init__(
        self,
        path,
        split='train',
        n_speakers=2,
        seed=42,
        text_feature_path=None,
        return_sentences=False,
        use_speakers=True,
        window_size=None,
    ):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        self.data_t = _load_feature_map(text_feature_path) if text_feature_path else payload['text']
        self.speakers = payload['speakers'] if use_speakers else None
        self.labels = payload['labels']
        self.sentences = payload.get('sentences', {})
        self.n_speakers = int(n_speakers)
        self.return_sentences = bool(return_sentences)
        self.seed = int(seed)

        key_map = {'train': 'train_ids', 'valid': 'valid_ids', 'test': 'test_ids'}
        self.keys = list(payload[key_map[split]])
        self.label_names = payload.get('label_names')
        self.windows = None if window_size is None else [
            (key, start, start + window_size)
            for key in self.keys for start in range(0, len(self.labels[key]), window_size)
        ]
        self.len = len(self.keys if self.windows is None else self.windows)

    def __getitem__(self, index):
        vid, start, end = (self.keys[index], 0, None) if self.windows is None else self.windows[index]
        text = torch.FloatTensor(self.data_t[vid][start:end])
        labels = self.labels[vid][start:end]
        n_utts = len(labels)
        dummy = torch.zeros((n_utts, 1), dtype=torch.float32)
        qmask = (_encode_local_speakers(self.speakers[vid][start:end], n_speakers=self.n_speakers)
                 if self.speakers is not None else torch.ones(n_utts, 1))
        item = (
            text,
            dummy,
            dummy,
            qmask,
            torch.FloatTensor([1] * n_utts),
            torch.LongTensor(labels),
            vid if self.windows is None else (vid, start),
        )
        if self.return_sentences:
            sents = [str(s) for s in self.sentences.get(vid, [''] * len(self.labels[vid]))]
            return item + (sents[start:end],)
        return item

    def __len__(self):
        return self.len

    @staticmethod
    def collate_fn(data):
        return _collate_erc_batch(data)


class DailyDialogDataset(TextERCDataset):
    def __init__(self, path, split='train', n_speakers=2, **kwargs):
        super().__init__(path, split=split, n_speakers=n_speakers, **kwargs)


class EmoryNLPDataset(TextERCDataset):
    def __init__(self, path, split='train', n_speakers=9, **kwargs):
        super().__init__(path, split=split, n_speakers=n_speakers, **kwargs)
