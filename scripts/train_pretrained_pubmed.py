"""Unmodified pretrained-model PubMed RCT experiments (Table 4 & Appendix D.4-D.5).

Implements both unmodified pretrained Transformer evaluations on PubMed RCT 20k:
  1. `roberta-input-mask`: Unmodified RoBERTa-Large with its top two encoder layers trainable.
     The K=4 pathways are the four neighboring sentences around the target sentence
     (`prev_2`, `prev_1`, `next_1`, `next_2`), removed by masking them in the input.
  2. `qwen-layer-groups`: Unmodified decoder-only Qwen2.5-1.5B with its top two decoder layers
     trainable. The K=4 native pathways are four groups of seven consecutive layers
     (`L1-7`, `L8-14`, `L15-21`, `L22-28`); removing a group cuts attention from the current
     sentence's tokens to preceding sentences' tokens in those layers via a per-layer 4D causal
     attention mask. All model parameters remain in use, so both structural conditions pass
     (Table 14).

Data manifest format (`--manifest-json`):
  JSON list (or dict with `train`/`valid`/`test` lists) of abstracts, where each abstract has:
    {"id": "<abstract_id>", "split": "train"|"valid"|"test",
     "sentences": ["sent 0", "sent 1", ...], "labels": [0, 2, ...]}
"""
import argparse
import copy
import json
import os
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics import inspect_structural_check

ROBERTA_PATHWAYS = ('prev_2', 'prev_1', 'next_1', 'next_2')
QWEN_LAYER_GROUPS = {
    'L1-7': tuple(range(0, 7)),
    'L8-14': tuple(range(7, 14)),
    'L15-21': tuple(range(14, 21)),
    'L22-28': tuple(range(21, 28)),
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_roberta_window(sentences, idx, removed=(), mask_token='<mask>'):
    """Format a target sentence with its four neighboring-sentence pathways (prev_2, prev_1, next_1, next_2)."""
    removed_set = set(removed)
    offsets = {'prev_2': -2, 'prev_1': -1, 'next_1': 1, 'next_2': 2}
    left, right = [], []
    for key in ('prev_2', 'prev_1'):
        pos = idx + offsets[key]
        if 0 <= pos < len(sentences):
            left.append(mask_token if key in removed_set else sentences[pos])
    for key in ('next_1', 'next_2'):
        pos = idx + offsets[key]
        if 0 <= pos < len(sentences):
            right.append(mask_token if key in removed_set else sentences[pos])
    return ' '.join(left), sentences[idx], ' '.join(right)


def build_qwen_cut_causal_mask(attention_mask, target_start_indices, dtype=torch.float32):
    """Build a 4D additive causal mask [B, 1, L, L] that cuts attention from target-sentence
    tokens (query >= target_start_indices[b]) to preceding-sentence tokens (key < target_start_indices[b])."""
    bsz, seq_len = attention_mask.shape
    device = attention_mask.device
    min_val = torch.finfo(dtype).min
    causal = torch.triu(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1)
    mask = causal.unsqueeze(0).expand(bsz, seq_len, seq_len).clone()
    pad = attention_mask.eq(0)
    mask = mask | pad.unsqueeze(1)

    q_idx = torch.arange(seq_len, device=device).view(1, seq_len, 1)
    k_idx = torch.arange(seq_len, device=device).view(1, 1, seq_len)
    starts = torch.as_tensor(target_start_indices, device=device, dtype=torch.long).view(bsz, 1, 1)
    cut_context = (q_idx >= starts) & (k_idx < starts)
    mask = mask | cut_context

    # Guard padded query rows so softmax never encounters an all-masked row.
    all_masked = mask.all(dim=-1, keepdim=True)
    if all_masked.any():
        eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
        mask = torch.where(all_masked, ~eye, mask)

    out = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    return out.masked_fill(mask.unsqueeze(1), min_val)


class RoBERTaInputMaskClassifier(nn.Module):
    """Unmodified RoBERTa-Large with top-k encoder layers trainable (Table 4 & Appendix D.5)."""

    def __init__(self, model_name='roberta-large', n_classes=5, top_layers=2, dropout=0.1, encoder=None):
        super().__init__()
        if encoder is None:
            from transformers import AutoModel
            encoder = AutoModel.from_pretrained(model_name)
        self.encoder = encoder
        self.hidden_size = int(self.encoder.config.hidden_size)
        for p in self.encoder.parameters():
            p.requires_grad = False
        blocks = self.encoder.encoder.layer
        for block in blocks[-int(top_layers):]:
            for p in block.parameters():
                p.requires_grad = True
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, n_classes)

    def iter_moe_layers(self):
        return iter(())

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(hidden))


class QwenContextMaskClassifier(nn.Module):
    """Unmodified Qwen2.5-1.5B with top-k decoder layers trainable and native layer-group
    context-attention cutting (Table 4 & Appendix D.4)."""

    def __init__(
        self,
        model_name='Qwen/Qwen2.5-1.5B',
        n_classes=5,
        top_layers=2,
        dropout=0.1,
        cut_groups=(),
        layer_groups=None,
        backbone=None,
    ):
        super().__init__()
        if backbone is None:
            from transformers import AutoModel
            backbone = AutoModel.from_pretrained(model_name)
        self.backbone = backbone
        self.hidden_size = int(self.backbone.config.hidden_size)
        self.layer_groups = dict(QWEN_LAYER_GROUPS if layer_groups is None else layer_groups)
        self.cut_groups = tuple(cut_groups)
        self._override_cut_groups = None
        self._active_cut_mask = None

        for p in self.backbone.parameters():
            p.requires_grad = False
        blocks = self.backbone.layers
        for block in blocks[-int(top_layers):]:
            for p in block.parameters():
                p.requires_grad = True

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.hidden_size, n_classes)
        self._hooks = []
        for layer_idx, block in enumerate(blocks):
            self._hooks.append(block.register_forward_pre_hook(self._make_layer_hook(layer_idx), with_kwargs=True))

    def iter_moe_layers(self):
        return iter(())

    def set_cut_override(self, cut_groups=None):
        self._override_cut_groups = None if cut_groups is None else tuple(cut_groups)

    def clear_cut_override(self):
        self._override_cut_groups = None

    def _active_cut_layers(self):
        groups = self.cut_groups if self._override_cut_groups is None else self._override_cut_groups
        layers = set()
        for g in groups:
            if g not in self.layer_groups:
                raise ValueError(f'Unknown Qwen layer group {g!r}; expected one of {tuple(self.layer_groups)}')
            layers.update(self.layer_groups[g])
        return layers

    def _make_layer_hook(self, layer_idx):
        def _pre_hook(_module, args, kwargs):
            if self._active_cut_mask is not None and layer_idx in self._active_cut_layers():
                kwargs = dict(kwargs)
                if 'attention_mask' in kwargs or len(args) < 2:
                    kwargs['attention_mask'] = self._active_cut_mask
                    return args, kwargs
                args_list = list(args)
                args_list[1] = self._active_cut_mask
                return tuple(args_list), kwargs
            return args, kwargs
        return _pre_hook

    def forward(self, input_ids, attention_mask, target_start_indices):
        dtype = next(self.backbone.parameters()).dtype
        self._active_cut_mask = (
            build_qwen_cut_causal_mask(attention_mask, target_start_indices, dtype=dtype)
            if self._active_cut_layers()
            else None
        )
        try:
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        finally:
            self._active_cut_mask = None
        last_idx = attention_mask.sum(dim=1).long().clamp_min(1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
        return self.classifier(self.dropout(pooled.float()))


class PubMedSentenceDataset(Dataset):
    def __init__(self, abstracts, mode, tokenizer, max_length=384, removed=()):
        self.mode = mode
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.removed = tuple(removed)
        self.items = []
        for ab in abstracts:
            sents = ab['sentences']
            labels = ab['labels']
            for idx, label in enumerate(labels):
                self.items.append((str(ab['id']), idx, sents, int(label)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ab_id, idx, sents, label = self.items[i]
        if self.mode == 'roberta-input-mask':
            mask_tok = self.tokenizer.mask_token or '<mask>'
            sep_tok = self.tokenizer.sep_token or '</s>'
            left, cur, right = format_roberta_window(sents, idx, removed=self.removed, mask_token=mask_tok)
            ctx = f' {sep_tok} '.join((left, right)).strip()
            enc = self.tokenizer(cur, ctx, truncation=True, max_length=self.max_length)
            return {'ab_id': ab_id, 'sent_idx': idx, 'input_ids': enc['input_ids'],
                    'attention_mask': enc['attention_mask'], 'target_start': 0, 'label': label}
        prefix = ' '.join(sents[:idx])
        cur = sents[idx]
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False)['input_ids'] if prefix else []
        cur_ids = self.tokenizer((' ' if prefix else '') + cur, add_special_tokens=False)['input_ids']
        bos = [self.tokenizer.bos_token_id] if self.tokenizer.bos_token_id is not None else []
        budget = max(1, self.max_length - len(bos) - len(cur_ids))
        prefix_ids = prefix_ids[-budget:]
        ids = (bos + prefix_ids + cur_ids)[:self.max_length]
        target_start = min(len(bos) + len(prefix_ids), max(0, len(ids) - 1))
        return {'ab_id': ab_id, 'sent_idx': idx, 'input_ids': ids,
                'attention_mask': [1] * len(ids), 'target_start': target_start, 'label': label}


def make_collate(pad_id):
    def _collate(batch):
        max_len = max(len(x['input_ids']) for x in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        target_starts = torch.zeros(len(batch), dtype=torch.long)
        labels = torch.zeros(len(batch), dtype=torch.long)
        meta = []
        for i, item in enumerate(batch):
            n = len(item['input_ids'])
            input_ids[i, :n] = torch.tensor(item['input_ids'], dtype=torch.long)
            attn_mask[i, :n] = torch.tensor(item['attention_mask'], dtype=torch.long)
            target_starts[i] = item['target_start']
            labels[i] = item['label']
            meta.append((item['ab_id'], item['sent_idx']))
        return input_ids, attn_mask, target_starts, labels, meta
    return _collate


def load_abstracts(manifest_path):
    raw = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if isinstance(raw, dict) and {'train', 'valid', 'test'} <= raw.keys():
        return raw['train'], raw['valid'], raw['test']
    return (
        [x for x in raw if x['split'] == 'train'],
        [x for x in raw if x['split'] in ('valid', 'dev')],
        [x for x in raw if x['split'] == 'test'],
    )


def run_eval(model, loader, mode, device, collect_dialogues=False):
    model.eval()
    preds, labels, probs_list = [], [], []
    by_abstract = {}
    with torch.no_grad():
        for input_ids, attn_mask, target_starts, y, meta in loader:
            input_ids, attn_mask, y = input_ids.to(device), attn_mask.to(device), y.to(device)
            logits = model(input_ids, attn_mask) if mode == 'roberta-input-mask' else model(input_ids, attn_mask, target_starts)
            prob = F.softmax(logits, dim=-1).cpu().numpy()
            pred = prob.argmax(axis=-1)
            y_np = y.cpu().numpy()
            preds.append(pred)
            labels.append(y_np)
            probs_list.append(prob)
            if collect_dialogues:
                for (ab_id, s_idx), lbl, prd, prb in zip(meta, y_np, pred, prob):
                    by_abstract.setdefault(ab_id, []).append((s_idx, int(lbl), int(prd), prb.tolist()))
    y_true = np.concatenate(labels)
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs_list)
    wf1 = float(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100.0)
    mf1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0) * 100.0)
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    ce = float(-np.mean(np.log(np.clip(y_prob[np.arange(len(y_true)), y_true], 1e-12, 1.0))))
    records = []
    if collect_dialogues:
        for ab_id, rows in sorted(by_abstract.items()):
            rows.sort(key=lambda r: r[0])
            records.append({
                'id': ab_id,
                'labels': [r[1] for r in rows],
                'preds': [r[2] for r in rows],
                'probs': [r[3] for r in rows],
                'speakers': [0] * len(rows),
            })
    return {'wf1': round(wf1, 2), 'wf1_raw': wf1, 'mf1_raw': mf1, 'acc_raw': acc, 'ce_nats': ce, 'dialogues': records}


def parse_args():
    p = argparse.ArgumentParser(description='Unmodified RoBERTa-Large / Qwen2.5-1.5B PubMed RCT experiments (Table 4)')
    p.add_argument('--mode', required=True, choices=['roberta-input-mask', 'qwen-layer-groups'])
    p.add_argument('--manifest-json', required=True, help='PubMed RCT abstracts JSON manifest')
    p.add_argument('--model-name', default=None, help='HuggingFace model ID (default: roberta-large or Qwen/Qwen2.5-1.5B)')
    p.add_argument('--top-layers', type=int, default=2)
    p.add_argument('--removed', nargs='*', default=[], help='Removed pathways (prev_2 prev_1 next_1 next_2 or L1-7 L8-14 L15-21 L22-28)')
    p.add_argument('--eval-removed', nargs='*', default=None, help='Fixed-weight ablation pathways when --eval-only is set')
    p.add_argument('--max-length', type=int, default=384)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=5)
    p.add_argument('--lr', type=float, default=2e-5)
    p.add_argument('--weight-decay', type=float, default=1e-2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--no-cuda', action='store_true')
    p.add_argument('--output-dir', default='results')
    p.add_argument('--run-name', required=True)
    p.add_argument('--save-ckpt', action='store_true')
    p.add_argument('--load-ckpt', default=None)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--eval-valid', action='store_true')
    p.add_argument('--valid-only', action='store_true')
    p.add_argument('--save-dialogues', action='store_true')
    p.add_argument('--structural-check', action='store_true', help='Run pre-training structural check and exit')
    return p.parse_args()


def main():
    args = parse_args()
    model_name = args.model_name or ('roberta-large' if args.mode == 'roberta-input-mask' else 'Qwen/Qwen2.5-1.5B')
    valid_names = ROBERTA_PATHWAYS if args.mode == 'roberta-input-mask' else tuple(QWEN_LAYER_GROUPS)
    for group in (args.removed, args.eval_removed or []):
        if any(k not in valid_names for k in group):
            raise ValueError(f'Pathways for {args.mode} must be in {valid_names}')

    if args.structural_check:
        if args.mode == 'roberta-input-mask':
            intact = RoBERTaInputMaskClassifier(model_name, top_layers=args.top_layers)
            retrained = {k: RoBERTaInputMaskClassifier(model_name, top_layers=args.top_layers, encoder=intact.encoder)
                         for k in (*ROBERTA_PATHWAYS, 'all')}
        else:
            intact = QwenContextMaskClassifier(model_name, top_layers=args.top_layers)
            retrained = {k: QwenContextMaskClassifier(model_name, top_layers=args.top_layers, cut_groups=(k,), backbone=intact.backbone)
                         for k in QWEN_LAYER_GROUPS}
            retrained['all'] = QwenContextMaskClassifier(
                model_name, top_layers=args.top_layers, cut_groups=tuple(QWEN_LAYER_GROUPS), backbone=intact.backbone
            )
        print(json.dumps(inspect_structural_check(intact, retrained_models=retrained, removal_kind=args.mode), indent=2))
        return

    from transformers import AutoTokenizer

    seed_everything(args.seed)
    device = torch.device('cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    collate = make_collate(tokenizer.pad_token_id)

    train_abs, valid_abs, test_abs = load_abstracts(args.manifest_json)
    active_removed = tuple(args.eval_removed) if (args.eval_only and args.eval_removed is not None) else tuple(args.removed)
    train_ds = PubMedSentenceDataset(train_abs, args.mode, tokenizer, args.max_length, removed=args.removed)
    valid_ds = PubMedSentenceDataset(valid_abs, args.mode, tokenizer, args.max_length, removed=active_removed)
    test_ds = PubMedSentenceDataset(test_abs, args.mode, tokenizer, args.max_length, removed=active_removed)

    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=gen)
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    if args.mode == 'roberta-input-mask':
        model = RoBERTaInputMaskClassifier(model_name, top_layers=args.top_layers).to(device)
    else:
        model = QwenContextMaskClassifier(model_name, top_layers=args.top_layers, cut_groups=args.removed).to(device)

    if args.load_ckpt:
        state = torch.load(args.load_ckpt, map_location=device)
        model.load_state_dict(state, strict=True)

    best_epoch, best_valid = 0, -1.0
    if not args.eval_only:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)
        best_state = copy.deepcopy(model.state_dict())
        for epoch in range(1, args.epochs + 1):
            model.train()
            for input_ids, attn_mask, target_starts, y, _ in train_loader:
                opt.zero_grad()
                input_ids, attn_mask, y = input_ids.to(device), attn_mask.to(device), y.to(device)
                logits = model(input_ids, attn_mask) if args.mode == 'roberta-input-mask' else model(input_ids, attn_mask, target_starts)
                F.cross_entropy(logits, y).backward()
                opt.step()
            val_res = run_eval(model, valid_loader, args.mode, device)
            if val_res['wf1_raw'] > best_valid:
                best_valid, best_epoch = val_res['wf1_raw'], epoch
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)

    if args.save_ckpt and not args.eval_only:
        torch.save(model.state_dict(), Path(args.output_dir) / f'{args.run_name}.pt')

    if args.mode == 'qwen-layer-groups' and args.eval_only and args.eval_removed is not None:
        model.set_cut_override(args.eval_removed)

    val_eval = run_eval(model, valid_loader, args.mode, device, collect_dialogues=args.save_dialogues) if (args.eval_valid or args.valid_only) else None
    test_eval = {} if args.valid_only else run_eval(model, test_loader, args.mode, device, collect_dialogues=args.save_dialogues)
    if args.mode == 'qwen-layer-groups':
        model.clear_cut_override()

    if args.save_dialogues:
        if test_eval:
            with open(Path(args.output_dir) / f'{args.run_name}_dialogues.pk', 'wb') as f:
                pickle.dump(test_eval['dialogues'], f)
        if val_eval is not None:
            with open(Path(args.output_dir) / f'{args.run_name}_valid_dialogues.pk', 'wb') as f:
                pickle.dump(val_eval['dialogues'], f)

    summary = {
        'run': args.run_name, 'mode': args.mode, 'model_name': model_name, 'seed': args.seed,
        'removed': list(active_removed), 'best_epoch': best_epoch,
        'valid_wf1': val_eval['wf1'] if val_eval else None,
        'valid_wf1_raw': val_eval['wf1_raw'] if val_eval else None,
        'test_wf1': test_eval.get('wf1'), 'test_wf1_raw': test_eval.get('wf1_raw'),
        'test_mf1_raw': test_eval.get('mf1_raw'), 'test_acc_raw': test_eval.get('acc_raw'),
        'test_ce_nats': test_eval.get('ce_nats'),
    }
    (Path(args.output_dir) / f'{args.run_name}.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
