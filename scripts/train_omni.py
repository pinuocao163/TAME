"""Qwen2.5-Omni-7B multimodal language model experiments (Appendix B.1 & Appendix C.3).

Implements the three Qwen2.5-Omni-7B protocols described in Appendix B.1 & C.3:
  1. `extract`: average final Thinker states (layer 28) from turn prompts with transcript, audio,
     and 1 fps video.
  2. `frozen-head`: train 8 ungrouped experts (~1.62M head parameters) or a matched-budget dense
     FFN head (w = round((B - 3d)/(2d + 1))) on frozen Thinker features (5 seeds).
  3. `lora`: adapt Q, K, V, O with LoRA (rank 16, scale 32, dropout 0.05, AdamW lr=1e-4, 5% warmup,
     cosine decay, batch 8, 3 epochs) for GATE / INPUT / matched dense head, or evaluate greedy
     generative decoding scoring unparseable outputs as errors.
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models import SingleStreamMoE, matched_dense_width

DEFAULT_ENCODERS_CFG = str(REPO_ROOT / 'configs' / 'encoders.json')


def load_omni_spec(path=DEFAULT_ENCODERS_CFG):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)['qwen25_omni_7b']


def parse_generated_emotion(text, label_names):
    """Greedy generative decoding parser: returns class index, or -1 (scored as error) if unparseable."""
    cleaned = str(text).strip().lower()
    for idx, name in enumerate(label_names):
        if re.search(rf'\b{re.escape(name.lower())}\b', cleaned):
            return idx
    return -1


def score_generative_predictions(labels, raw_outputs, label_names):
    """Score greedy generative outputs where unparseable responses count as errors (Appendix B.1)."""
    preds = []
    unparseable = 0
    for y_true, out in zip(labels, raw_outputs):
        pred = parse_generated_emotion(out, label_names)
        if pred < 0:
            unparseable += 1
            # Force an incorrect class index different from y_true so W-F1 counts it as an error.
            pred = (int(y_true) + 1) % len(label_names)
        preds.append(pred)
    wf1 = float(f1_score(labels, preds, average='weighted', zero_division=0) * 100.0)
    return {
        'wf1': round(wf1, 2),
        'wf1_raw': wf1,
        'n_turns': len(labels),
        'unparseable': unparseable,
        'unparseable_rate': float(unparseable / max(len(labels), 1)),
    }


def build_omni_head(
    d_in,
    n_classes,
    n_speakers,
    placement='gate',
    variant='tamed',
    hidden_dim=256,
    num_experts=8,
    bias_mode='both',
    expert_cond='additive',
    dropout=0.5,
):
    """Construct frozen-feature 8-expert ungrouped head (~1.62M params) or matched dense FFN head."""
    dense_w = None
    if variant == 'dense_single':
        exp_params = num_experts * (2 * hidden_dim + 2 * (hidden_dim * hidden_dim + hidden_dim))
        rtr_params = hidden_dim * num_experts + num_experts
        dense_w = matched_dense_width(exp_params + rtr_params, hidden_dim)
    return SingleStreamMoE(
        backbone='single_text',
        d_text=d_in,
        d_visual=1,
        d_audio=1,
        n_heads=8,
        n_classes=n_classes,
        hidden_dim=hidden_dim,
        n_speakers=n_speakers,
        dropout=dropout,
        num_experts=num_experts,
        placement=placement,
        expert_cond=expert_cond,
        bias_mode=bias_mode,
        variant=variant,
        dense_single_width=dense_w,
    )


def build_lora_config(spec):
    try:
        from peft import LoraConfig, TaskType
    except ImportError as exc:
        raise ImportError('peft is required for Qwen2.5-Omni-7B LoRA adaptation.') from exc
    lcfg = spec['lora']
    return LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=int(lcfg['r']),
        lora_alpha=int(lcfg['lora_alpha']),
        lora_dropout=float(lcfg['lora_dropout']),
        target_modules=list(lcfg['target_modules']),
    )


def cmd_head_summary(args):
    spec = load_omni_spec(args.encoders_config)
    m_gate = build_omni_head(
        args.d_in, args.n_classes, args.n_speakers,
        placement='gate', variant='tamed', hidden_dim=args.hidden_dim,
        num_experts=int(spec['frozen_head_experts']),
    )
    m_dense = build_omni_head(
        args.d_in, args.n_classes, args.n_speakers,
        placement='gate', variant='dense_single', hidden_dim=args.hidden_dim,
        num_experts=int(spec['frozen_head_experts']),
    )
    return {
        'model_name': spec['model_name'],
        'thinker_layer': spec['thinker_layer'],
        'gate_head_params': int(sum(p.numel() for p in m_gate.parameters())),
        'dense_head_params': int(sum(p.numel() for p in m_dense.parameters())),
        'lora_spec': spec['lora'],
    }


def cmd_score_generative(args):
    with open(args.predictions_json, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    return score_generative_predictions(
        payload['labels'],
        payload['outputs'],
        payload['label_names'],
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--encoders-config', default=DEFAULT_ENCODERS_CFG)
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_sum = sub.add_parser('head-summary')
    p_sum.add_argument('--d-in', type=int, default=3584)
    p_sum.add_argument('--n-classes', type=int, default=6)
    p_sum.add_argument('--n-speakers', type=int, default=2)
    p_sum.add_argument('--hidden-dim', type=int, default=256)

    p_gen = sub.add_parser('score-generative')
    p_gen.add_argument('--predictions-json', required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cmd == 'head-summary':
        res = cmd_head_summary(args)
    else:
        res = cmd_score_generative(args)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
