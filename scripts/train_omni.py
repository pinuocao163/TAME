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
import math
import re
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train import seed_everything
from src.data import _collate_erc_batch, _encode_local_speakers
from src.metrics import wf1_from_counts
from src.models import MaskedNLLLoss, SingleStreamMoE

DEFAULT_ENCODERS_CFG = str(REPO_ROOT / 'configs' / 'encoders.json')


def load_omni_spec(path=DEFAULT_ENCODERS_CFG):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)['qwen25_omni_7b']


def parse_generated_emotion(text, label_names):
    """Greedy generative decoding parser: returns class index, or -1 (scored as error) if unparseable."""
    cleaned = str(text).strip().lower()
    matches = [i for i, name in enumerate(label_names) if re.search(rf'\b{re.escape(name.lower())}\b', cleaned)]
    return matches[0] if len(matches) == 1 else -1


def score_generative_predictions(labels, raw_outputs, label_names):
    """Score greedy generative outputs where unparseable responses count as errors (Appendix B.1)."""
    if len(labels) != len(raw_outputs) or any(not 0 <= label < len(label_names) for label in labels):
        raise ValueError('Each output must have one valid gold class index')
    preds = [parse_generated_emotion(out, label_names) for out in raw_outputs]
    unparseable = preds.count(-1)
    wf1 = wf1_from_counts(labels, preds)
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
    expert_width=None,
):
    """Construct frozen-feature 8-expert ungrouped head (~1.62M params) or matched dense FFN head."""
    if expert_width is None:
        d = hidden_dim
        common = (d_in + 1) * d + (n_speakers + 1) * d + 7 * (d + 1) * d + 2 + (d + 1) * n_classes
        base_bank = num_experts * (4 * d + 1)
        expert_width = max(1, round((1_620_000 - common - base_bank) / (num_experts * (2 * d + 1))))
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
        expert_width=expert_width,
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


class OmniEncoder(torch.nn.Module):
    def __init__(self, model_name, spec, device):
        super().__init__()
        from qwen_omni_utils import process_mm_info
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        self.processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
        dtype = torch.bfloat16 if device.type == 'cuda' else torch.float32
        self.thinker = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype,
        ).to(device)
        self.thinker.requires_grad_(False)
        self.layer = int(spec['thinker_layer'])
        self.fps = float(spec['video_fps'])

        self.process_media = process_mm_info
        self.hidden_size = self.thinker.config.text_config.hidden_size

    def inputs(self, turn, label_names):
        items = [
            {'type': 'audio', 'audio': turn['audio']},
            {'type': 'video', 'video': turn['video'], 'fps': self.fps},
            {'type': 'text', 'text': f"Transcript: {turn['text']}\nChoose one emotion: {', '.join(label_names)}."},
        ]
        prompt = [{'role': 'user', 'content': items}]
        text = self.processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False)
        audio, images, video = self.process_media(prompt, use_audio_in_video=False)
        inputs = self.processor(
            text=text, audio=audio, images=images, videos=video, padding=True,
            return_tensors='pt', use_audio_in_video=False, fps=self.fps,
        ).to(self.thinker.device).to(self.thinker.dtype)
        return inputs

    def embedding(self, turn, label_names):
        inputs = self.inputs(turn, label_names)
        out = self.thinker(**inputs, output_hidden_states=True, use_cache=False, use_audio_in_video=False)
        keep = inputs['attention_mask'][0].bool()
        return out.hidden_states[self.layer][0, keep].float().mean(dim=0)

    def forward(self, dialogues, lengths, device):
        features = [torch.stack([self.embedding(turn, self.label_names) for turn in dialogue[:length]])
                    for dialogue, length in zip(dialogues, lengths)]
        return torch.nn.utils.rnn.pad_sequence(features).to(device)

    def generate(self, turn, label_names):
        inputs = self.inputs(turn, label_names)
        tokens = self.thinker.generate(**inputs, do_sample=False, max_new_tokens=16, use_audio_in_video=False)
        return self.processor.batch_decode(tokens[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)[0]

    def generation_loss(self, turn, label_names):
        inputs = self.inputs(turn, label_names)
        tokenizer = self.processor.tokenizer
        answer = tokenizer(label_names[int(turn['label'])], add_special_tokens=False, return_tensors='pt').input_ids
        answer = answer.to(inputs['input_ids'].device)
        targets = torch.cat((torch.full_like(inputs['input_ids'], -100), answer), dim=1)
        inputs['input_ids'] = torch.cat((inputs['input_ids'], answer), dim=1)
        inputs['attention_mask'] = torch.cat((inputs['attention_mask'], torch.ones_like(answer)), dim=1)
        return self.thinker(**inputs, labels=targets, use_cache=False, use_audio_in_video=False).loss


def load_manifest(path):
    with open(path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    labels = manifest['label_names']
    dialogues = manifest['dialogues']
    if len(labels) < 2 or len({label.casefold() for label in labels}) != len(labels):
        raise ValueError('Omni requires unique emotion labels')
    if len({str(d['dialogue_id']) for d in dialogues}) != len(dialogues):
        raise ValueError('Omni requires unique dialogue IDs')
    for dialogue in dialogues:
        if not dialogue['utterances'] or dialogue['split'] not in ('train', 'valid', 'test'):
            raise ValueError('Each Omni dialogue needs a split and at least one turn')
        if any(not 0 <= int(turn['label']) < len(labels) for turn in dialogue['utterances']):
            raise ValueError(f"Invalid emotion label in dialogue {dialogue['dialogue_id']}")
    return labels, dialogues


def cmd_run(args):
    seed_everything(args.seed)
    spec = load_omni_spec(args.encoders_config)
    labels, dialogues = load_manifest(args.manifest_json)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')
    encoder = None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd != 'frozen-head':
        encoder = OmniEncoder(args.model_name or spec['model_name'], spec, device).eval()
        encoder.label_names = labels

    if args.cmd == 'extract':
        with torch.no_grad():
            features = {
                str(d['dialogue_id']): torch.stack([encoder.embedding(turn, labels).cpu() for turn in d['utterances']])
                for d in dialogues
            }
        torch.save(features, out)
        return {'out': str(out), 'dialogues': len(features), 'dim': encoder.hidden_size}

    if args.cmd == 'generate':
        if args.adapter:
            from peft import inject_adapter_in_model, set_peft_model_state_dict
            inject_adapter_in_model(build_lora_config(spec), encoder.thinker)
            adapter = torch.load(args.adapter, map_location='cpu', weights_only=True)
            set_peft_model_state_dict(encoder.thinker, adapter)
            encoder.eval()
        turns = [turn for d in dialogues if d['split'] == 'test' for turn in d['utterances']]
        with torch.no_grad():
            outputs = [encoder.generate(turn, labels) for turn in turns]
        gold = [int(turn['label']) for turn in turns]
        out.write_text(json.dumps({'labels': gold, 'outputs': outputs, 'label_names': labels}, indent=2), encoding='utf-8')
        return score_generative_predictions(gold, outputs, labels)

    if args.cmd == 'lora':
        from peft import get_peft_model_state_dict, inject_adapter_in_model

        inject_adapter_in_model(build_lora_config(spec), encoder.thinker)
        encoder.thinker.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        hidden_size = encoder.hidden_size
        settings = spec['lora']
        features = None
    else:
        features = torch.load(args.features, map_location='cpu', weights_only=False)
        hidden_size = next(iter(features.values())).shape[1]
        settings = {'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'warmup_ratio': 0.0}

    def as_example(dialogue):
        vid = str(dialogue['dialogue_id'])
        turns = dialogue['utterances']
        dummy = torch.zeros(len(turns), 1)
        text = torch.as_tensor(features[vid], dtype=torch.float32) if features is not None else dummy
        if features is not None and text.shape != (len(turns), hidden_size):
            raise ValueError(f'Omni features do not match dialogue {vid!r}')
        speakers = _encode_local_speakers([turn['speaker'] for turn in turns], args.n_speakers)
        return (text, dummy, dummy, speakers, torch.ones(len(turns)),
                torch.tensor([int(turn['label']) for turn in turns]), vid, turns)

    splits = {split: [d for d in dialogues if d['split'] == split] for split in ('train', 'valid', 'test')}
    if not all(splits.values()):
        raise ValueError('Omni training requires nonempty train, valid and test splits')
    head = None
    generative = args.cmd == 'lora' and args.generative
    if not generative:
        head = build_omni_head(
            hidden_size, len(labels), args.n_speakers, placement=args.placement,
            variant='dense_single' if args.head == 'dense' else 'tamed',
            num_experts=int(spec['frozen_head_experts']), expert_width=args.expert_width,
        ).to(device)
        head.text_encoder = encoder
    model = encoder if generative else head
    criterion = MaskedNLLLoss()
    batch_size = int(settings['batch_size'])
    train = DataLoader(splits['train'], batch_size=batch_size, shuffle=True, collate_fn=list)
    optimizer_class = torch.optim.AdamW if args.cmd == 'lora' else torch.optim.Adam
    optimizer = optimizer_class((param for param in model.parameters() if param.requires_grad), lr=float(settings['lr']))
    steps = int(settings['epochs']) * len(train)
    warmup = math.ceil(steps * float(settings['warmup_ratio']))
    scheduler = None
    if args.cmd == 'lora':
        from transformers import get_cosine_schedule_with_warmup

        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup, steps)

    def head_batch(batch):
        text, visual, audio, speakers, mask, target, _, turns = _collate_erc_batch([as_example(d) for d in batch])
        lengths = mask.sum(dim=1).long().tolist()
        _, lp, probs, balance, _, _ = head(
            text.to(device), visual.to(device), audio.to(device), mask.to(device), speakers.to(device), lengths,
            raw_sentences=turns if encoder is not None else None,
        )
        valid = mask.bool()
        return (criterion(lp.flatten(0, 1), target.flatten().to(device), mask.flatten().to(device)) + 1e-4 * balance,
                target[valid].tolist(), probs.detach().argmax(dim=-1).cpu()[valid].tolist())

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        gold, predictions = [], []
        if generative:
            for dialogue in splits[split]:
                for turn in dialogue['utterances']:
                    gold.append(int(turn['label']))
                    predictions.append(parse_generated_emotion(encoder.generate(turn, labels), labels))
        else:
            for batch in DataLoader(splits[split], batch_size=batch_size, collate_fn=list):
                _, batch_gold, batch_preds = head_batch(batch)
                gold.extend(batch_gold)
                predictions.extend(batch_preds)
        return wf1_from_counts(gold, predictions)

    best_score, best_epoch = -1.0, 0
    for epoch in range(1, int(settings['epochs']) + 1):
        model.train()
        for batch in train:
            optimizer.zero_grad()
            if generative:
                turns = [turn for dialogue in batch for turn in dialogue['utterances']]
                for turn in turns:
                    (encoder.generation_loss(turn, labels) / len(turns)).backward()
            else:
                loss, _, _ = head_batch(batch)
                loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        score = evaluate('valid')
        if score > best_score:
            best_score, best_epoch = score, epoch
            best = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}

    model.load_state_dict(best, strict=False)
    state = {name: param for name, param in best.items() if not name.startswith('text_encoder.')}
    if encoder is not None:
        adapter = {key: value.detach().cpu() for key, value in get_peft_model_state_dict(encoder.thinker).items()}
        if generative:
            state = adapter
        else:
            state = {'head': state, 'adapter': adapter}
    torch.save(state, out)
    summary = {'out': str(out), 'seed': args.seed, 'best_epoch': best_epoch,
               'valid_wf1': best_score, 'test_wf1': evaluate('test')}
    out.with_name(f'{out.stem}_scores.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def cmd_head_summary(args):
    spec = load_omni_spec(args.encoders_config)
    m_gate = build_omni_head(
        args.d_in, args.n_classes, args.n_speakers,
        placement='gate', variant='tamed', hidden_dim=args.hidden_dim,
        num_experts=int(spec['frozen_head_experts']), expert_width=args.expert_width,
    )
    m_dense = build_omni_head(
        args.d_in, args.n_classes, args.n_speakers,
        placement='gate', variant='dense_single', hidden_dim=args.hidden_dim,
        num_experts=int(spec['frozen_head_experts']), expert_width=args.expert_width,
    )
    return {
        'model_name': spec['model_name'],
        'thinker_layer': spec['thinker_layer'],
        'gate_head_params': int(sum(p.numel() for p in m_gate.parameters())),
        'dense_head_params': int(sum(p.numel() for p in m_dense.parameters())),
        'expert_hidden_width': m_gate.moe_layer.experts[0].w_1.out_features,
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
    p_sum.add_argument('--expert-width', type=int)

    p_gen = sub.add_parser('score-generative')
    p_gen.add_argument('--predictions-json', required=True)

    for name in ('extract', 'frozen-head', 'lora', 'generate'):
        run = sub.add_parser(name)
        run.add_argument('--manifest-json', required=True)
        run.add_argument('--out', required=True)
        run.add_argument('--model-name')
        run.add_argument('--no-cuda', action='store_true')
        run.add_argument('--seed', type=int, default=42)
        if name in ('frozen-head', 'lora'):
            run.add_argument('--head', choices=('moe', 'dense'), default='moe')
            run.add_argument('--placement', choices=('gate', 'input', 'joint'), default='gate')
            run.add_argument('--n-speakers', type=int, required=True)
            run.add_argument('--expert-width', type=int)
        if name == 'frozen-head':
            run.add_argument('--features', required=True)
            run.add_argument('--epochs', type=int, required=True)
            run.add_argument('--batch-size', type=int, required=True)
            run.add_argument('--lr', type=float, required=True)
        elif name == 'lora':
            run.add_argument('--generative', action='store_true')
        elif name == 'generate':
            run.add_argument('--adapter')
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cmd == 'head-summary':
        res = cmd_head_summary(args)
    elif args.cmd == 'score-generative':
        res = cmd_score_generative(args)
    else:
        res = cmd_run(args)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
