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
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import (
    DailyDialogDataset,
    EmoryNLPDataset,
    IEMOCAPDataset,
    M3EDDataset,
    MELDDataset,
    build_permuted_speaker_indices,
)
from src.models import (
    DialogueActTransformer,
    MaskedEvidentialLoss,
    MaskedKLDivLoss,
    MaskedNLLLoss,
    SingleStreamMoE,
    TAMEDModel,
    UnfrozenTextEncoder,
)
from src.metrics import entity_f1_from_windows


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compute_calibration_metrics(probs, labels, n_bins=15):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.shape[0] == 0:
        return {'ece': 0.0, 'nll': 0.0, 'brier': 0.0}
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else (confidences >= lo) & (confidences <= hi)
        if np.any(in_bin):
            ece += np.mean(in_bin) * abs(np.mean(accuracies[in_bin]) - np.mean(confidences[in_bin]))
    true_probs = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    nll = float(-np.mean(np.log(true_probs)))
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    return {'ece': float(ece), 'nll': nll, 'brier': brier}


def get_train_valid_sampler(trainset, valid_ratio=0.1, seed=42):
    size = len(trainset)
    idx = sorted(range(size), key=lambda i: str(trainset.keys[i]))
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)
    split = int(valid_ratio * size)
    return SubsetRandomSampler(idx[split:]), idx[:split]


def build_loaders(args, ds_cfg):
    data_path = args.data_path or os.path.join(args.data_dir, ds_cfg['pickle_name'])
    batch_size = args.batch_size
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    ret_sents = args.unfreeze_text_encoder

    if args.dataset == 'IEMOCAP':
        trainset = IEMOCAPDataset(
            data_path,
            train=True,
            test_session=args.test_session,
            text_feature_path=args.text_features,
            audio_feature_path=args.audio_features,
            visual_feature_path=args.visual_features,
            return_sentences=ret_sents,
            seed=args.seed,
        )
        testset = IEMOCAPDataset(
            data_path,
            train=False,
            test_session=args.test_session,
            text_feature_path=args.text_features,
            audio_feature_path=args.audio_features,
            visual_feature_path=args.visual_features,
            return_sentences=ret_sents,
            seed=args.seed,
        )
        train_sampler, valid_sampler = get_train_valid_sampler(trainset, args.valid_ratio, args.seed)
        train_loader = DataLoader(
            trainset, batch_size=batch_size, sampler=train_sampler, collate_fn=trainset.collate_fn, generator=gen
        )
        valid_loader = DataLoader(
            trainset, batch_size=batch_size, sampler=valid_sampler, collate_fn=trainset.collate_fn
        )
        test_loader = DataLoader(
            testset, batch_size=batch_size, shuffle=False, collate_fn=testset.collate_fn
        )
        return train_loader, valid_loader, test_loader

    if args.dataset == 'MELD':
        if args.meld_split == 'MELD-P':
            trainset = MELDDataset(
                data_path,
                text_feature_path=args.text_features,
                audio_feature_path=args.audio_features,
                visual_feature_path=args.visual_features,
                train=True,
                split=None,
                return_sentences=ret_sents,
                seed=args.seed,
            )
            testset = MELDDataset(
                data_path,
                text_feature_path=args.text_features,
                audio_feature_path=args.audio_features,
                visual_feature_path=args.visual_features,
                train=False,
                split='test',
                return_sentences=ret_sents,
                seed=args.seed,
            )
            train_sampler, valid_sampler = get_train_valid_sampler(trainset, args.valid_ratio, args.seed)
            train_loader = DataLoader(
                trainset, batch_size=batch_size, sampler=train_sampler, collate_fn=trainset.collate_fn, generator=gen
            )
            valid_loader = DataLoader(
                trainset, batch_size=batch_size, sampler=valid_sampler, collate_fn=trainset.collate_fn
            )
            test_loader = DataLoader(
                testset, batch_size=batch_size, shuffle=False, collate_fn=testset.collate_fn
            )
            return train_loader, valid_loader, test_loader

        trainset = MELDDataset(
            data_path,
            text_feature_path=args.text_features,
            audio_feature_path=args.audio_features,
            visual_feature_path=args.visual_features,
            train=True,
            split='train',
            return_sentences=ret_sents,
            seed=args.seed,
        )
        testset = MELDDataset(
            data_path,
            text_feature_path=args.text_features,
            audio_feature_path=args.audio_features,
            visual_feature_path=args.visual_features,
            train=False,
            split='test',
            return_sentences=ret_sents,
            seed=args.seed,
        )
        if trainset.valid_vid is not None and len(trainset.valid_vid) > 0:
            validset = MELDDataset(
                data_path,
                text_feature_path=args.text_features,
                audio_feature_path=args.audio_features,
                visual_feature_path=args.visual_features,
                train=False,
                split='valid',
                return_sentences=ret_sents,
                seed=args.seed,
            )
            train_loader = DataLoader(
                trainset, batch_size=batch_size, shuffle=True, collate_fn=trainset.collate_fn, generator=gen
            )
            valid_loader = DataLoader(
                validset, batch_size=batch_size, shuffle=False, collate_fn=validset.collate_fn
            )
        else:
            raise ValueError(f'{args.meld_split} requires the fixed validation dialogue IDs in the feature pickle')
        test_loader = DataLoader(
            testset, batch_size=batch_size, shuffle=False, collate_fn=testset.collate_fn
        )
        return train_loader, valid_loader, test_loader

    if args.dataset in ('DailyDialog', 'DailyDialogActs', 'EmoryNLP', 'PubMedRCT', 'CoNLL2003'):
        ds_cls = EmoryNLPDataset if args.dataset == 'EmoryNLP' else DailyDialogDataset
        speaker_args = {'use_speakers': False} if args.dataset in ('PubMedRCT', 'CoNLL2003') else {}
        if args.dataset == 'CoNLL2003':
            speaker_args['window_size'] = 128
        trainset = ds_cls(
            data_path,
            split='train',
            n_speakers=ds_cfg['n_speakers'],
            seed=args.seed,
            text_feature_path=args.text_features,
            return_sentences=ret_sents,
            **speaker_args,
        )
        validset = ds_cls(
            data_path,
            split='valid',
            n_speakers=ds_cfg['n_speakers'],
            seed=args.seed,
            text_feature_path=args.text_features,
            return_sentences=ret_sents,
            **speaker_args,
        )
        testset = ds_cls(
            data_path,
            split='test',
            n_speakers=ds_cfg['n_speakers'],
            seed=args.seed,
            text_feature_path=args.text_features,
            return_sentences=ret_sents,
            **speaker_args,
        )
        if args.dataset == 'CoNLL2003':
            tags = trainset.label_names
            expected = {'O', *(f'{prefix}-{kind}' for kind in ('PER', 'ORG', 'LOC', 'MISC') for prefix in ('B', 'I'))}
            if tags is None or set(tags) != expected or len(tags) != len(expected):
                raise ValueError('CoNLL2003 feature data must provide the nine BIO strings in label_names, ordered by label ID')
        train_loader = DataLoader(
            trainset, batch_size=batch_size, shuffle=True, collate_fn=trainset.collate_fn, generator=gen
        )
        valid_loader = DataLoader(
            validset, batch_size=batch_size, shuffle=False, collate_fn=validset.collate_fn
        )
        test_loader = DataLoader(
            testset, batch_size=batch_size, shuffle=False, collate_fn=testset.collate_fn
        )
        return train_loader, valid_loader, test_loader

    trainset = M3EDDataset(
        data_path,
        split='train',
        n_speakers=ds_cfg['n_speakers'],
        seed=args.seed,
        text_feature_path=args.text_features,
        audio_feature_path=args.audio_features,
        visual_feature_path=args.visual_features,
        return_sentences=ret_sents,
    )
    validset = M3EDDataset(
        data_path,
        split='valid',
        n_speakers=ds_cfg['n_speakers'],
        seed=args.seed,
        text_feature_path=args.text_features,
        audio_feature_path=args.audio_features,
        visual_feature_path=args.visual_features,
        return_sentences=ret_sents,
    )
    testset = M3EDDataset(
        data_path,
        split='test',
        n_speakers=ds_cfg['n_speakers'],
        seed=args.seed,
        text_feature_path=args.text_features,
        audio_feature_path=args.audio_features,
        visual_feature_path=args.visual_features,
        return_sentences=ret_sents,
    )
    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True, collate_fn=trainset.collate_fn, generator=gen
    )
    valid_loader = DataLoader(
        validset, batch_size=batch_size, shuffle=False, collate_fn=validset.collate_fn
    )
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False, collate_fn=testset.collate_fn
    )
    return train_loader, valid_loader, test_loader


def build_model(args, ds_cfg):
    n_classes = ds_cfg['n_classes']
    n_speakers = ds_cfg['n_speakers']
    if args.backbone == 'dialogue_act_transformer':
        pathway_kind = args.pathway_kind
        if pathway_kind == 'auto':
            pathway_kind = 'residual' if args.dataset in ('PubMedRCT', 'CoNLL2003') else 'bias'
        return DialogueActTransformer(
            args.d_text, args.hidden_dim, args.n_heads, n_classes, n_speakers, args.dropout, args.layer_biases,
            ffn_width=args.dense_ffn_width,
            pathway_kind=pathway_kind,
            n_layers=ds_cfg.get('n_layers', 4),
        )
    text_encoder = None
    if args.unfreeze_text_encoder:
        text_encoder = UnfrozenTextEncoder(
            model_name=args.text_model_name,
            max_length=args.max_text_length,
            top_layers=args.text_encoder_top_layers,
        )
        args.d_text = text_encoder.hidden_size

    if args.backbone != 'multimodal_9branch':
        return SingleStreamMoE(
            backbone=args.backbone,
            d_text=args.d_text,
            d_visual=args.d_visual,
            d_audio=args.d_audio,
            n_heads=args.n_heads,
            n_classes=n_classes,
            hidden_dim=args.hidden_dim,
            n_speakers=n_speakers,
            dropout=args.dropout,
            num_experts=args.num_experts,
            placement=args.placement,
            expert_cond=args.expert_cond,
            bias_mode=args.bias_mode,
            zero_diag=args.zero_diag,
            fixed_bias=args.fixed_bias,
            permute_speakers=args.permute_speakers,
            norm_policy=args.norm_policy,
            sg_balance=args.sg_balance,
            causal_mask=args.causal_mask,
            freeze_attn=args.freeze_attn,
            router_summary=args.router_summary,
            expert_summary=args.expert_summary,
            top_k=args.top_k,
            context_free_experts=args.context_free_experts,
            separate_stage2=args.separate_stage2,
            variant=args.variant,
            dense_single_width=args.dense_single_width if args.dense_single_width_explicit else None,
            text_encoder=text_encoder,
            placebo_scale=args.placebo_scale,
            pathway_dropout=args.pathway_dropout,
        )

    return TAMEDModel(
        dataset=args.dataset,
        temp=args.temp,
        d_text=args.d_text,
        d_visual=args.d_visual,
        d_audio=args.d_audio,
        n_heads=args.n_heads,
        n_classes=n_classes,
        hidden_dim=args.hidden_dim,
        n_speakers=n_speakers,
        dropout=args.dropout,
        num_experts=args.num_experts,
        evidence_temp=args.evidence_temp,
        bottleneck_in_path=not args.bottleneck_bypass,
        center_evidence=not args.uncentered_evidence,
        placement=args.placement,
        expert_cond=args.expert_cond,
        bias_mode=args.bias_mode,
        zero_diag=args.zero_diag,
        fixed_bias=args.fixed_bias,
        permute_speakers=args.permute_speakers,
        stage1_bias=args.stage1_bias,
        stage1_summary=args.stage1_summary,
        stage1_text_summary=args.stage1_text_summary,
        stage1_av_summary=args.stage1_av_summary,
        norm_policy=args.norm_policy,
        sg_balance=args.sg_balance,
        causal_mask=args.causal_mask,
        variant=args.variant,
        logvar_max=args.logvar_max,
        determ_bottleneck=args.determ_bottleneck,
        no_bottleneck=args.no_bottleneck,
        top_k=args.top_k,
        router_summary=args.router_summary,
        expert_summary=args.expert_summary,
        freeze_attn=args.freeze_attn,
        context_free_experts=args.context_free_experts,
        same_turn_experts=args.same_turn_experts,
        separate_stage2=args.separate_stage2,
        fusion_bias_mode=args.fusion_bias_mode,
        fusion_summary=args.fusion_summary,
        branch_gate_bias_mode=args.branch_gate_bias_mode,
        branch_gate_summary=args.branch_gate_summary,
        dense_single_width=args.dense_single_width,
        dense_two_width=args.dense_two_width,
        text_encoder=text_encoder,
        placebo_scale=args.placebo_scale,
        pathway_dropout=args.pathway_dropout,
    )


def build_optimizer(model, args):
    text_enc_params = []
    base_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('text_encoder.'):
            text_enc_params.append(param)
        else:
            base_params.append(param)
    param_groups = []
    if base_params:
        param_groups.append({'params': base_params, 'lr': args.lr})
    if text_enc_params:
        param_groups.append({'params': text_enc_params, 'lr': args.text_encoder_lr})
    optimizer = optim.AdamW if args.dataset == 'CoNLL2003' else optim.Adam
    return optimizer(param_groups, lr=args.lr, weight_decay=args.weight_decay)


def load_checkpoint_into_model(model, ckpt_path, freeze_attn, eval_only, device):
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except (TypeError, pickle.UnpicklingError):
        state = torch.load(ckpt_path, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    if freeze_attn and not eval_only:
        frozen_keys = {name for name, p in model.named_parameters() if not p.requires_grad}
        model_keys = set(model.state_dict().keys())
        filtered = {k: v for k, v in state.items() if k in frozen_keys and k in model_keys}
        model.load_state_dict(filtered, strict=False)
    else:
        model.load_state_dict(state, strict=eval_only)


def run_epoch(
    model,
    loss_ce,
    loss_kl,
    loss_edl,
    dataloader,
    args,
    n_classes,
    n_speakers,
    device,
    optimizer=None,
    scheduler=None,
    train=False,
    collect_dialogues=False,
):
    model.train() if train else model.eval()
    losses = []
    all_preds = []
    all_labels = []
    all_probs = []
    dialogue_records = []
    is_ner = args.dataset == 'CoNLL2003'

    is_single = args.backbone != 'multimodal_9branch'
    lambda_bal = 0.0 if (args.no_balance or args.variant in ('dense_single', 'dense_two_path')) else args.lambda_bal
    lambda_vib = 0.0 if (args.no_vib or args.variant in ('plain_moe', 'plain_moe_sup', 'dense_single')) else args.lambda_vib
    lambda_ortho = 0.0 if (args.no_ortho or args.variant in ('plain_moe', 'plain_moe_sup', 'dense_single')) else args.lambda_ortho
    lambda_dir = 0.0 if (args.no_edl or args.variant == 'plain_moe') else args.lambda_dir
    use_view_losses = (not is_single) and (args.variant != 'plain_moe')

    context_mgr = torch.enable_grad() if train else torch.no_grad()
    with context_mgr:
        for batch in dataloader:
            if train:
                optimizer.zero_grad()
            raw_sentences = None
            if len(batch) == 8:
                textf, visuf, acouf, qmask, umask, label, vids, raw_sentences = batch
            else:
                textf, visuf, acouf, qmask, umask, label, vids = batch
            textf = textf.to(device)
            visuf = visuf.to(device)
            acouf = acouf.to(device)
            qmask = qmask.to(device)
            umask = umask.to(device)
            label = label.to(device)

            lengths = [int(umask[j].sum().item()) for j in range(umask.size(0))]
            bias_spk_idx = None
            if args.permute_speakers:
                bias_spk_idx = build_permuted_speaker_indices(qmask, lengths, vids, args.seed, n_speakers)

            if is_single:
                _, log_prob, prob, bal, vib, mi = model(
                    textf, visuf, acouf, umask, qmask, lengths,
                    bias_spk_idx=bias_spk_idx, raw_sentences=raw_sentences,
                )
                flat_log_prob = log_prob.reshape(-1, n_classes)
                flat_label = label.reshape(-1)
                flat_mask = umask.reshape(-1)
                loss = loss_ce(flat_log_prob, flat_label, flat_mask) + lambda_bal * bal
                out_prob = prob
            else:
                (
                    t_lp, a_lp, v_lp, all_lp, all_prob,
                    kl_t, kl_a, kl_v, kl_all,
                    t_u, a_u, v_u, t_alpha, a_alpha, v_alpha,
                    bal, vib, mi,
                ) = model(
                    textf, visuf, acouf, umask, qmask, lengths,
                    bias_spk_idx=bias_spk_idx, raw_sentences=raw_sentences,
                )

                flat_label = label.reshape(-1)
                flat_mask = umask.reshape(-1)
                loss = loss_ce(all_lp.reshape(-1, n_classes), flat_label, flat_mask)

                if use_view_losses:
                    view_ce = (
                        loss_ce(t_lp.reshape(-1, n_classes), flat_label, flat_mask)
                        + loss_ce(a_lp.reshape(-1, n_classes), flat_label, flat_mask)
                        + loss_ce(v_lp.reshape(-1, n_classes), flat_label, flat_mask)
                    )
                    kl_target = kl_all.reshape(-1, n_classes)
                    view_kl = (
                        loss_kl(kl_t.reshape(-1, n_classes), kl_target, flat_mask, t_u.reshape(-1, 1))
                        + loss_kl(kl_a.reshape(-1, n_classes), kl_target, flat_mask, a_u.reshape(-1, 1))
                        + loss_kl(kl_v.reshape(-1, n_classes), kl_target, flat_mask, v_u.reshape(-1, 1))
                    )
                    loss = loss + args.gamma_1 * view_ce + args.gamma_2 * view_kl
                    if lambda_dir > 0.0:
                        view_edl = (
                            loss_edl(t_alpha.reshape(-1, n_classes), flat_label, flat_mask)
                            + loss_edl(a_alpha.reshape(-1, n_classes), flat_label, flat_mask)
                            + loss_edl(v_alpha.reshape(-1, n_classes), flat_label, flat_mask)
                        )
                        loss = loss + args.gamma_3 * lambda_dir * view_edl

                loss = loss + lambda_bal * bal + lambda_vib * vib + lambda_ortho * mi
                out_prob = all_prob

            if train:
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            losses.append(float(loss.item()))

            probs_np = out_prob.detach().cpu().numpy()
            labels_np = label.detach().cpu().numpy()
            spk_np = torch.argmax(qmask, dim=-1).detach().cpu().numpy()
            for b, length in enumerate(lengths):
                if length <= 0:
                    continue
                b_probs = probs_np[b, :length]
                b_preds = np.argmax(b_probs, axis=-1)
                b_labels = labels_np[b, :length]
                all_probs.append(b_probs)
                all_preds.append(b_preds)
                all_labels.append(b_labels)
                if collect_dialogues or (is_ner and not train):
                    dialogue_records.append({
                        'id': vids[b],
                        'labels': b_labels.tolist(),
                        'preds': b_preds.tolist(),
                        'probs': b_probs.tolist(),
                        'speakers': spk_np[b, :length].tolist(),
                    })

    if all_labels:
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)
        y_prob = np.concatenate(all_probs, axis=0)
        wf1_raw = float(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100.0)
        mf1_raw = float(f1_score(y_true, y_pred, average='macro', zero_division=0) * 100.0)
        acc_raw = float(accuracy_score(y_true, y_pred) * 100.0)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()
        calib = compute_calibration_metrics(y_prob, y_true)
    else:
        wf1_raw = mf1_raw = acc_raw = 0.0
        cm = [[0] * n_classes for _ in range(n_classes)]
        calib = {'ece': 0.0, 'nll': 0.0, 'brier': 0.0}

    return {
        'loss': float(np.mean(losses)) if losses else 0.0,
        'wf1': round(wf1_raw, 2),
        'wf1_raw': wf1_raw,
        'entity_f1_raw': entity_f1_from_windows(dialogue_records, dataloader.dataset.label_names) if is_ner and not train else None,
        'mf1': round(mf1_raw, 2),
        'mf1_raw': mf1_raw,
        'acc': round(acc_raw, 2),
        'acc_raw': acc_raw,
        'ce_nats': calib['nll'],
        'cm': cm,
        'calibration': calib,
        'dialogues': dialogue_records,
    }


def apply_eval_overrides(model, args):
    if args.eval_layer_biases is not None:
        model.set_ablation_override(layer_biases=args.eval_layer_biases)
        return
    has_override = any([
        args.eval_router_summary is not None,
        args.eval_expert_summary is not None,
        args.eval_stage1_summary is not None,
        args.eval_stage1_text_summary is not None,
        args.eval_stage1_av_summary is not None,
        args.eval_fusion_summary is not None,
        args.eval_branch_gate_summary is not None,
    ])
    if has_override:
        model.set_ablation_override(
            stage1_summary=args.eval_stage1_summary,
            stage1_text_summary=args.eval_stage1_text_summary,
            stage1_av_summary=args.eval_stage1_av_summary,
            fusion_summary=args.eval_fusion_summary,
            branch_gate_summary=args.eval_branch_gate_summary,
            router_summary=args.eval_router_summary,
            expert_summary=args.eval_expert_summary,
        )


@torch.no_grad()
def score_speaker_probe(model, train_loader, test_loader, device):
    """Read same-speaker transitions from h_phi, placebo h, and h_0 (Appendix D.1)."""
    layers = list(model.iter_moe_layers())
    if not layers:
        raise ValueError('The speaker probe requires a model with a stage-2 summary')

    def features(loader):
        rows = {kind: [] for kind in ('phi', 'placebo', 'zero')}
        labels = []
        for batch in loader:
            text, video, audio, speakers, mask = (tensor.to(device) for tensor in batch[:5])
            lengths = mask.sum(1).long().tolist()
            model(text, video, audio, mask, speakers, lengths)
            valid = mask[:, 1:].bool() & mask[:, :-1].bool()
            ids = speakers.argmax(-1)
            labels.append((ids[:, 1:] == ids[:, :-1])[valid].cpu().numpy())
            summaries = {'phi': [], 'placebo': [], 'zero': []}
            for layer in layers:
                phi, zero = layer.last_h_phi, layer.last_h_zero
                summaries['phi'].append(phi[:, 1:][valid])
                summaries['zero'].append(zero[:, 1:][valid])
                summaries['placebo'].append(layer._compute_placebo_summary(phi, zero)[:, 1:][valid])
            for kind, parts in summaries.items():
                rows[kind].append(torch.cat(parts, dim=-1).cpu().numpy())
        return {kind: np.concatenate(parts) for kind, parts in rows.items()}, np.concatenate(labels)

    model.eval()
    model.set_ablation_override(router_summary='placebo')
    try:
        train_x, train_y = features(train_loader)
        test_x, test_y = features(test_loader)
    finally:
        model.clear_ablation_override()
    return {
        'n_test_transitions': int(len(test_y)),
        'accuracy_percent': {
            kind: 100 * LogisticRegression(max_iter=1000).fit(train_x[kind], train_y).score(test_x[kind], test_y)
            for kind in train_x
        },
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default=str(REPO_ROOT / 'configs' / 'datasets.json'))
    parser.add_argument(
        '--dataset',
        default='IEMOCAP',
        choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'DailyDialogActs', 'EmoryNLP', 'PubMedRCT', 'CoNLL2003'],
    )
    parser.add_argument('--meld-split', choices=['MELD-F', 'MELD-C', 'MELD-P'])
    parser.add_argument('--test-session', type=int, default=5, choices=[1, 2, 3, 4, 5])
    parser.add_argument(
        '--feature-set',
        default='auto',
        choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'],
    )
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--data-path', default=None)
    parser.add_argument('--text-features', default=None)
    parser.add_argument('--audio-features', default=None)
    parser.add_argument('--visual-features', default=None)
    parser.add_argument('--d-text', type=int, default=None)
    parser.add_argument('--d-audio', type=int, default=None)
    parser.add_argument('--d-visual', type=int, default=None)
    parser.add_argument('--valid-ratio', type=float, default=None)

    parser.add_argument('--unfreeze-text-encoder', action='store_true')
    parser.add_argument('--text-encoder-top-layers', type=int)
    parser.add_argument('--text-model-name', default='roberta-large')
    parser.add_argument('--text-encoder-lr', type=float, help='Override the shared model learning rate for the text encoder')
    parser.add_argument('--max-text-length', type=int, default=128)

    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--epoch-scale', type=float, default=1.0, help='Scale default epochs (e.g. 0.5 or 1.5 for Appendix A.4 budget controls)')
    parser.add_argument('--temp', type=float, default=None)
    parser.add_argument('--no-class-weight', action='store_true')

    parser.add_argument(
        '--backbone',
        default='auto',
        choices=['auto', 'multimodal_9branch', 'single_multimodal', 'single_text', 'bigru', 'bigru_skip', 'dialogue_act_transformer'],
    )
    parser.add_argument(
        '--variant',
        default='tamed',
        choices=['tamed', 'plain_moe', 'plain_moe_sup', 'dense_single', 'dense_two_path'],
    )
    parser.add_argument('--placement', default='gate', choices=['gate', 'input', 'joint', 'onepass'])
    parser.add_argument(
        '--expert-cond',
        default='dynamic',
        choices=['dynamic', 'additive', 'shortcut', 'rank7', 'parallel', 'film'],
    )
    parser.add_argument('--hidden-dim', type=int, default=None)
    parser.add_argument('--n-heads', type=int, default=None)
    parser.add_argument('--num-experts', type=int, default=None)
    parser.add_argument('--top-k', type=int, default=0)
    parser.add_argument('--bias-mode', default='both', choices=['both', 'none', 'speaker', 'distance'])
    parser.add_argument('--zero-diag', action='store_true')
    parser.add_argument('--fixed-bias', action='store_true')
    parser.add_argument('--permute-speakers', action='store_true')

    # K=4 and K=6 added relational-bias pathways (Appendix D.3, Table 12)
    parser.add_argument('--stage1-bias', action='store_true')
    parser.add_argument('--stage1-summary', default='phi', choices=['phi', 'zero'])
    parser.add_argument('--stage1-text-summary', default=None, choices=['phi', 'zero'])
    parser.add_argument('--stage1-av-summary', default=None, choices=['phi', 'zero'])
    parser.add_argument('--separate-stage2', action='store_true')
    parser.add_argument('--fusion-bias-mode', default='none', choices=['none', 'phi', 'zero'])
    parser.add_argument('--fusion-summary', default=None, choices=['phi', 'zero', 'drop'])
    parser.add_argument('--branch-gate-bias-mode', default='none', choices=['none', 'phi', 'zero'])
    parser.add_argument('--branch-gate-summary', default=None, choices=['phi', 'zero', 'drop'])

    parser.add_argument('--causal-mask', action='store_true')
    parser.add_argument('--norm-policy', default='default', choices=['default', 'both_ln', 'neither_ln', 'shared_pre_ln'])
    parser.add_argument('--sg-balance', action='store_true')
    parser.add_argument('--freeze-attn', action='store_true')
    expert_context = parser.add_mutually_exclusive_group()
    expert_context.add_argument('--context-free-experts', action='store_true')
    expert_context.add_argument('--same-turn-experts', action='store_true')
    parser.add_argument('--layer-biases', nargs='+', choices=['phi', 'zero'])
    parser.add_argument('--pathway-kind', default='auto', choices=['auto', 'bias', 'residual', 'skip', 'head'],
                        help='Pathway removal kind for DialogueActTransformer (Table 4 & Table 14)')
    parser.add_argument('--dense-ffn-width', type=int)
    parser.add_argument('--router-summary', default=None, choices=['phi', 'zero', 'drop', 'placebo', 'mean', 'resample'])
    parser.add_argument('--expert-summary', default=None, choices=['phi', 'zero', 'drop', 'placebo', 'mean', 'resample'])
    parser.add_argument('--placebo-scale', type=float, default=1.0, help='Scale of orthogonal placebo vector (0.5, 1.0, 2.0; Table 10 & App. A.4)')
    parser.add_argument('--pathway-dropout', type=float, default=0.0, help='Random bias-removal probability during training (App. A.4 saturation control)')
    parser.add_argument('--dense-single-width', type=int, default=None)
    parser.add_argument('--dense-two-width', type=int, default=None)

    parser.add_argument('--gamma-1', type=float, default=None)
    parser.add_argument('--gamma-2', type=float, default=None)
    parser.add_argument('--gamma-3', type=float, default=None)
    parser.add_argument('--lambda-bal', type=float, default=None)
    parser.add_argument('--lambda-vib', type=float, default=None)
    parser.add_argument('--lambda-ortho', type=float, default=None)
    parser.add_argument('--lambda-dir', type=float, default=None)
    parser.add_argument('--edl-kl-weight', type=float, default=1.0)
    parser.add_argument('--evidence-temp', type=float, default=None)
    parser.add_argument('--reliability-floor', type=float, default=None)
    parser.add_argument('--uncentered-evidence', action='store_true')
    parser.add_argument('--bottleneck-bypass', action='store_true')
    parser.add_argument('--no-bottleneck', action='store_true')
    parser.add_argument('--determ-bottleneck', action='store_true')
    parser.add_argument('--logvar-max', type=float, default=10.0)
    parser.add_argument('--no-ortho', action='store_true')
    parser.add_argument('--no-balance', action='store_true')
    parser.add_argument('--no-vib', action='store_true')
    parser.add_argument('--no-edl', action='store_true')

    # Fixed-weight ablation overrides (Section 4.1 & Appendix D.1, D.3)
    parser.add_argument('--eval-router-summary', default=None, choices=['phi', 'zero', 'drop', 'placebo', 'mean', 'resample'])
    parser.add_argument('--eval-expert-summary', default=None, choices=['phi', 'zero', 'drop', 'placebo', 'mean', 'resample'])
    parser.add_argument('--eval-stage1-summary', default=None, choices=['phi', 'zero'])
    parser.add_argument('--eval-stage1-text-summary', default=None, choices=['phi', 'zero'])
    parser.add_argument('--eval-stage1-av-summary', default=None, choices=['phi', 'zero'])
    parser.add_argument('--eval-fusion-summary', default=None, choices=['phi', 'zero', 'drop'])
    parser.add_argument('--eval-branch-gate-summary', default=None, choices=['phi', 'zero', 'drop'])
    parser.add_argument('--eval-layer-biases', nargs='+', choices=['phi', 'zero'])

    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--run-name', default=None)
    parser.add_argument('--save-ckpt', action='store_true')
    parser.add_argument('--load-ckpt', default=None)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--eval-valid', action='store_true')
    parser.add_argument('--eval-train-ce', action='store_true', help='Also evaluate training cross-entropy in nats after eval overrides (App. A.4)')
    parser.add_argument('--speaker-probe', action='store_true', help='Evaluate the placebo speaker-readout diagnostic on a saved checkpoint')
    parser.add_argument('--valid-only', action='store_true', help='Evaluate validation and skip all test scoring')
    parser.add_argument('--track-optimistic-test', action='store_true')
    parser.add_argument('--save-dialogues', action='store_true')
    return parser.parse_args()


def resolve_defaults(args, cfg):
    defaults = cfg['defaults']
    ds_cfg = cfg['datasets'][args.dataset]
    feat_set = ds_cfg['default_feature_set'] if args.feature_set == 'auto' else args.feature_set
    if feat_set not in ds_cfg['feature_dims']:
        raise ValueError(f'Feature set {feat_set} is not defined for dataset {args.dataset}')
    dims = ds_cfg['feature_dims'][feat_set]
    if args.dataset == 'MELD' and args.meld_split is None:
        args.meld_split = 'MELD-P' if feat_set in ('cached', 'sdt') else ds_cfg['default_split']

    if args.backbone == 'auto':
        args.backbone = ds_cfg.get('default_backbone', 'multimodal_9branch')
    if args.same_turn_experts and args.backbone != 'multimodal_9branch':
        raise ValueError('--same-turn-experts requires the nine-branch backbone')
    if args.eval_layer_biases is not None and args.backbone != 'dialogue_act_transformer':
        raise ValueError('--eval-layer-biases requires the dialogue-act Transformer')
    if args.text_encoder_top_layers is not None and not args.unfreeze_text_encoder:
        raise ValueError('--text-encoder-top-layers requires --unfreeze-text-encoder')
    if args.backbone == 'dialogue_act_transformer':
        pathway_kind = ('residual' if args.dataset in ('PubMedRCT', 'CoNLL2003') else 'bias') if args.pathway_kind == 'auto' else args.pathway_kind
        n_pathways = ds_cfg.get('n_heads', defaults['n_heads']) if pathway_kind == 'head' else ds_cfg.get('n_layers', 4)
        if args.layer_biases is None:
            args.layer_biases = ('phi',) * n_pathways
        for modes in (args.layer_biases, args.eval_layer_biases):
            if modes is not None and len(modes) != n_pathways:
                raise ValueError(f'Layer/head removal flags require exactly {n_pathways} values for {args.dataset} ({pathway_kind})')
        if args.dense_ffn_width is None:
            args.dense_ffn_width = ds_cfg.get('ffn_width')

    if args.d_text is None:
        args.d_text = dims['text']
    if args.d_audio is None:
        args.d_audio = dims['audio']
    if args.d_visual is None:
        args.d_visual = dims['visual']
    if args.lr is None:
        args.lr = ds_cfg['lr']
    if args.text_encoder_lr is None:
        args.text_encoder_lr = args.lr
    if args.batch_size is None:
        args.batch_size = ds_cfg['batch_size']
    if args.epochs is None:
        args.epochs = max(1, round(ds_cfg['epochs'] * args.epoch_scale))
    if args.temp is None:
        args.temp = ds_cfg['temp']
    if args.hidden_dim is None:
        args.hidden_dim = (
            defaults['hidden_dim']
            if args.backbone == 'multimodal_9branch'
            else defaults['single_stream_hidden_dim']
        )

    args.dense_single_width_explicit = args.dense_single_width is not None
    for key in (
        'n_heads',
        'num_experts',
        'dropout',
        'weight_decay',
        'valid_ratio',
        'gamma_1',
        'gamma_2',
        'gamma_3',
        'lambda_dir',
        'lambda_vib',
        'lambda_ortho',
        'lambda_bal',
        'evidence_temp',
        'reliability_floor',
        'dense_single_width',
        'dense_two_width',
    ):
        if getattr(args, key) is None:
            setattr(args, key, ds_cfg.get(key, defaults[key]))
    args.resolved_feature_set = feat_set
    return ds_cfg


def main():
    args = parse_args()
    if args.speaker_probe and (not args.eval_only or args.valid_only or args.unfreeze_text_encoder
                               or args.bias_mode != 'both' or args.permute_speakers or args.separate_stage2):
        raise ValueError('--speaker-probe requires fixed-weight evaluation of a shared-summary checkpoint with both biases')
    if args.valid_only and args.track_optimistic_test:
        raise ValueError('--valid-only is incompatible with --track-optimistic-test')
    if args.eval_only and not args.load_ckpt:
        raise ValueError('--eval-only requires --load-ckpt')
    if args.valid_only and (args.track_optimistic_test or args.speaker_probe):
        raise ValueError('--valid-only cannot be combined with diagnostics that score the test split')
    if args.freeze_attn and not args.load_ckpt:
        raise ValueError('--freeze-attn requires a trained attention checkpoint via --load-ckpt')
    cfg = load_config(args.config)
    ds_cfg = resolve_defaults(args, cfg)

    seed_everything(args.seed)
    device = torch.device('cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)

    train_loader, valid_loader, test_loader = build_loaders(args, ds_cfg)
    model = build_model(args, ds_cfg).to(device)
    if isinstance(train_loader.sampler, SubsetRandomSampler):
        # Pair dialogue order after initialization, independently of later model draws.
        train_loader.sampler.generator = torch.Generator().set_state(torch.get_rng_state())

    if args.load_ckpt:
        load_checkpoint_into_model(model, args.load_ckpt, args.freeze_attn, args.eval_only, device)

    if args.speaker_probe:
        print(json.dumps(score_speaker_probe(model, train_loader, test_loader, device), indent=2))
        return

    use_class_weights = ds_cfg.get('class_weight', False) and not args.no_class_weight
    ce_weight = None
    if use_class_weights:
        dataset = train_loader.dataset
        train_indices = getattr(train_loader.sampler, 'indices', range(len(dataset)))
        labels_by_dialogue = getattr(dataset, 'video_labels', getattr(dataset, 'labels', None))
        labels = [label for i in train_indices for label in labels_by_dialogue[dataset.keys[i]]]
        counts = torch.bincount(torch.as_tensor(labels, dtype=torch.long), minlength=ds_cfg['n_classes'])
        ce_weight = (1.0 / counts.clamp_min(1)).to(device)
    loss_ce = MaskedNLLLoss(ce_weight)
    loss_kl = MaskedKLDivLoss(reliability_floor=args.reliability_floor)
    loss_edl = MaskedEvidentialLoss(kl_weight=args.edl_kl_weight)

    n_classes = ds_cfg['n_classes']
    n_speakers = ds_cfg['n_speakers']
    tag = args.run_name or f'{args.dataset}_{args.variant}_{args.placement}_{args.expert_cond}_{args.bias_mode}_s{args.seed}'

    best_epoch = 0
    best_valid_score = -1.0
    score_key = 'entity_f1_raw' if args.dataset == 'CoNLL2003' else 'wf1_raw'
    best_state = copy.deepcopy(model.state_dict())
    optimistic_max_test_wf1 = None
    optimistic_max_test_epoch = None

    if not args.eval_only:
        optimizer = build_optimizer(model, args)
        scheduler = None
        if args.dataset == 'CoNLL2003':
            warmup = max(1, round(0.05 * len(train_loader) * args.epochs))
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / warmup))
        for epoch in range(1, args.epochs + 1):
            run_epoch(
                model, loss_ce, loss_kl, loss_edl, train_loader,
                args, n_classes, n_speakers, device, optimizer=optimizer, scheduler=scheduler, train=True,
            )
            valid_res = run_epoch(
                model, loss_ce, loss_kl, loss_edl, valid_loader,
                args, n_classes, n_speakers, device, train=False,
            )
            if valid_res[score_key] > best_valid_score:
                best_valid_score = valid_res[score_key]
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
            if args.track_optimistic_test:
                # Diagnostic only (Appendix B.3): never used for checkpoint selection.
                ep_test = run_epoch(
                    model, loss_ce, loss_kl, loss_edl, test_loader,
                    args, n_classes, n_speakers, device, train=False,
                )
                if optimistic_max_test_wf1 is None or ep_test['wf1_raw'] > optimistic_max_test_wf1:
                    optimistic_max_test_wf1 = ep_test['wf1_raw']
                    optimistic_max_test_epoch = epoch
        model.load_state_dict(best_state)

    if args.save_ckpt and not args.eval_only:
        ckpt_path = os.path.join(args.output_dir, f'{tag}.pt')
        torch.save(model.state_dict(), ckpt_path)

    apply_eval_overrides(model, args)
    train_eval_res = None
    if args.eval_train_ce:
        train_eval_res = run_epoch(
            model, loss_ce, loss_kl, loss_edl, train_loader,
            args, n_classes, n_speakers, device, train=False,
        )
    valid_eval_res = None
    if args.eval_valid or args.valid_only:
        valid_eval_res = run_epoch(
            model, loss_ce, loss_kl, loss_edl, valid_loader,
            args, n_classes, n_speakers, device, train=False, collect_dialogues=args.save_dialogues,
        )
    test_res = {}
    if not args.valid_only:
        test_res = run_epoch(
            model, loss_ce, loss_kl, loss_edl, test_loader,
            args, n_classes, n_speakers, device, train=False, collect_dialogues=args.save_dialogues,
        )
    model.clear_ablation_override()

    if args.save_dialogues:
        if test_res:
            dlg_path = os.path.join(args.output_dir, f'{tag}_dialogues.pk')
            with open(dlg_path, 'wb') as f:
                pickle.dump(test_res['dialogues'], f)
        if valid_eval_res is not None:
            val_dlg_path = os.path.join(args.output_dir, f'{tag}_valid_dialogues.pk')
            with open(val_dlg_path, 'wb') as f:
                pickle.dump(valid_eval_res['dialogues'], f)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary = {
        'run': tag,
        'dataset': args.dataset,
        'meld_split': args.meld_split if args.dataset == 'MELD' else None,
        'test_session': args.test_session if args.dataset == 'IEMOCAP' else None,
        'feature_set': args.resolved_feature_set,
        'backbone': args.backbone,
        'variant': args.variant,
        'placement': args.placement,
        'expert_cond': args.expert_cond,
        'bias_mode': args.bias_mode,
        'seed': args.seed,
        'best_epoch': best_epoch,
        'best_valid_wf1': round(best_valid_score, 4) if best_valid_score >= 0 and score_key == 'wf1_raw' else None,
        'best_valid_entity_f1': round(best_valid_score, 4) if best_valid_score >= 0 and score_key == 'entity_f1_raw' else None,
        'valid_wf1': valid_eval_res['wf1'] if valid_eval_res is not None else None,
        'valid_wf1_raw': valid_eval_res['wf1_raw'] if valid_eval_res is not None else None,
        'test_wf1': test_res.get('wf1'),
        'test_wf1_raw': test_res.get('wf1_raw'),
        'valid_entity_f1_raw': valid_eval_res['entity_f1_raw'] if valid_eval_res is not None else None,
        'test_entity_f1_raw': test_res.get('entity_f1_raw'),
        'label_names': list(train_loader.dataset.label_names) if getattr(train_loader.dataset, 'label_names', None) is not None else None,
        'test_mf1': test_res.get('mf1'),
        'test_mf1_raw': test_res.get('mf1_raw'),
        'test_acc': test_res.get('acc'),
        'test_acc_raw': test_res.get('acc_raw'),
        'test_ce_nats': test_res.get('ce_nats'),
        'valid_ce_nats': valid_eval_res['ce_nats'] if valid_eval_res is not None else None,
        'train_ce_nats': train_eval_res['ce_nats'] if train_eval_res is not None else None,
        'optimistic_max_test_wf1': round(optimistic_max_test_wf1, 4) if optimistic_max_test_wf1 is not None else None,
        'optimistic_max_test_epoch': optimistic_max_test_epoch,
        'calibration': test_res.get('calibration'),
        'confusion_matrix': test_res.get('cm'),
        'total_params': int(total_params),
        'trainable_params': int(trainable_params),
    }
    summary_path = os.path.join(args.output_dir, f'{tag}.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    score_keys = ('valid_wf1',) if args.valid_only else ('test_wf1', 'test_mf1', 'test_acc')
    if args.dataset == 'CoNLL2003':
        score_keys = ('valid_entity_f1_raw',) if args.valid_only else ('test_entity_f1_raw',)
    print(json.dumps({key: summary[key] for key in ('run', 'best_epoch', *score_keys, 'total_params')}))


if __name__ == '__main__':
    main()
