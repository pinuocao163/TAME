import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics import inspect_structural_check, profile_model
from src.metrics import (
    _infer_n_classes,
    _num_dialogues,
    _precompute_dialogue_stats,
    _wf1_from_stats,
    align_dialogue_records,
    bonferroni_alpha,
    compare_redundancy_estimators_bootstrap,
    crossed_bootstrap_ci,
    crossed_contrast_bootstrap_ci,
    evaluate_calibration_reliability,
    evaluate_calibration_reliability_crossed,
    evaluate_check_suite,
    evaluate_kpath_calibration,
    evaluate_offset_sources,
    evaluate_ranking_pairs,
    evaluate_recovery_suite,
    evaluate_single_seed_calibration,
    evaluate_subset_contrasts,
    evaluate_validation_frozen_protocol,
    inverse_variance_pool,
    load_arm_records,
    non_inferiority_test,
    paired_contrast_bootstrap_ci,
    paired_dialogue_bootstrap_ci,
    summarize_protocol_budget,
    tost_equivalence_test,
)
from src.models import SingleStreamMoE, TAMEDModel


def load_dialogue_file(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def export_confusion_matrices(dialogue_paths, n_classes, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    seed_cms = {}
    subset_counts = {
        'total_dialogues': 0,
        'total_turns': 0,
        'speaker_switch': 0,
        'speaker_same': 0,
        'emotion_shift': 0,
        'emotion_stable': 0,
    }

    for s_idx, path in enumerate(dialogue_paths):
        records = load_dialogue_file(path)
        per_dlg = {}
        for rec in records:
            cm = np.zeros((n_classes, n_classes), dtype=int)
            y = rec['labels']
            p = rec['preds']
            spk = rec['speakers']
            for yt, yp in zip(y, p):
                if 0 <= yt < n_classes and 0 <= yp < n_classes:
                    cm[yt, yp] += 1
            per_dlg[str(rec['id'])] = cm.tolist()

            if s_idx == 0:
                subset_counts['total_dialogues'] += 1
                subset_counts['total_turns'] += len(y)
                for i in range(1, len(y)):
                    sw = spk[i] != spk[i - 1]
                    sh = y[i] != y[i - 1]
                    subset_counts['speaker_switch' if sw else 'speaker_same'] += 1
                    subset_counts['emotion_shift' if sh else 'emotion_stable'] += 1
        seed_cms[str(s_idx)] = {'source': os.path.basename(path), 'confusion_matrices': per_dlg}

    cm_payload = {'n_classes': n_classes, 'seeds': seed_cms}
    with open(os.path.join(out_dir, 'confusion_matrices.json'), 'w', encoding='utf-8') as f:
        json.dump(cm_payload, f, indent=2)
    with open(os.path.join(out_dir, 'subset_counts.json'), 'w', encoding='utf-8') as f:
        json.dump({'subset_counts': subset_counts}, f, indent=2)
    return {'out_dir': out_dir, 'n_seeds': len(dialogue_paths), 'subset_counts': subset_counts}


def cmd_compare(args):
    arm_a = load_arm_records(args.arm_a)
    arm_b = load_arm_records(args.arm_b)
    alpha = bonferroni_alpha(0.05, args.bonferroni_m) if args.bonferroni_m > 1 else 0.05
    paired = paired_dialogue_bootstrap_ci(arm_a, arm_b, n_draws=args.draws, alpha=alpha, seed=args.seed)
    crossed = crossed_bootstrap_ci(arm_a, arm_b, n_draws=args.draws, alpha=alpha, seed=args.seed)
    out = {'alpha': alpha, 'paired': paired, 'crossed': crossed}
    if args.ni_margin is not None:
        out['non_inferiority_paired'] = non_inferiority_test(paired, margin=args.ni_margin)
        out['non_inferiority_crossed'] = non_inferiority_test(crossed, margin=args.ni_margin)
    if args.tost_margin is not None:
        paired_90 = paired_dialogue_bootstrap_ci(arm_a, arm_b, n_draws=args.draws, alpha=0.10, seed=args.seed)
        crossed_90 = crossed_bootstrap_ci(arm_a, arm_b, n_draws=args.draws, alpha=0.10, seed=args.seed)
        out['tost_paired'] = tost_equivalence_test(paired_90, margin=args.tost_margin)
        out['tost_crossed'] = tost_equivalence_test(crossed_90, margin=args.tost_margin)
    return out


def cmd_compare_contrast(args):
    with open(args.arms_json, 'r', encoding='utf-8') as f:
        arm_paths = json.load(f)
    with open(args.weights_json, 'r', encoding='utf-8') as f:
        weights = {k: float(v) for k, v in json.load(f).items()}
    records_by_arm = {k: load_arm_records(paths) for k, paths in arm_paths.items()}
    alpha = bonferroni_alpha(0.05, args.bonferroni_m) if args.bonferroni_m > 1 else 0.05
    paired = paired_contrast_bootstrap_ci(records_by_arm, weights, n_draws=args.draws, alpha=alpha, seed=args.seed)
    crossed = crossed_contrast_bootstrap_ci(records_by_arm, weights, n_draws=args.draws, alpha=alpha, seed=args.seed)
    out = {'alpha': alpha, 'weights': weights, 'paired': paired, 'crossed': crossed}
    if args.ni_margin is not None:
        out['non_inferiority_paired'] = non_inferiority_test(paired, margin=args.ni_margin)
        out['non_inferiority_crossed'] = non_inferiority_test(crossed, margin=args.ni_margin)
    if args.tost_margin is not None:
        paired_90 = paired_contrast_bootstrap_ci(records_by_arm, weights, n_draws=args.draws, alpha=0.10, seed=args.seed)
        crossed_90 = crossed_contrast_bootstrap_ci(records_by_arm, weights, n_draws=args.draws, alpha=0.10, seed=args.seed)
        out['tost_paired'] = tost_equivalence_test(paired_90, margin=args.tost_margin)
        out['tost_crossed'] = tost_equivalence_test(crossed_90, margin=args.tost_margin)
    return out


def cmd_recovery_accounts(args):
    result = {}
    kpath_file = args.kpath_json or args.fourpath_json
    kp_data = None
    if kpath_file:
        with open(kpath_file, 'r', encoding='utf-8') as f:
            kp_data = json.load(f)
    if args.input_json:
        with open(args.input_json, 'r', encoding='utf-8') as f:
            settings = json.load(f)
        result['recovery_suite'] = evaluate_recovery_suite(
            settings,
            threshold=args.threshold,
            fixed_offset=args.fixed_offset,
            kpath_settings=kp_data,
        )
    if kp_data is not None:
        kp_out = {}
        fixed_off = 0.20 if args.fixed_offset is None else args.fixed_offset
        if 'recovery_suite' in result and args.fixed_offset is None:
            fixed_off = result['recovery_suite']['fixed_offset']
        for name, cfg in kp_data.items():
            kp_out[name] = evaluate_kpath_calibration(
                cfg['J'],
                cfg['F_singles'],
                cfg['T_singles'],
                cfg['F_all'],
                cfg['T_all'],
                shared_keys=cfg.get('shared_keys', ['router', 'experts']),
                fixed_offset=fixed_off,
                keeps_param_count=cfg.get('keeps_param_count', True),
                shared_upstream_source=cfg.get('shared_upstream_source', True),
                probe_threshold=args.probe_threshold,
                borderline_band=(args.borderline_low, args.borderline_high),
                n_seeds=cfg.get('n_seeds', 5),
            )
        result['kpath'] = kp_out
        result['kpath_budget'] = summarize_protocol_budget(list(kp_out.values()), min_k=3)
        result['ranking_pairs'] = evaluate_ranking_pairs(kp_data)
        accepted_kp = {name: kp_data[name] for name, res in kp_out.items() if res['protocol']['accepted']}
        if accepted_kp:
            result['ranking_pairs_accepted'] = evaluate_ranking_pairs(accepted_kp)
    return result


def cmd_reliability(args):
    if args.dialogue_arms_json:
        with open(args.dialogue_arms_json, 'r', encoding='utf-8') as f:
            arm_paths = json.load(f)
        dialogue_settings = {
            name: {
                ak: load_arm_records(paths)
                for ak, paths in cells.items()
            }
            for name, cells in arm_paths.items()
        }
        return evaluate_calibration_reliability_crossed(
            dialogue_settings,
            threshold=args.threshold,
            fixed_offset=args.fixed_offset,
            n_draws=args.draws,
            seed=args.seed,
        )
    if not args.input_json:
        raise ValueError('Provide --dialogue-arms-json (crossed dialogues+seeds) or --input-json (per-seed scalars)')
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return evaluate_calibration_reliability(
        data,
        threshold=args.threshold,
        fixed_offset=args.fixed_offset,
        n_draws=args.draws,
        seed=args.seed,
    )


def cmd_redundancy_compare(args):
    with open(args.dialogue_arms_json, 'r', encoding='utf-8') as f:
        arm_paths = json.load(f)
    dialogue_settings = {
        name: {
            ak: load_arm_records(paths)
            for ak, paths in cells.items()
        }
        for name, cells in arm_paths.items()
    }
    return compare_redundancy_estimators_bootstrap(
        dialogue_settings,
        n_draws=args.draws,
        alpha=args.alpha,
        seed=args.seed,
    )


def cmd_structural_check(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    ds_cfg = cfg['datasets'][args.dataset]
    defaults = cfg['defaults']
    feat_set = ds_cfg['default_feature_set'] if args.feature_set == 'auto' else args.feature_set
    dims = ds_cfg['feature_dims'][feat_set]
    backbone = ds_cfg.get('default_backbone', 'multimodal_9branch') if args.backbone == 'auto' else args.backbone

    def _build(**overrides):
        placement = overrides.get('placement', args.placement)
        if backbone != 'multimodal_9branch':
            return SingleStreamMoE(
                backbone=backbone,
                d_text=dims['text'],
                d_visual=dims['visual'],
                d_audio=dims['audio'],
                n_heads=defaults['n_heads'],
                n_classes=ds_cfg['n_classes'],
                hidden_dim=defaults['single_stream_hidden_dim'],
                n_speakers=ds_cfg['n_speakers'],
                dropout=defaults['dropout'],
                num_experts=defaults['num_experts'],
                placement=placement,
                expert_cond=args.expert_cond,
                top_k=args.top_k,
                separate_stage2=args.separate_stage2,
                variant=args.variant,
                router_summary=overrides.get('router_summary'),
                expert_summary=overrides.get('expert_summary'),
            )
        k_paths = args.k_paths
        stage1_bias = k_paths >= 4
        fusion_bias_mode = 'phi' if k_paths >= 4 else 'none'
        branch_gate_bias_mode = 'phi' if k_paths >= 6 else 'none'
        return TAMEDModel(
            dataset=args.dataset,
            temp=ds_cfg['temp'],
            d_text=dims['text'],
            d_visual=dims['visual'],
            d_audio=dims['audio'],
            n_heads=defaults['n_heads'],
            n_classes=ds_cfg['n_classes'],
            hidden_dim=defaults['hidden_dim'],
            n_speakers=ds_cfg['n_speakers'],
            dropout=defaults['dropout'],
            num_experts=defaults['num_experts'],
            placement=placement,
            expert_cond=args.expert_cond,
            variant=args.variant,
            top_k=args.top_k,
            separate_stage2=args.separate_stage2,
            stage1_bias=stage1_bias,
            stage1_summary=overrides.get('stage1_summary', 'phi'),
            stage1_text_summary=overrides.get('stage1_text_summary'),
            stage1_av_summary=overrides.get('stage1_av_summary'),
            fusion_bias_mode=fusion_bias_mode,
            fusion_summary=overrides.get('fusion_summary', 'phi' if k_paths >= 4 else None),
            branch_gate_bias_mode=branch_gate_bias_mode,
            branch_gate_summary=overrides.get('branch_gate_summary', 'phi' if k_paths >= 6 else None),
            router_summary=overrides.get('router_summary'),
            expert_summary=overrides.get('expert_summary'),
            dense_single_width=defaults['dense_single_width'],
            dense_two_width=defaults['dense_two_width'],
        )

    model_intact = _build()
    if args.removal_kind == 'whole':
        retrained = {
            'router': _build(placement='input'),
            'experts': _build(placement='gate'),
            'all': _build(placement='onepass'),
        }
    else:
        retrained = {
            'router': _build(router_summary='zero', expert_summary='phi'),
            'experts': _build(router_summary='phi', expert_summary='zero'),
            'all': _build(
                router_summary='zero',
                expert_summary='zero',
                stage1_summary='zero',
                stage1_text_summary='zero' if args.k_paths >= 6 else None,
                stage1_av_summary='zero' if args.k_paths >= 6 else None,
                fusion_summary='zero' if args.k_paths >= 4 else None,
                branch_gate_summary='zero' if args.k_paths >= 6 else None,
            ),
        }
        if args.k_paths == 4 and backbone == 'multimodal_9branch':
            retrained['first_stage'] = _build(stage1_summary='zero')
            retrained['view_fusion'] = _build(fusion_summary='zero')
        elif args.k_paths == 6 and backbone == 'multimodal_9branch':
            retrained['first_stage_text'] = _build(stage1_text_summary='zero', stage1_av_summary='phi')
            retrained['first_stage_av'] = _build(stage1_text_summary='phi', stage1_av_summary='zero')
            retrained['view_fusion'] = _build(fusion_summary='zero')
            retrained['branch_gates'] = _build(branch_gate_summary='zero')

    return inspect_structural_check(model_intact, retrained_models=retrained, removal_kind=args.removal_kind)


def cmd_val_frozen_protocol(args):
    with open(args.input_json, 'r', encoding='utf-8') as f:
        payload = json.load(f)

    def _run_one(item):
        return evaluate_validation_frozen_protocol(
            item['val_Rel_singles'],
            item['val_Rec_all'],
            item['val_Rec_singles'],
            item['test_Rel_singles'],
            item['test_Nec_singles'],
            item['test_Rec_all'],
            keeps_param_count=item.get('keeps_param_count', True),
            shared_upstream_source=item.get('shared_upstream_source', True),
            probe_threshold=args.probe_threshold,
            borderline_band=(args.borderline_low, args.borderline_high),
            decision_threshold=args.decision_threshold,
            n_seeds=item.get('n_seeds', 5),
        )

    if isinstance(payload, list):
        return {item.get('name', str(i)): _run_one(item) for i, item in enumerate(payload)}
    if 'val_Rel_singles' in payload:
        return _run_one(payload)
    return {name: _run_one(item) for name, item in payload.items()}


def cmd_protocol_check(args):
    with open(args.input_json, 'r', encoding='utf-8') as f:
        settings_list = json.load(f)
    check_res = evaluate_check_suite(
        settings_list,
        probe_thresholds=tuple(args.probe_thresholds),
        default_threshold=args.probe_threshold,
        borderline_band=(args.borderline_low, args.borderline_high),
    )
    offset_res = evaluate_offset_sources(
        settings_list,
        fixed_offset=args.fixed_offset,
        probe_threshold=args.probe_threshold,
        borderline_band=(args.borderline_low, args.borderline_high),
    )
    return {'table9a_check': check_res, 'table9b_offset_sources': offset_res}


def cmd_single_seed(args):
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return evaluate_single_seed_calibration(data)


def cmd_subsets(args):
    with open(args.arms_json, 'r', encoding='utf-8') as f:
        arm_paths = json.load(f)
    with open(args.weights_json, 'r', encoding='utf-8') as f:
        weights = {k: float(v) for k, v in json.load(f).items()}
    records_by_arm = {k: load_arm_records(paths) for k, paths in arm_paths.items()}
    first_arm = next(iter(records_by_arm.values()))
    if first_arm and first_arm[0] and 'labels' not in first_arm[0][0]:
        raise ValueError(
            'Subset contrasts require turn-level dialogue pickles (*_dialogues.pk) with labels and speakers.'
        )
    return evaluate_subset_contrasts(
        records_by_arm,
        weights,
        n_classes=args.n_classes,
        n_draws=args.draws,
        seed=args.seed,
    )


def cmd_loo(args):
    arms = align_dialogue_records({'a': load_arm_records(args.arm_a), 'b': load_arm_records(args.arm_b)})
    arm_a, arm_b = arms['a'], arms['b']
    n_seeds = len(arm_a)
    n_dlg = _num_dialogues(arm_a[0])
    n_classes = _infer_n_classes({'a': arm_a, 'b': arm_b})
    stats_a = [_precompute_dialogue_stats(s, n_classes) for s in arm_a]
    stats_b = [_precompute_dialogue_stats(s, n_classes) for s in arm_b]

    def _mean_gap(seed_ids, dlg_ids):
        w = np.zeros(n_dlg, dtype=np.float64)
        w[dlg_ids] = 1.0
        vals = [
            _wf1_from_stats(stats_a[s], w) - _wf1_from_stats(stats_b[s], w)
            for s in seed_ids
        ]
        return float(np.mean(vals))

    all_seeds = list(range(n_seeds))
    all_dlgs = list(range(n_dlg))
    if args.unit == 'seed':
        gaps = [_mean_gap([s for s in all_seeds if s != drop], all_dlgs) for drop in all_seeds]
    elif args.group_json:
        with open(args.group_json, 'r', encoding='utf-8') as f:
            group_map = json.load(f)
        groups = sorted({group_map[str(arm_a[0][d]['id'])] for d in all_dlgs})
        gaps = [
            _mean_gap(all_seeds, [d for d in all_dlgs if group_map[str(arm_a[0][d]['id'])] != g])
            for g in groups
        ]
    else:
        gaps = [_mean_gap(all_seeds, [d for d in all_dlgs if d != drop]) for drop in all_dlgs]
    return {'unit': args.unit, 'min': float(min(gaps)), 'max': float(max(gaps)), 'n_units': len(gaps)}


def cmd_pool(args):
    with open(args.estimates_json, 'r', encoding='utf-8') as f:
        estimates = json.load(f)
    return inverse_variance_pool(estimates)


def cmd_profile(args):
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    ds_cfg = cfg['datasets'][args.dataset]
    defaults = cfg['defaults']
    feat_set = ds_cfg['default_feature_set'] if args.feature_set == 'auto' else args.feature_set
    dims = ds_cfg['feature_dims'][feat_set]
    backbone = ds_cfg.get('default_backbone', 'multimodal_9branch') if args.backbone == 'auto' else args.backbone
    device = 'cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu'

    if backbone != 'multimodal_9branch':
        model = SingleStreamMoE(
            backbone=backbone,
            d_text=dims['text'],
            d_visual=dims['visual'],
            d_audio=dims['audio'],
            n_heads=defaults['n_heads'],
            n_classes=ds_cfg['n_classes'],
            hidden_dim=defaults['single_stream_hidden_dim'],
            n_speakers=ds_cfg['n_speakers'],
            dropout=defaults['dropout'],
            num_experts=defaults['num_experts'],
            placement=args.placement,
            expert_cond=args.expert_cond,
            top_k=args.top_k,
            variant=args.variant,
        )
    else:
        model = TAMEDModel(
            dataset=args.dataset,
            temp=ds_cfg['temp'],
            d_text=dims['text'],
            d_visual=dims['visual'],
            d_audio=dims['audio'],
            n_heads=defaults['n_heads'],
            n_classes=ds_cfg['n_classes'],
            hidden_dim=defaults['hidden_dim'],
            n_speakers=ds_cfg['n_speakers'],
            dropout=defaults['dropout'],
            num_experts=defaults['num_experts'],
            placement=args.placement,
            expert_cond=args.expert_cond,
            variant=args.variant,
            top_k=args.top_k,
            dense_single_width=defaults['dense_single_width'],
            dense_two_width=defaults['dense_two_width'],
        )

    seq_len = args.seq_len
    sample_inputs = (
        torch.randn(seq_len, 1, dims['text']),
        torch.randn(seq_len, 1, dims['visual']),
        torch.randn(seq_len, 1, dims['audio']),
        torch.ones(1, seq_len),
        torch.eye(ds_cfg['n_speakers'])[torch.arange(seq_len) % ds_cfg['n_speakers']].unsqueeze(0),
        [seq_len],
    )
    return profile_model(model, sample_inputs, n_warmup=args.warmup, n_passes=args.passes, device=device)


def parse_args():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_exp = sub.add_parser('export')
    p_exp.add_argument('--dialogues', nargs='+', required=True)
    p_exp.add_argument('--n-classes', type=int, required=True)
    p_exp.add_argument('--out-dir', required=True)

    p_cmp = sub.add_parser('compare')
    p_cmp.add_argument('--arm-a', nargs='+', required=True)
    p_cmp.add_argument('--arm-b', nargs='+', required=True)
    p_cmp.add_argument('--draws', type=int, default=10000)
    p_cmp.add_argument('--bonferroni-m', type=int, default=1)
    p_cmp.add_argument('--ni-margin', type=float, default=None)
    p_cmp.add_argument('--tost-margin', type=float, default=None)
    p_cmp.add_argument('--seed', type=int, default=42)

    p_cc = sub.add_parser('compare-contrast')
    p_cc.add_argument('--arms-json', required=True)
    p_cc.add_argument('--weights-json', required=True)
    p_cc.add_argument('--draws', type=int, default=10000)
    p_cc.add_argument('--bonferroni-m', type=int, default=1)
    p_cc.add_argument('--ni-margin', type=float, default=None)
    p_cc.add_argument('--tost-margin', type=float, default=None)
    p_cc.add_argument('--seed', type=int, default=42)

    p_rec = sub.add_parser('recovery-accounts')
    p_rec.add_argument('--input-json', default=None)
    p_rec.add_argument('--kpath-json', default=None)
    p_rec.add_argument('--fourpath-json', default=None)
    p_rec.add_argument('--threshold', type=float, default=0.15)
    p_rec.add_argument('--fixed-offset', type=float, default=None)
    p_rec.add_argument('--probe-threshold', type=float, default=0.08)
    p_rec.add_argument('--borderline-low', type=float, default=0.10)
    p_rec.add_argument('--borderline-high', type=float, default=0.20)

    p_rel = sub.add_parser('reliability')
    p_rel.add_argument('--dialogue-arms-json', default=None)
    p_rel.add_argument('--input-json', default=None)
    p_rel.add_argument('--threshold', type=float, default=0.15)
    p_rel.add_argument('--fixed-offset', type=float, default=0.20)
    p_rel.add_argument('--draws', type=int, default=10000)
    p_rel.add_argument('--seed', type=int, default=42)

    p_red = sub.add_parser('redundancy-compare')
    p_red.add_argument('--dialogue-arms-json', required=True)
    p_red.add_argument('--draws', type=int, default=10000)
    p_red.add_argument('--alpha', type=float, default=0.05)
    p_red.add_argument('--seed', type=int, default=42)

    p_str = sub.add_parser('structural-check')
    p_str.add_argument('--config', default=str(REPO_ROOT / 'configs' / 'datasets.json'))
    p_str.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'EmoryNLP'])
    p_str.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
    p_str.add_argument('--backbone', default='auto')
    p_str.add_argument('--variant', default='tamed')
    p_str.add_argument('--placement', default='joint')
    p_str.add_argument('--expert-cond', default='dynamic')
    p_str.add_argument('--top-k', type=int, default=0)
    p_str.add_argument('--separate-stage2', action='store_true')
    p_str.add_argument('--removal-kind', default='bias', choices=['bias', 'whole'])
    p_str.add_argument('--k-paths', type=int, default=2, choices=[2, 4, 6])

    p_vf = sub.add_parser('val-frozen-protocol')
    p_vf.add_argument('--input-json', required=True)
    p_vf.add_argument('--probe-threshold', type=float, default=0.08)
    p_vf.add_argument('--borderline-low', type=float, default=0.10)
    p_vf.add_argument('--borderline-high', type=float, default=0.20)
    p_vf.add_argument('--decision-threshold', type=float, default=0.15)

    p_chk = sub.add_parser('protocol-check')
    p_chk.add_argument('--input-json', required=True)
    p_chk.add_argument('--fixed-offset', type=float, default=0.20)
    p_chk.add_argument('--probe-threshold', type=float, default=0.08)
    p_chk.add_argument('--probe-thresholds', nargs='+', type=float, default=[0.06, 0.07, 0.08, 0.10])
    p_chk.add_argument('--borderline-low', type=float, default=0.10)
    p_chk.add_argument('--borderline-high', type=float, default=0.20)

    p_ss = sub.add_parser('single-seed')
    p_ss.add_argument('--input-json', required=True)

    p_sub = sub.add_parser('subsets')
    p_sub.add_argument('--arms-json', required=True)
    p_sub.add_argument('--weights-json', required=True)
    p_sub.add_argument('--n-classes', type=int, default=None)
    p_sub.add_argument('--draws', type=int, default=10000)
    p_sub.add_argument('--seed', type=int, default=42)

    p_loo = sub.add_parser('loo')
    p_loo.add_argument('--arm-a', nargs='+', required=True)
    p_loo.add_argument('--arm-b', nargs='+', required=True)
    p_loo.add_argument('--unit', default='dialogue', choices=['dialogue', 'seed'])
    p_loo.add_argument('--group-json', default=None)

    p_pool = sub.add_parser('pool')
    p_pool.add_argument('--estimates-json', required=True)

    p_prof = sub.add_parser('profile')
    p_prof.add_argument('--config', default=str(REPO_ROOT / 'configs' / 'datasets.json'))
    p_prof.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'EmoryNLP'])
    p_prof.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
    p_prof.add_argument('--backbone', default='auto')
    p_prof.add_argument('--variant', default='tamed')
    p_prof.add_argument('--placement', default='gate')
    p_prof.add_argument('--expert-cond', default='dynamic')
    p_prof.add_argument('--top-k', type=int, default=0)
    p_prof.add_argument('--seq-len', type=int, default=48)
    p_prof.add_argument('--warmup', type=int, default=5)
    p_prof.add_argument('--passes', type=int, default=50)
    p_prof.add_argument('--no-cuda', action='store_true')

    parser.add_argument('--out-json', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    handlers = {
        'export': lambda a: export_confusion_matrices(a.dialogues, a.n_classes, a.out_dir),
        'compare': cmd_compare,
        'compare-contrast': cmd_compare_contrast,
        'recovery-accounts': cmd_recovery_accounts,
        'reliability': cmd_reliability,
        'redundancy-compare': cmd_redundancy_compare,
        'structural-check': cmd_structural_check,
        'val-frozen-protocol': cmd_val_frozen_protocol,
        'protocol-check': cmd_protocol_check,
        'single-seed': cmd_single_seed,
        'subsets': cmd_subsets,
        'loo': cmd_loo,
        'pool': cmd_pool,
        'profile': cmd_profile,
    }
    res = handlers[args.cmd](args)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
