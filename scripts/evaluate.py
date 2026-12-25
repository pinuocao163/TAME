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

from src.diagnostics import profile_model
from src.metrics import (
    bias_switch_repair_rates,
    bonferroni_alpha,
    carryover_and_margin,
    crossed_bootstrap_ci,
    crossed_contrast_bootstrap_ci,
    evaluate_kpath_calibration,
    evaluate_recovery_suite,
    evaluate_single_seed_calibration,
    feasibility_certificate,
    inverse_variance_pool,
    non_inferiority_test,
    paired_contrast_bootstrap_ci,
    paired_dialogue_bootstrap_ci,
    tost_equivalence_test,
    wf1_from_counts,
)
from src.models import SingleStreamMoE, TAMEDModel


def load_dialogue_file(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def export_confusion_matrices(dialogue_paths, n_classes, out_dir, lengths_json=None):
    os.makedirs(out_dir, exist_ok=True)
    seed_cms = {}
    subset_counts = {
        'total_dialogues': 0,
        'total_turns': 0,
        'speaker_switch': 0,
        'speaker_same': 0,
        'emotion_shift': 0,
        'emotion_stable': 0,
        'set_E_switch_and_shift': 0,
        'short_le_3_words': 0,
        'long_gt_3_words': 0,
    }
    word_lengths = {}
    if lengths_json:
        with open(lengths_json, 'r', encoding='utf-8') as f:
            word_lengths = json.load(f)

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
                dlg_words = word_lengths.get(str(rec['id']), [])
                for i in range(len(y)):
                    if i > 0:
                        sw = spk[i] != spk[i - 1]
                        sh = y[i] != y[i - 1]
                        subset_counts['speaker_switch' if sw else 'speaker_same'] += 1
                        subset_counts['emotion_shift' if sh else 'emotion_stable'] += 1
                        if sw and sh:
                            subset_counts['set_E_switch_and_shift'] += 1
                    if i < len(dlg_words):
                        if dlg_words[i] <= 3:
                            subset_counts['short_le_3_words'] += 1
                        else:
                            subset_counts['long_gt_3_words'] += 1
        seed_cms[str(s_idx)] = {'source': os.path.basename(path), 'confusion_matrices': per_dlg}

    cm_payload = {'n_classes': n_classes, 'seeds': seed_cms}
    with open(os.path.join(out_dir, 'confusion_matrices.json'), 'w', encoding='utf-8') as f:
        json.dump(cm_payload, f, indent=2)
    with open(os.path.join(out_dir, 'subset_counts.json'), 'w', encoding='utf-8') as f:
        json.dump({'subset_counts': subset_counts}, f, indent=2)
    return {'out_dir': out_dir, 'n_seeds': len(dialogue_paths), 'subset_counts': subset_counts}


def cmd_compare(args):
    arm_a = [load_dialogue_file(p) for p in args.arm_a]
    arm_b = [load_dialogue_file(p) for p in args.arm_b]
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
    records_by_arm = {k: [load_dialogue_file(p) for p in paths] for k, paths in arm_paths.items()}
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
    if args.input_json:
        with open(args.input_json, 'r', encoding='utf-8') as f:
            settings = json.load(f)
        result['recovery_suite'] = evaluate_recovery_suite(settings, threshold=args.threshold)
    if args.fourpath_json:
        with open(args.fourpath_json, 'r', encoding='utf-8') as f:
            fp_data = json.load(f)
        fp_out = {}
        for name, cfg in fp_data.items():
            fp_out[name] = evaluate_kpath_calibration(
                cfg['J'],
                cfg['F_singles'],
                cfg['T_singles'],
                cfg['F_all'],
                cfg['T_all'],
                shared_keys=cfg.get('shared_keys', ['router', 'experts']),
            )
        result['fourpath'] = fp_out
    return result


def cmd_single_seed(args):
    with open(args.input_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return evaluate_single_seed_calibration(data)


def cmd_diagnostics(args):
    zero_seeds = [load_dialogue_file(p) for p in args.zero_dialogues]
    phi_seeds = [load_dialogue_file(p) for p in args.phi_dialogues]
    co_zero = [carryover_and_margin(s) for s in zero_seeds]
    co_phi = [carryover_and_margin(s) for s in phi_seeds]
    repairs = [bias_switch_repair_rates(r0, r1) for r0, r1 in zip(zero_seeds, phi_seeds)]
    return {
        'zero_carryover_mean': float(np.mean([x['carryover_rate'] for x in co_zero])),
        'phi_carryover_mean': float(np.mean([x['carryover_rate'] for x in co_phi])),
        'zero_margin_mean': float(np.mean([x['mean_margin'] for x in co_zero])),
        'phi_margin_mean': float(np.mean([x['mean_margin'] for x in co_phi])),
        'corrected_pct_mean': float(np.mean([x['corrected_pct'] for x in repairs])),
        'broken_pct_mean': float(np.mean([x['broken_pct'] for x in repairs])),
        'net_gain_pct_mean': float(np.mean([x['net_gain_pct'] for x in repairs])),
        'per_seed_repairs': repairs,
    }


def cmd_loo(args):
    arm_a = [load_dialogue_file(p) for p in args.arm_a]
    arm_b = [load_dialogue_file(p) for p in args.arm_b]
    n_seeds = len(arm_a)
    n_dlg = len(arm_a[0])

    def _mean_gap(seed_ids, dlg_ids):
        vals = []
        for s in seed_ids:
            ya, pa = [], []
            yb, pb = [], []
            for d in dlg_ids:
                ya.extend(arm_a[s][d]['labels'])
                pa.extend(arm_a[s][d]['preds'])
                yb.extend(arm_b[s][d]['labels'])
                pb.extend(arm_b[s][d]['preds'])
            vals.append(wf1_from_counts(ya, pa) - wf1_from_counts(yb, pb))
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
    device = 'cuda' if (torch.cuda.is_available() and not args.no_cuda) else 'cpu'

    if args.backbone != 'multimodal_9branch':
        model = SingleStreamMoE(
            backbone=args.backbone,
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


def cmd_feasibility(args):
    with open(args.margins_json, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    if isinstance(payload, list) and payload and isinstance(payload[0], list) and isinstance(payload[0][0], list):
        certs = [feasibility_certificate(m, verify_exact=True) for m in payload]
        feasible_rate = float(np.mean([1.0 if c['feasible'] else 0.0 for c in certs]))
        return {'n_turns': len(certs), 'feasible_rate': feasible_rate, 'certificates': certs}
    return feasibility_certificate(payload, verify_exact=True)


def parse_args():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='cmd', required=True)

    p_exp = sub.add_parser('export')
    p_exp.add_argument('--dialogues', nargs='+', required=True)
    p_exp.add_argument('--n-classes', type=int, required=True)
    p_exp.add_argument('--out-dir', required=True)
    p_exp.add_argument('--lengths-json', default=None)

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
    p_rec.add_argument('--fourpath-json', default=None)
    p_rec.add_argument('--threshold', type=float, default=0.15)

    p_ss = sub.add_parser('single-seed')
    p_ss.add_argument('--input-json', required=True)

    p_diag = sub.add_parser('diagnostics')
    p_diag.add_argument('--zero-dialogues', nargs='+', required=True)
    p_diag.add_argument('--phi-dialogues', nargs='+', required=True)

    p_loo = sub.add_parser('loo')
    p_loo.add_argument('--arm-a', nargs='+', required=True)
    p_loo.add_argument('--arm-b', nargs='+', required=True)
    p_loo.add_argument('--unit', default='dialogue', choices=['dialogue', 'seed'])
    p_loo.add_argument('--group-json', default=None)

    p_pool = sub.add_parser('pool')
    p_pool.add_argument('--estimates-json', required=True)

    p_prof = sub.add_parser('profile')
    p_prof.add_argument('--config', default=str(REPO_ROOT / 'configs' / 'datasets.json'))
    p_prof.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED'])
    p_prof.add_argument('--feature-set', default='auto', choices=['auto', 'sdt', 'wavlm_clip', 'affectdenseface'])
    p_prof.add_argument('--backbone', default='multimodal_9branch')
    p_prof.add_argument('--variant', default='tamed')
    p_prof.add_argument('--placement', default='gate')
    p_prof.add_argument('--expert-cond', default='additive')
    p_prof.add_argument('--top-k', type=int, default=0)
    p_prof.add_argument('--seq-len', type=int, default=48)
    p_prof.add_argument('--warmup', type=int, default=5)
    p_prof.add_argument('--passes', type=int, default=50)
    p_prof.add_argument('--no-cuda', action='store_true')

    p_feas = sub.add_parser('feasibility')
    p_feas.add_argument('--margins-json', required=True)

    parser.add_argument('--out-json', default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    handlers = {
        'export': lambda a: export_confusion_matrices(a.dialogues, a.n_classes, a.out_dir, a.lengths_json),
        'compare': cmd_compare,
        'compare-contrast': cmd_compare_contrast,
        'recovery-accounts': cmd_recovery_accounts,
        'single-seed': cmd_single_seed,
        'diagnostics': cmd_diagnostics,
        'loo': cmd_loo,
        'pool': cmd_pool,
        'profile': cmd_profile,
        'feasibility': cmd_feasibility,
    }
    res = handlers[args.cmd](args)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
