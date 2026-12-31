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
    _build_dialogue_union_index,
    _infer_n_classes,
    _num_dialogues,
    _precompute_dialogue_stats,
    _prepare_metric_records_and_stats,
    _wf1_from_stats,
    align_dialogue_records,
    bonferroni_alpha,
    check_calibration_protocol,
    compare_pathway_decisions,
    compare_redundancy_estimators_bootstrap,
    crossed_bootstrap_ci,
    crossed_contrast_bootstrap_ci,
    evaluate_band_sensitivity,
    evaluate_calibration_reliability,
    evaluate_calibration_reliability_crossed,
    evaluate_check_suite,
    evaluate_kpath_calibration,
    evaluate_offset_sources,
    evaluate_protocol_uncertainty,
    evaluate_ranking_pairs,
    evaluate_recovery_suite,
    evaluate_single_seed_calibration,
    evaluate_subset_contrasts,
    evaluate_validation_frozen_protocol,
    extract_kpath_differences,
    filter_dialogue_subset,
    inverse_variance_pool,
    load_arm_records,
    non_inferiority_test,
    paired_contrast_bootstrap_ci,
    paired_dialogue_bootstrap_ci,
    search_ranked_design,
    select_removal_set,
    summarize_protocol_budget,
    tost_equivalence_test,
)
from src.models import DialogueActTransformer, SingleStreamMoE, TAMEDModel


def load_dialogue_file(path):
    with open(path, 'rb') as f:
        return pickle.load(f)


def export_confusion_matrices(dialogue_paths, n_classes, out_dir, seeds=None):
    if seeds is None:
        seeds = range(len(dialogue_paths))
    if not dialogue_paths or len(seeds) != len(dialogue_paths) or len(set(seeds)) != len(seeds):
        raise ValueError('Provide one unique seed per dialogue file, in the same order')
    os.makedirs(out_dir, exist_ok=True)
    seed_cms = {}
    counts_by_seed = {}
    subsets = ('speaker_switch', 'speaker_same', 'emotion_shift', 'emotion_stable')

    def confusion(rec):
        y, p = rec['labels'], rec['preds']
        if len(y) != len(p) or any(not 0 <= c < n_classes for c in [*y, *p]):
            raise ValueError(f"Invalid labels or predictions for dialogue {rec['id']!r}")
        cm = np.zeros((n_classes, n_classes), dtype=int)
        np.add.at(cm, (np.asarray(y, dtype=int), np.asarray(p, dtype=int)), 1)
        return cm

    for seed, path in zip(seeds, dialogue_paths):
        records = load_dialogue_file(path)
        per_dlg, per_dlg_subsets = {}, {}
        for rec in records:
            key = str(rec['id'])
            if key in per_dlg or len(rec['speakers']) != len(rec['labels']):
                raise ValueError(f'Duplicate ID or misaligned speaker sequence: {key!r}')
            per_dlg[key] = confusion(rec).tolist()
            per_dlg_subsets[key] = {}
        counts = {'total_dialogues': len(records), 'total_turns': sum(len(rec['labels']) for rec in records)}
        for subset in subsets:
            counts[subset] = 0
            for rec in filter_dialogue_subset(records, subset):
                cm = confusion(rec)
                per_dlg_subsets[str(rec['id'])][subset] = cm.tolist()
                counts[subset] += int(cm.sum())
        counts_by_seed[str(seed)] = counts
        seed_cms[str(seed)] = {
            'source': os.path.basename(path), 'confusion_matrices': per_dlg,
            'subset_confusion_matrices': per_dlg_subsets,
        }

    cm_payload = {'n_classes': n_classes, 'seeds': seed_cms}
    subset_counts = next(iter(counts_by_seed.values()))
    counts_payload = {'subset_counts': subset_counts, 'subset_counts_by_seed': counts_by_seed}
    with open(os.path.join(out_dir, 'confusion_matrices.json'), 'w', encoding='utf-8') as f:
        json.dump(cm_payload, f, indent=2)
    with open(os.path.join(out_dir, 'subset_counts.json'), 'w', encoding='utf-8') as f:
        json.dump(counts_payload, f, indent=2)
    return {'out_dir': out_dir, 'n_seeds': len(dialogue_paths), **counts_payload}


def _parse_label_names(spec):
    if not spec:
        return None
    p = Path(spec)
    if p.exists():
        payload = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(payload, dict):
            return payload.get('label_names')
        return list(payload)
    return [s.strip() for s in str(spec).split(',') if s.strip()]


def cmd_compare(args):
    arm_a = load_arm_records(args.arm_a)
    arm_b = load_arm_records(args.arm_b)
    metric = getattr(args, 'metric', 'wf1')
    label_names = _parse_label_names(getattr(args, 'label_names', None))
    alpha = bonferroni_alpha(0.05, args.bonferroni_m) if args.bonferroni_m > 1 else 0.05
    paired = paired_dialogue_bootstrap_ci(
        arm_a, arm_b, n_draws=args.draws, alpha=alpha, seed=args.seed, metric=metric, label_names=label_names
    )
    crossed = crossed_bootstrap_ci(
        arm_a, arm_b, n_draws=args.draws, alpha=alpha, seed=args.seed, metric=metric, label_names=label_names
    )
    out = {'alpha': alpha, 'metric': metric, 'paired': paired, 'crossed': crossed}
    if args.ni_margin is not None:
        out['non_inferiority_paired'] = non_inferiority_test(paired, margin=args.ni_margin)
        out['non_inferiority_crossed'] = non_inferiority_test(crossed, margin=args.ni_margin)
    if args.tost_margin is not None:
        paired_90 = paired_dialogue_bootstrap_ci(
            arm_a, arm_b, n_draws=args.draws, alpha=0.10, seed=args.seed, metric=metric, label_names=label_names
        )
        crossed_90 = crossed_bootstrap_ci(
            arm_a, arm_b, n_draws=args.draws, alpha=0.10, seed=args.seed, metric=metric, label_names=label_names
        )
        out['tost_paired'] = tost_equivalence_test(paired_90, margin=args.tost_margin)
        out['tost_crossed'] = tost_equivalence_test(crossed_90, margin=args.tost_margin)
    return out


def load_contrast(arms_json, weights_json):
    with open(arms_json, 'r', encoding='utf-8') as f:
        arm_paths = json.load(f)
    with open(weights_json, 'r', encoding='utf-8') as f:
        weights = {k: float(v) for k, v in json.load(f).items()}
    if not weights or not weights.keys() <= arm_paths.keys():
        raise ValueError('Provide dialogue files for each contrast weight')
    return {k: load_arm_records(arm_paths[k]) for k in weights}, weights


def cmd_compare_contrast(args):
    records_by_arm, weights = load_contrast(args.arms_json, args.weights_json)
    metric = getattr(args, 'metric', 'wf1')
    label_names = _parse_label_names(getattr(args, 'label_names', None))
    alpha = bonferroni_alpha(0.05, args.bonferroni_m) if args.bonferroni_m > 1 else 0.05
    paired = paired_contrast_bootstrap_ci(
        records_by_arm, weights, n_draws=args.draws, alpha=alpha, seed=args.seed,
        metric=metric, label_names=label_names,
    )
    crossed = crossed_contrast_bootstrap_ci(
        records_by_arm, weights, n_draws=args.draws, alpha=alpha, seed=args.seed,
        metric=metric, label_names=label_names,
    )
    out = {'alpha': alpha, 'metric': metric, 'weights': weights, 'paired': paired, 'crossed': crossed}
    if args.ni_margin is not None:
        out['non_inferiority_paired'] = non_inferiority_test(paired, margin=args.ni_margin)
        out['non_inferiority_crossed'] = non_inferiority_test(crossed, margin=args.ni_margin)
    if args.tost_margin is not None:
        paired_90 = paired_contrast_bootstrap_ci(
            records_by_arm, weights, n_draws=args.draws, alpha=0.10, seed=args.seed,
            metric=metric, label_names=label_names,
        )
        crossed_90 = crossed_contrast_bootstrap_ci(
            records_by_arm, weights, n_draws=args.draws, alpha=0.10, seed=args.seed,
            metric=metric, label_names=label_names,
        )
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
        for name, cfg in kp_data.items():
            encoder = cfg.get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen')
            rel_s, nec_s, _, rel_all, nec_all, _ = extract_kpath_differences(cfg)
            kp_out[name] = evaluate_kpath_calibration(
                rel_singles=rel_s,
                nec_singles=nec_s,
                rel_all=rel_all,
                nec_all=nec_all,
                shared_keys=cfg.get('shared_keys', ['router', 'experts']),
                fixed_offset=fixed_off,
                keeps_param_count=cfg.get('keeps_param_count', True),
                shared_upstream_source=cfg.get('shared_upstream_source', True),
                probe_threshold=args.probe_threshold,
                borderline_band=(args.borderline_low, args.borderline_high),
                n_seeds=cfg.get('n_seeds', 5),
                decision_threshold=args.threshold,
                reference_offset=cfg.get('reference_offset') if args.probe_first_offset is None else args.probe_first_offset,
                is_frozen=(encoder == 'frozen'),
            )
        result['kpath'] = kp_out
        grouped = {}
        for name, estimates in kp_out.items():
            encoder = kp_data[name].get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen')
            for bucket in (encoder, 'test_total'):
                policies = grouped.setdefault(bucket, {})
                for policy, row in estimates['decision_comparison'].items():
                    totals = policies.setdefault(policy, dict.fromkeys(row, 0))
                    for key in ('training_runs', 'wrong', 'pathways', 'calibrated_pathways'):
                        totals[key] += row[key]
                    errors = [value for value in (totals['max_error'], row['max_error']) if value is not None]
                    totals['max_error'] = max(errors) if totals['calibrated_pathways'] else None
        result['table12_decision_comparison'] = grouped
        result['table13_band_sensitivity'] = evaluate_band_sensitivity(kp_data, fixed_offset=fixed_off)
        result['tolerance_sweep'] = replay_tolerances(kp_out, kp_data, args, fixed_off)
        result['kpath_budget'] = summarize_protocol_budget(list(kp_out.values()), min_k=3)
        result['ranking_pairs'] = evaluate_ranking_pairs(kp_data)
        accepted_kp = {name: kp_data[name] for name, res in kp_out.items() if res['protocol']['accepted']}
        if accepted_kp:
            result['ranking_pairs_accepted'] = evaluate_ranking_pairs(accepted_kp)
    return result


def replay_tolerances(estimates, settings, args, fixed_offset):
    """Replay the paper's tolerance sweep using single-pathway scores."""
    sweep = {}
    half_width = (args.borderline_high - args.borderline_low) / 2
    for cent in range(5, 26):
        tolerance = cent / 100
        band = (tolerance - half_width, tolerance + half_width)
        totals = {}
        for name, entry in estimates.items():
            arm = settings[name]
            rel = {key: scores['Rel'] for key, scores in entry['pathways'].items()}
            nec = {key: scores['Nec'] for key, scores in entry['pathways'].items()}
            control = entry['control']['Rec']
            seeds = arm.get('n_seeds', 5)
            original = entry['protocol']
            plan = check_calibration_protocol(
                rel, control, rec_probe=original['rec_probe'], n_seeds=seeds,
                keeps_param_count=original['keeps_param_count'],
                shared_upstream_source=original['shared_upstream_source'],
                probe_threshold=args.probe_threshold, borderline_band=band,
                reference_offset=original['reference_offset'],
            )
            rows = compare_pathway_decisions(rel, nec, control, plan, fixed_offset=fixed_offset,
                                             threshold=tolerance, n_seeds=seeds, ablation_borderline=True,
                                             is_frozen=(arm.get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen') == 'frozen'))
            for strategy, row in rows.items():
                totals_for_strategy = totals.setdefault(strategy, {'training_runs': 0, 'wrong': 0})
                for key in totals_for_strategy:
                    totals_for_strategy[key] += row[key]
        sweep[f'{tolerance:.2f}'] = totals
    return sweep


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

    if backbone == 'dialogue_act_transformer':
        default_kind = 'residual' if args.dataset in ('PubMedRCT', 'CoNLL2003') else 'bias'
        pathway_kind = default_kind if args.removal_kind is None else args.removal_kind
        if pathway_kind not in ('bias', 'residual', 'skip', 'head'):
            raise ValueError(f'DialogueActTransformer supports bias, residual, skip, or head removal (got {pathway_kind!r})')
        n_layers = ds_cfg.get('n_layers', 4)
        n_heads = ds_cfg.get('n_heads', defaults['n_heads'])
        k_items = range(1, (n_heads if pathway_kind == 'head' else n_layers) + 1)

        def build_act(removed):
            return DialogueActTransformer(
                dims['text'], defaults['single_stream_hidden_dim'], n_heads,
                ds_cfg['n_classes'], ds_cfg['n_speakers'], ds_cfg.get('dropout', defaults['dropout']),
                ['zero' if i in removed else 'phi' for i in k_items],
                ffn_width=ds_cfg.get('ffn_width'),
                pathway_kind=pathway_kind,
                n_layers=n_layers,
            )

        prefix = 'head' if pathway_kind == 'head' else 'layer'
        removals = {f'{prefix}_{i}': build_act({i}) for i in k_items}
        removals['all'] = build_act(set(k_items))
        return inspect_structural_check(build_act(set()), retrained_models=removals, removal_kind=pathway_kind)

    if args.removal_kind in ('residual', 'skip', 'head'):
        raise ValueError(f'{args.removal_kind!r} removal is defined for the plain Transformer (DialogueActTransformer)')
    removal_kind = args.removal_kind or 'bias'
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
    if removal_kind == 'whole':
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

    return inspect_structural_check(model_intact, retrained_models=retrained, removal_kind=removal_kind)


def cmd_val_frozen_protocol(args):
    with open(args.input_json, 'r', encoding='utf-8') as f:
        payload = json.load(f)
    with (REPO_ROOT / 'configs' / 'datasets.json').open(encoding='utf-8') as f:
        bias_priors = json.load(f)['defaults']['bias_probe_priors']

    def _run_one(item):
        if 'J' in item:
            names = item['F_singles']
            arms = {'J': item['J'], 'F_all': item['F_all'], 'T_all': item['T_all']}
            for key in names:
                arms[f'F:{key}'] = item['F_singles'][key]
                arms[f'T:{key}'] = item['T_singles'][key]
            scores, seeds = {}, None
            for arm, paths in arms.items():
                paths = [paths] if isinstance(paths, str) else paths
                paired = {}
                for path in paths:
                    with open(path, encoding='utf-8') as stream:
                        run = json.load(stream)
                    if run['seed'] in paired or any(run.get(f'{split}_wf1_raw') is None for split in ('valid', 'test')):
                        raise ValueError(f'Arm {arm!r} needs unique seeds with both validation and test scores')
                    paired[run['seed']] = run
                if not paired or (seeds is not None and paired.keys() != seeds):
                    raise ValueError(f'Arm {arm!r} needs the same seeds as the intact arm')
                seeds = paired.keys()
                scores[arm] = {split: float(np.mean([run[f'{split}_wf1_raw'] for run in paired.values()]))
                               for split in ('valid', 'test')}
            item = {
                **item, 'n_seeds': len(seeds),
                'val_Rel_singles': {k: scores['J']['valid'] - scores[f'F:{k}']['valid'] for k in names},
                'val_Rec_singles': {k: scores[f'T:{k}']['valid'] - scores[f'F:{k}']['valid'] for k in names},
                'val_Rec_all': scores['T_all']['valid'] - scores['F_all']['valid'],
                'test_Rel_singles': {k: scores['J']['test'] - scores[f'F:{k}']['test'] for k in names},
                'test_Nec_singles': {k: scores['J']['test'] - scores[f'T:{k}']['test'] for k in names},
                'test_Rec_all': scores['T_all']['test'] - scores['F_all']['test'],
            }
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
            reference_offset=item.get('reference_offset', args.probe_first_offset if args.probe_first_offset is not None
                                      else bias_priors.get(item.get('corpus'))),
        )

    if isinstance(payload, list):
        return {item.get('name', str(i)): _run_one(item) for i, item in enumerate(payload)}
    if 'val_Rel_singles' in payload or 'J' in payload:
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
    return {'table11a_check': check_res, 'table11b_offset_sources': offset_res}


def cmd_protocol_bootstrap(args):
    with open(args.dialogue_arms_json, encoding='utf-8') as stream:
        specs = json.load(stream)
    with (REPO_ROOT / 'configs' / 'datasets.json').open(encoding='utf-8') as stream:
        bias_priors = json.load(stream)['defaults']['bias_probe_priors']
    for setting in specs.values():
        if args.probe_first_offset is None and setting.get('corpus') in bias_priors:
            setting.setdefault('reference_offset', bias_priors[setting['corpus']])
        for key in ('J', 'F_all', 'T_all'):
            setting[key] = load_arm_records(setting[key])
        for key in ('F_singles', 'T_singles'):
            setting[key] = {pathway: load_arm_records(paths) for pathway, paths in setting[key].items()}
        if 'extended' in setting:
            extended = setting['extended']
            for key in ('J', 'F_all', 'T_all', 'T_probe'):
                extended[key] = load_arm_records(extended[key])
            extended['F_singles'] = {
                pathway: load_arm_records(paths) for pathway, paths in extended['F_singles'].items()
            }
    extended = any('extended' in setting for setting in specs.values())
    if extended and not all('extended' in setting for setting in specs.values()):
        raise ValueError('For a mixed-seed comparison, supply the extended arms for every setting')
    kwargs = dict(
        n_draws=args.draws, seed=args.seed, reference_offset=args.probe_first_offset, extended=extended,
        metric=getattr(args, 'metric', 'wf1'), label_names=_parse_label_names(getattr(args, 'label_names', None)),
    )
    result = evaluate_protocol_uncertainty(specs, **kwargs)
    result['seed_only'] = evaluate_protocol_uncertainty(specs, resample_dialogues=False, **kwargs)
    return result


def _parse_drop_spec(spec):
    if spec in (None, '', 'none'):
        return []
    return list(spec.split('+')) if isinstance(spec, str) else list(spec)


def cmd_design_summary(args):
    with open(args.input_json, encoding='utf-8') as stream:
        data = json.load(stream)
    with open(args.kpath_json, encoding='utf-8') as stream:
        kpath = json.load(stream)
    validation_replay = {}
    for name, valid in data.get('validation_locked_26_pathways', {}).items():
        test = kpath[name]
        val_rel = valid['Rel_val']
        test_rel, test_nec, _, _, _, test_rec_all = extract_kpath_differences(test)
        validation_replay[name] = evaluate_validation_frozen_protocol(
            val_rel, valid['ctrl_Rel'] - valid['ctrl_Nec'],
            {key: value - valid['Nec_val'][key] for key, value in val_rel.items()},
            test_rel,
            test_nec,
            test_rec_all,
            keeps_param_count=test.get('keeps_param_count', True),
            shared_upstream_source=test.get('shared_upstream_source', True),
            n_seeds=test['n_seeds'],
            reference_offset=valid.get('reference_offset'),
            is_frozen=(test.get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen') == 'frozen'),
        )
    designs, joint_rows = {}, {}
    for name, published in data['table14_designs'].items():
        arm = kpath[name]
        rel, nec, recoveries, _, _, offset = extract_kpath_differences(arm)
        n_seeds = arm['n_seeds']
        plan = check_calibration_protocol(
            rel, offset, rec_singles=recoveries, n_seeds=n_seeds,
            keeps_param_count=arm.get('keeps_param_count', True),
            shared_upstream_source=arm.get('shared_upstream_source', True),
            reference_offset=arm.get('reference_offset'),
        )
        pairs = {frozenset(pair.split('+')): row for pair, row in data['table15_joint_removals'].get(name, {}).items()}
        bounds = {
            frozenset(group.split('+')): row
            for group, row in data.get('design_search_stopping_bounds', {}).get(name, {}).items()
        }

        def _measured_cost(candidate):
            if len(candidate) == 1:
                return nec[next(iter(candidate))]
            if candidate in pairs:
                return pairs[candidate]['Nec']
            return bounds[candidate]['Nec_at_least']

        full, full_steps = select_removal_set(nec, _measured_cost, skip_by_single_sum=True)
        stepwise, stepwise_steps = search_ranked_design(rel, _measured_cost)
        for step in stepwise_steps:
            if frozenset(step['candidate']) in bounds:
                step['necessity_lower_bound'] = step.pop('necessity_estimate')
        stepwise_runs = len(stepwise_steps) * n_seeds

        def replay_design(check):
            recovered = set(check['retrain_individually'])
            accepted = check['accepted']
            cost = {key: nec[key] if key in recovered else rel[key] - offset for key in rel}

            def _joint_cost(pair):
                if not accepted:
                    return _measured_cost(pair)
                if pair in pairs:
                    return pairs[pair]['Rel'] - offset
                return bounds[pair]['Nec_hat_at_least']

            dropped, steps = select_removal_set(
                cost, _joint_cost,
                skip_by_single_sum=not accepted,
            )
            joint = sum(len(step['candidate']) > 1 and 'reason' not in step for step in steps) if not accepted else 0
            final = int(bool(dropped) and ((len(dropped) > 1 and accepted) or bool(set(dropped) - recovered)))
            model_counts = {
                'probe': 1, 'control': int(check['control_trained']),
                'borderline': check['n_borderline'] if accepted else 0,
                'after_rejection': len(nec) - 1 if not accepted else 0,
                'joint_search': joint, 'final': final,
            }
            return dropped, model_counts

        decisions, model_counts = replay_design(plan)
        cold_plan = check_calibration_protocol(
            rel, offset, rec_singles=recoveries, n_seeds=n_seeds,
            keeps_param_count=plan['keeps_param_count'], shared_upstream_source=plan['shared_upstream_source'],
        )
        cold_design, cold_model_counts = replay_design(cold_plan)
        full_joint_fits = sum(len(step['candidate']) > 1 and 'reason' not in step for step in full_steps)
        full_runs = (len(nec) + full_joint_fits) * n_seeds
        protocol_runs = sum(model_counts.values()) * n_seeds
        designs[name] = {
            'full_dropped': full, 'protocol_dropped': decisions, 'stepwise_dropped': stepwise,
            'matches_published_designs': (
                full == _parse_drop_spec(published['full_drop'])
                and decisions == _parse_drop_spec(published['protocol_drop'])
                and stepwise == full
            ),
            'full_runs_through_final_design': full_runs,
            'protocol_runs_through_final_design': protocol_runs,
            'published_stepwise_runs': published.get('stepwise_runs'),
            'stepwise_runs': stepwise_runs,
            'stepwise_steps': stepwise_steps,
            'full_decision_runs': len(nec) * n_seeds,
            'protocol_decision_runs': plan['protocol_runs'],
            'full_training_models': {'single': len(nec), 'joint': full_joint_fits},
            'protocol_training_models': model_counts,
            'cold_start': {
                'dropped': cold_design, 'training_models': cold_model_counts,
                'decision_runs': cold_plan['protocol_runs'], 'final_runs': sum(cold_model_counts.values()) * n_seeds,
            },
            'protocol_skips_control_at_probe': plan['control_skipped_after_probe'],
            'published_full_gpu_hours': published['full_hours'],
            'published_protocol_gpu_hours': published['protocol_hours'],
            'published_stepwise_gpu_hours': published.get('stepwise_hours'),
            'matches_published_runs': (
                full_runs == published['full_runs'] and protocol_runs == published['protocol_runs']
                and stepwise_runs == published.get('stepwise_runs', stepwise_runs)
            ),
        }
        if pairs:
            joint_rows[name] = {
                '+'.join(key for key in nec if key in pair): {
                    **row, 'Nec_hat': row['Rel'] - offset, 'O': row['Nec'] - sum(nec[key] for key in pair),
                }
                for pair, row in pairs.items()
            }

    acts = data['table16_dialogue_acts']
    rel, nec = acts['Rel_singles'], acts['Nec_singles']
    offset = acts['Rel_all'] - acts['Nec_all']
    act_seeds = acts['n_seeds']
    act_plan = check_calibration_protocol(
        rel, offset, rec_singles={key: rel[key] - nec[key] for key in rel}, n_seeds=act_seeds,
    )
    act_recovered = set(act_plan['retrain_individually'])
    act_protocol_cost = {key: nec[key] if key in act_recovered else rel[key] - offset for key in rel}
    table16 = {}
    for key, reliance in rel.items():
        cost = act_protocol_cost[key]
        table16[key] = {'Nec': nec[key], 'Nec_hat': reliance - offset, 'keep': cost >= 0.15 - 1e-12}
    act_pairs = {frozenset(pair.split('+')): row for pair, row in acts.get('joint_removals', {}).items()}
    act_full_drop, act_full_steps = select_removal_set(
        nec,
        lambda pair: act_pairs[pair]['Nec'] if 'Nec' in act_pairs[pair] else act_pairs[pair]['Nec_at_least'],
        skip_by_single_sum=True,
    )
    act_proto_drop, act_proto_steps = select_removal_set(
        act_protocol_cost,
        lambda pair: act_pairs[pair]['Rel'] - offset if act_plan['accepted'] else act_pairs[pair]['Nec'],
        skip_by_single_sum=not act_plan['accepted'],
    )
    act_full_joint_fits = sum(len(step['candidate']) > 1 and 'reason' not in step for step in act_full_steps)
    act_proto_final_fits = int(bool(set(act_proto_drop) - act_recovered) or len(act_proto_drop) > 1)
    act_full_runs = (len(nec) + act_full_joint_fits) * act_seeds
    act_proto_runs = act_plan['protocol_runs'] + act_proto_final_fits * act_seeds
    act_design = {
        'full_dropped': act_full_drop,
        'protocol_dropped': act_proto_drop,
        'full_decision_runs': len(nec) * act_seeds,
        'full_runs_through_final_design': act_full_runs,
        'protocol_decision_runs': act_plan['protocol_runs'],
        'protocol_runs_through_final_design': act_proto_runs,
        'savings_pct': 100.0 * (act_full_runs - act_proto_runs) / act_full_runs,
        'matches_published_designs': (
            act_full_drop == _parse_drop_spec(acts.get('full_drop', 'layer_4'))
            and act_proto_drop == _parse_drop_spec(acts.get('protocol_drop', 'layer_4'))
        ),
        'matches_published_runs': (
            act_full_runs == acts.get('full_final_runs', 25)
            and act_proto_runs == acts.get('protocol_final_runs', 15)
        ),
    }

    pair_errors = [abs(row['Nec_hat'] - row['Nec']) for rows in joint_rows.values() for row in rows.values()]
    totals = {key: sum(row[key] for row in designs.values()) for key in (
        'full_runs_through_final_design', 'protocol_runs_through_final_design',
        'full_decision_runs', 'protocol_decision_runs',
    )}
    def _round_hours(values):
        return round(sum(values) + 1e-9, 2)

    totals['full_gpu_hours'] = _round_hours(row['published_full_gpu_hours'] for row in designs.values())
    totals['protocol_gpu_hours'] = _round_hours(row['published_protocol_gpu_hours'] for row in designs.values())
    totals['stepwise_runs'] = sum(row['stepwise_runs'] for row in designs.values())
    totals['stepwise_gpu_hours'] = _round_hours(row['published_stepwise_gpu_hours'] for row in designs.values() if row['published_stepwise_gpu_hours'] is not None)
    frozen_designs = [row for name, row in designs.items() if 'unfrozen' not in name.lower()]
    totals['frozen_full_runs'] = sum(row['full_runs_through_final_design'] for row in frozen_designs)
    totals['frozen_protocol_runs'] = sum(row['protocol_runs_through_final_design'] for row in frozen_designs)
    totals['frozen_full_gpu_hours'] = _round_hours(row['published_full_gpu_hours'] for row in frozen_designs)
    totals['frozen_protocol_gpu_hours'] = _round_hours(row['published_protocol_gpu_hours'] for row in frozen_designs)
    totals['frozen_stepwise_runs'] = sum(row['stepwise_runs'] for row in frozen_designs)
    totals['frozen_stepwise_gpu_hours'] = _round_hours(row['published_stepwise_gpu_hours'] for row in frozen_designs if row['published_stepwise_gpu_hours'] is not None)
    totals['cold_start'] = {key: sum(row['cold_start'][key] for row in designs.values())
                            for key in ('decision_runs', 'final_runs')}
    cold_rep = data.get('table14_cold_start_reported', {})
    totals['cold_start']['published_gpu_hours'] = cold_rep.get('test_replay_gpu_hours', cold_rep.get('gpu_hours'))
    totals['cold_start']['frozen_locked_no_priors_runs'] = cold_rep.get('frozen_locked_no_priors_runs')
    totals['cold_start']['frozen_locked_no_priors_gpu_hours'] = cold_rep.get('frozen_locked_no_priors_gpu_hours')
    totals['cold_start']['all_seven_locked_no_priors_runs'] = cold_rep.get('all_seven_locked_no_priors_runs')
    totals['cold_start']['all_seven_locked_no_priors_gpu_hours'] = cold_rep.get('all_seven_locked_no_priors_gpu_hours')
    strategy_totals = {}
    for setting in validation_replay.values():
        for strategy, row in setting['table12_validation_decision_comparison'].items():
            keys = ('pathways', 'training_runs', 'agree_with_val_full_retrain', 'agree_with_test_full_retrain',
                    'correct_on_full_protocol_calibrated_pathways', 'full_protocol_calibrated_pathways')
            totals_for_strategy = strategy_totals.setdefault(strategy, dict.fromkeys(keys, 0))
            for key in keys:
                totals_for_strategy[key] += row[key]
    def replay_context_routes(setting):
        rel, nec = setting['Rel_singles'], setting['Nec_singles']
        offset = setting['Rel_all'] - setting['Nec_all']
        seeds = setting['n_seeds']
        plan = check_calibration_protocol(
            rel, offset, rec_singles={key: rel[key] - nec[key] for key in rel}, n_seeds=seeds,
        )
        measured = set(plan['retrain_individually'])
        costs = {key: nec[key] if key in measured else rel[key] - offset for key in rel}
        rows = {
            key: {'Rel': value, 'Nec': nec[key], 'Rec': value - nec[key], 'Nec_hat': value - offset,
                  'error': value - offset - nec[key], 'keep': costs[key] >= 0.15 - 1e-12}
            for key, value in rel.items()
        }
        result = {'protocol': plan, 'pathways': rows, 'control_offset': offset}
        joint = {frozenset(keys.split('+')): row for keys, row in setting.get('joint_removals', {}).items()}
        if not joint:
            return result

        def corrected_joint(keys):
            row = joint[keys]
            return row['Rel'] - offset if 'Rel' in row else row['Nec_hat_at_least']

        protocol_drop, steps = select_removal_set(costs, corrected_joint)
        for step in steps:
            key = frozenset(step['candidate'])
            if key in joint and 'Nec_hat_at_least' in joint[key]:
                step['necessity_lower_bound'] = step.pop('necessity_estimate')
        full_drop, full_steps = select_removal_set(nec, lambda keys: joint[keys]['Nec'], skip_by_single_sum=True)
        full_joint = sum(len(step['candidate']) > 1 and 'reason' not in step for step in full_steps)
        final_fit = int(bool(set(protocol_drop) - measured) or len(protocol_drop) > 1)
        full_runs = (len(nec) + full_joint) * seeds
        protocol_runs = plan['protocol_runs'] + final_fit * seeds
        return {
            **result,
            'design': {
                'full_dropped': full_drop, 'protocol_dropped': protocol_drop, 'protocol_steps': steps,
                'full_runs': full_runs, 'protocol_runs': protocol_runs,
                'matches_published_runs': full_runs == setting['full_runs'] and protocol_runs == setting['protocol_runs'],
            },
        }

    pubmed = data.get('table17_pubmed_rct')
    conll = data.get('table19_conll2003_ner_k8')
    val_band_input = {
        name: {
            'score_type': 'relative_to_intact',
            'encoder': kpath[name].get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen'),
            'keeps_param_count': kpath[name].get('keeps_param_count', True),
            'shared_upstream_source': kpath[name].get('shared_upstream_source', True),
            'n_seeds': kpath[name].get('n_seeds', 5),
            'reference_offset': valid.get('reference_offset'),
            'Rel_singles': valid['Rel_val'],
            'Nec_singles': valid['Nec_val'],
            'Rel_all': valid['ctrl_Rel'],
            'Nec_all': valid['ctrl_Nec'],
        }
        for name, valid in data.get('validation_locked_26_pathways', {}).items()
        if name in kpath
    }

    return {
        'table13_band_sensitivity': evaluate_band_sensitivity(kpath),
        'table13_band_sensitivity_validation': evaluate_band_sensitivity(val_band_input) if val_band_input else None,
        'table14_designs': designs,
        'table14_totals': totals,
        'table15_joint_removals': joint_rows,
        'table15_k4_pair_mae': float(np.mean([abs(row['Nec_hat'] - row['Nec']) for name, rows in joint_rows.items()
                                              if name in ('MELD-F_K4', 'S5_K4') for row in rows.values()])),
        'joint_removal_mae_including_k6': float(np.mean(pair_errors)),
        'table16_dialogue_acts': {'protocol': act_plan, 'pathways': table16, 'design': act_design},
        'table17_pubmed_rct': replay_context_routes(pubmed) if pubmed else None,
        'table19_conll2003_ner_k8': replay_context_routes(conll) if conll else None,
        'table13_unfreeze_ramp_reported': data.get('table12_layerwise_unfreezing_meld_k4'),
        'table20_uncertainty_reported': data.get('table23_additional_checks', {}).get('table20_uncertainty_aware_resampling'),
        'table5_additional_probes_reported': data.get('table5_additional_probes'),
        'table4_other_components_reported': data.get('table19_other_metrics_components_reported', {}).get('other_components_pubmed_rct_k4'),
        'table4_input_masking_reported': data.get('table23_additional_checks', {}).get('roberta_unmodified_pubmed_rct_top2'),
        'table18_protocol_resampling_reported': data.get('table18_protocol_resampling_reported'),
        'table3_frozen_validation_locked_reported': data.get('table3_frozen_validation_locked_reported'),
        'table22_thresholds_reported': data.get('table23_additional_checks', {}).get('table22_thresholds_reported'),
        'proposition2_excess_over_probe_reported': data.get('table23_additional_checks', {}).get('proposition2_excess_over_probe'),
        'validation_locked_reported': data['validation_locked'],
        'table12_validation_locked_reported': data.get('table12_validation_locked_reported'),
        'validation_locked_rounded_replay': {
            'strategy_totals': strategy_totals,
            'settings': validation_replay,
        } if validation_replay else None,
    }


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
    return evaluate_subset_contrasts(
        records_by_arm,
        weights,
        n_classes=args.n_classes,
        n_draws=args.draws,
        seed=args.seed,
    )


def cmd_loo(args):
    if args.arms_json:
        records, contrast = load_contrast(args.arms_json, args.weights_json)
    else:
        records = {'a': load_arm_records(args.arm_a), 'b': load_arm_records(args.arm_b)}
        contrast = {'a': 1.0, 'b': -1.0}
    metric = getattr(args, 'metric', 'wf1')
    label_names = _parse_label_names(getattr(args, 'label_names', None))
    arms, stats, score_fn = _prepare_metric_records_and_stats(records, metric=metric, label_names=label_names)
    first_arm = next(iter(arms.values()))
    n_seeds = len(first_arm)
    n_union, seed_union_indices, shared_across_seeds = _build_dialogue_union_index(arms)

    def _mean_gap(seed_ids, keep_union_ids):
        u_w = np.zeros(n_union, dtype=np.float64)
        u_w[keep_union_ids] = 1.0
        vals = []
        for s in seed_ids:
            w_s = u_w if shared_across_seeds else u_w[seed_union_indices[s]]
            vals.append(sum(weight * score_fn(stats[arm][s], w_s) for arm, weight in contrast.items()))
        return float(np.mean(vals))

    all_seeds = list(range(n_seeds))
    all_units = list(range(n_union))
    if args.unit == 'seed':
        if n_seeds < 2:
            raise ValueError('Leaving out a seed requires at least two seeds')
        gaps = [_mean_gap([s for s in all_seeds if s != drop], all_units) for drop in all_seeds]
    elif args.group_json:
        with open(args.group_json, 'r', encoding='utf-8') as f:
            group_map = json.load(f)
        if shared_across_seeds:
            unit_ids = [str(rec['id']) for rec in first_arm[0]]
        else:
            unit_ids = sorted({str(rec['id']) for recs in first_arm for rec in recs})
        dialogue_groups = [group_map[uid] for uid in unit_ids]
        groups = set(dialogue_groups)
        if len(groups) < 2:
            raise ValueError('Leaving out a group requires at least two groups')
        gaps = [
            _mean_gap(all_seeds, [d for d in all_units if dialogue_groups[d] != g])
            for g in groups
        ]
    else:
        if n_union < 2:
            raise ValueError('Leaving out a dialogue requires at least two dialogues')
        gaps = [_mean_gap(all_seeds, [d for d in all_units if d != drop]) for drop in all_units]
    return {'unit': args.unit, 'metric': metric, 'min': float(min(gaps)), 'max': float(max(gaps)), 'n_units': len(gaps)}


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
    p_exp.add_argument('--seeds', nargs='+', type=int, help='Actual run seeds in dialogue file order')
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
    p_cmp.add_argument('--metric', default='wf1', choices=['wf1', 'entity_f1'])
    p_cmp.add_argument('--label-names', default=None, help='JSON path or comma-separated BIO tag names for --metric entity_f1')

    p_cc = sub.add_parser('compare-contrast')
    p_cc.add_argument('--arms-json', required=True)
    p_cc.add_argument('--weights-json', required=True)
    p_cc.add_argument('--draws', type=int, default=10000)
    p_cc.add_argument('--bonferroni-m', type=int, default=1)
    p_cc.add_argument('--ni-margin', type=float, default=None)
    p_cc.add_argument('--tost-margin', type=float, default=None)
    p_cc.add_argument('--seed', type=int, default=42)
    p_cc.add_argument('--metric', default='wf1', choices=['wf1', 'entity_f1'])
    p_cc.add_argument('--label-names', default=None, help='JSON path or comma-separated BIO tag names for --metric entity_f1')

    p_rec = sub.add_parser('recovery-accounts')
    p_rec.add_argument('--input-json', default=None)
    p_rec.add_argument('--kpath-json', default=None)
    p_rec.add_argument('--fourpath-json', default=None)
    p_rec.add_argument('--threshold', type=float, default=0.15)
    p_rec.add_argument('--fixed-offset', type=float, default=None)
    p_rec.add_argument('--probe-threshold', type=float, default=0.08)
    p_rec.add_argument('--probe-first-offset', type=float, help='Replay the optional early probe screen using a known offset')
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
    p_str.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'DailyDialogActs', 'EmoryNLP', 'PubMedRCT', 'CoNLL2003'])
    p_str.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
    p_str.add_argument('--backbone', default='auto')
    p_str.add_argument('--variant', default='tamed')
    p_str.add_argument('--placement', default='joint')
    p_str.add_argument('--expert-cond', default='dynamic')
    p_str.add_argument('--top-k', type=int, default=0)
    p_str.add_argument('--separate-stage2', action='store_true')
    p_str.add_argument('--removal-kind', choices=['bias', 'whole', 'residual', 'skip', 'head'])
    p_str.add_argument('--k-paths', type=int, default=2, choices=[2, 4, 6])

    p_vf = sub.add_parser('val-frozen-protocol')
    p_vf.add_argument('--input-json', required=True)
    p_vf.add_argument('--probe-threshold', type=float, default=0.08)
    p_vf.add_argument('--borderline-low', type=float, default=0.10)
    p_vf.add_argument('--borderline-high', type=float, default=0.20)
    p_vf.add_argument('--decision-threshold', type=float, default=0.15)
    p_vf.add_argument('--probe-first-offset', type=float, help='Use an established prior offset to screen the probe')

    p_chk = sub.add_parser('protocol-check')
    p_chk.add_argument('--input-json', required=True)
    p_chk.add_argument('--fixed-offset', type=float, default=0.20)
    p_chk.add_argument('--probe-threshold', type=float, default=0.08)
    p_chk.add_argument('--probe-thresholds', nargs='+', type=float, default=[0.06, 0.07, 0.08, 0.10])
    p_chk.add_argument('--borderline-low', type=float, default=0.10)
    p_chk.add_argument('--borderline-high', type=float, default=0.20)

    p_protocol_boot = sub.add_parser('protocol-bootstrap')
    p_protocol_boot.add_argument('--dialogue-arms-json', required=True)
    p_protocol_boot.add_argument('--draws', type=int, default=10000)
    p_protocol_boot.add_argument('--seed', type=int, default=42)
    p_protocol_boot.add_argument('--probe-first-offset', type=float, help='Use an established prior offset in each draw')
    p_protocol_boot.add_argument('--metric', default='wf1', choices=['wf1', 'entity_f1'])
    p_protocol_boot.add_argument('--label-names', default=None, help='JSON path or comma-separated BIO tag names for --metric entity_f1')

    p_design = sub.add_parser('design-summary')
    p_design.add_argument('--input-json', default=str(REPO_ROOT / 'results' / 'table12_table18_designs.json'))
    p_design.add_argument('--kpath-json', default=str(REPO_ROOT / 'results' / 'table10_kpath_summary.json'))

    p_ss = sub.add_parser('single-seed')
    p_ss.add_argument('--input-json', required=True)

    p_sub = sub.add_parser('subsets')
    p_sub.add_argument('--arms-json', required=True)
    p_sub.add_argument('--weights-json', required=True)
    p_sub.add_argument('--n-classes', type=int, default=None)
    p_sub.add_argument('--draws', type=int, default=10000)
    p_sub.add_argument('--seed', type=int, default=42)

    p_loo = sub.add_parser('loo')
    p_loo.add_argument('--arm-a', nargs='+')
    p_loo.add_argument('--arm-b', nargs='+')
    p_loo.add_argument('--arms-json')
    p_loo.add_argument('--weights-json')
    p_loo.add_argument('--unit', default='dialogue', choices=['dialogue', 'seed'])
    p_loo.add_argument('--group-json', default=None)
    p_loo.add_argument('--metric', default='wf1', choices=['wf1', 'entity_f1'])
    p_loo.add_argument('--label-names', default=None, help='JSON path or comma-separated BIO tag names for --metric entity_f1')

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
    args = parser.parse_args()
    if args.cmd == 'loo':
        pair = (args.arm_a, args.arm_b)
        contrast = (args.arms_json, args.weights_json)
        if not ((all(pair) and not any(contrast)) or (all(contrast) and not any(pair))):
            p_loo.error('Provide --arm-a and --arm-b or --arms-json and --weights-json')
        if args.unit == 'seed' and args.group_json:
            p_loo.error('--group-json groups dialogues, so it requires --unit dialogue')
    return args


def main():
    args = parse_args()
    handlers = {
        'export': lambda a: export_confusion_matrices(a.dialogues, a.n_classes, a.out_dir, a.seeds),
        'compare': cmd_compare,
        'compare-contrast': cmd_compare_contrast,
        'recovery-accounts': cmd_recovery_accounts,
        'reliability': cmd_reliability,
        'redundancy-compare': cmd_redundancy_compare,
        'structural-check': cmd_structural_check,
        'val-frozen-protocol': cmd_val_frozen_protocol,
        'protocol-check': cmd_protocol_check,
        'protocol-bootstrap': cmd_protocol_bootstrap,
        'design-summary': cmd_design_summary,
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
