import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = str(REPO_ROOT / 'scripts' / 'train.py')
DEFAULT_CONFIG = str(REPO_ROOT / 'configs' / 'datasets.json')


def build_base_cmd(args, seed, run_name, extra=None, dataset=None, feature_set=None, text_template=None):
    ds = args.dataset if dataset is None else dataset
    fs = args.feature_set if feature_set is None else feature_set
    extra = list(extra or [])
    resolved_fs = args.dataset_configs[ds]['default_feature_set'] if fs == 'auto' else fs
    split = 'MELD-P' if resolved_fs in ('sdt', 'cached') else args.dataset_configs['MELD']['default_split']
    if ds == 'MELD' and args.meld_split:
        split = args.meld_split
    if '--meld-split' in extra:
        split = extra[extra.index('--meld-split') + 1]
    session = extra[extra.index('--test-session') + 1] if '--test-session' in extra else '5'
    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        '--dataset', ds,
        '--feature-set', fs,
        '--data-dir', args.data_dir,
        '--output-dir', args.output_dir,
        '--config', args.config,
        '--seed', str(seed),
        '--run-name', run_name,
        '--save-dialogues',
    ]
    if ds == 'MELD' and '--meld-split' not in extra:
        cmd.extend(['--meld-split', split])
    fields = {'dataset': ds, 'feature_set': resolved_fs, 'meld_split': split, 'session': int(session), 'seed': seed}
    if args.data_path_template:
        cmd.extend(['--data-path', args.data_path_template.format(**fields)])
    text_template = text_template or args.text_features_template
    if text_template and '--unfreeze-text-encoder' not in extra:
        cmd.extend(['--text-features', text_template.format(**fields)])
    for modality in ('audio', 'visual'):
        template = getattr(args, f'{modality}_features_template')
        if template:
            cmd.extend([f'--{modality}-features', template.format(**fields)])
    if args.no_cuda:
        cmd.append('--no-cuda')
    cmd.extend(extra)
    return cmd


def suite_rq1(args, seeds):
    """Table 1, Table 5, Fig. 6, Fig. 8b: placements, sparse MoE, context-free experts, controls."""
    cmds = []
    for seed in seeds:
        for cond in ('dynamic', 'additive'):
            for place in ('input', 'joint', 'gate'):
                if place == 'gate' and cond == 'dynamic':
                    continue
                for bmode in ('none', 'both'):
                    tag = f'rq1_{args.dataset}_{cond}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
                    ]))

        if args.dataset == 'M3ED':
            continue
        # Sparse top-2 MoE (single stream, d=256, 8 standard FFN experts)
        for place in ('input', 'joint', 'gate'):
            cond = 'additive' if place == 'gate' else 'dynamic'
            for bmode in ('none', 'both'):
                tag = f'rq1_sparse_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--backbone', 'single_multimodal', '--hidden-dim', '256',
                    '--num-experts', '8', '--top-k', '2',
                    '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
                ]))

        # Experts reading single-utterance states only (Table 1 bottom & Table 5)
        for place in ('input', 'joint', 'gate'):
            cond = 'additive' if place == 'gate' else 'dynamic'
            for bmode in ('none', 'both'):
                tag = f'rq1_ctxfree_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--context-free-experts', '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
                ]))

        # Stop-gradient load-balancing control & speaker permutation (Appendix C.2)
        for bmode in ('none', 'both'):
            tag = f'rq1_sg_{args.dataset}_joint_dynamic_{bmode}_s{seed}'
            cmds.append(build_base_cmd(args, seed, tag, [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', bmode, '--sg-balance',
            ]))
            for place in ('input', 'joint', 'gate'):
                cond = 'additive' if place == 'gate' else 'dynamic'
                ptag = f'rq1_perm_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, ptag, [
                    '--placement', place, '--expert-cond', cond, '--bias-mode', bmode, '--permute-speakers',
                ]))

        # Normalization policies (Appendix C.2 & Fig. 7a)
        for npol in ('both_ln', 'neither_ln', 'shared_pre_ln'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    tag = f'rq1_norm_{npol}_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode, '--norm-policy', npol,
                    ]))

        # One-pass baseline (Fig. 8b)
        cmds.append(build_base_cmd(args, seed, f'rq1_onepass_{args.dataset}_s{seed}', [
            '--placement', 'onepass', '--bias-mode', 'none',
        ]))
        # Frozen attention from single dense FFN (Appendix C.2)
        dense_tag = f'rq1_frozen_base_{args.dataset}_s{seed}'
        dense_ckpt = os.path.join(args.output_dir, f'{dense_tag}.pt')
        frozen_split = ['--meld-split', 'MELD-P'] if args.dataset == 'MELD' else []
        cmds.append(build_base_cmd(args, seed, dense_tag, [
            '--variant', 'dense_single', '--bias-mode', 'both', '--save-ckpt',
        ] + frozen_split, feature_set='cached'))
        for place in ('input', 'gate'):
            for bmode in ('none', 'both'):
                tag = f'rq1_frozen_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    '--freeze-attn', '--load-ckpt', dense_ckpt,
                ] + frozen_split, feature_set='cached'))

    return cmds


def suite_rq2(args, seeds):
    """Table 2, Table 6, Table 7, Fig. 3, Fig. 4, Fig. 5: reliance vs necessity & shared recovery."""
    cmds = []
    for seed in seeds:
        base_tag = f'rq2_{args.dataset}_T11_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        cmds.append(build_base_cmd(args, seed, base_tag, [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--save-ckpt',
        ]))

        eval_specs = [
            ('F01', 'zero', 'phi'),
            ('F10', 'phi', 'zero'),
            ('F00', 'zero', 'zero'),
            ('F_drop_r', 'drop', 'phi'),
            ('F_drop_e', 'phi', 'drop'),
            ('F_drop_both', 'drop', 'drop'),
        ]
        for label, r_sum, e_sum in eval_specs:
            cmds.append(build_base_cmd(args, seed, f'rq2_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
                '--load-ckpt', ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))

        retrain_specs = [
            ('T01', ['--placement', 'joint', '--expert-cond', 'dynamic', '--router-summary', 'zero', '--expert-summary', 'phi']),
            ('T10', ['--placement', 'joint', '--expert-cond', 'dynamic', '--router-summary', 'phi', '--expert-summary', 'zero']),
            ('T00', ['--placement', 'joint', '--expert-cond', 'dynamic', '--router-summary', 'zero', '--expert-summary', 'zero']),
            ('T_drop_r', ['--placement', 'input', '--expert-cond', 'dynamic', '--bias-mode', 'both']),
            ('T_drop_e', ['--placement', 'gate', '--expert-cond', 'additive', '--bias-mode', 'both']),
            ('T_drop_both', ['--placement', 'onepass', '--bias-mode', 'none']),
        ]
        for label, extra in retrain_specs:
            cmds.append(build_base_cmd(args, seed, f'rq2_{args.dataset}_{label}_s{seed}', extra))

        # Sparse top-2 MoE bias removal (Table 6)
        if args.dataset == 'M3ED' or args.feature_set in ('sdt', 'cached'):
            continue
        sp_tag = f'rq2_sparse_{args.dataset}_T11_s{seed}'
        sp_ckpt = os.path.join(args.output_dir, f'{sp_tag}.pt')
        sp_common = [
            '--backbone', 'single_multimodal', '--hidden-dim', '256',
            '--num-experts', '8', '--top-k', '2',
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
        ]
        cmds.append(build_base_cmd(args, seed, sp_tag, sp_common + ['--save-ckpt']))
        for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'rq2_sparse_{args.dataset}_{label}_s{seed}', sp_common + [
                '--load-ckpt', sp_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'rq2_sparse_{args.dataset}_{label}_s{seed}', sp_common + [
                '--router-summary', r_sum, '--expert-summary', e_sum,
            ]))
    return cmds


def suite_source(args, seeds):
    """Table 2, Table 6, Table 9, Appendix D.1: source controls, placebo, whole-additive, context-free, unfrozen text."""
    cmds = []
    for seed in seeds:
        # 1. Frozen attention from single dense FFN
        base_tag = f'source_dense_{args.dataset}_s{seed}'
        base_ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        cmds.append(build_base_cmd(args, seed, base_tag, [
            '--variant', 'dense_single', '--bias-mode', 'both', '--save-ckpt',
        ]))
        fr_tag = f'source_frozen_{args.dataset}_T11_s{seed}'
        fr_ckpt = os.path.join(args.output_dir, f'{fr_tag}.pt')
        fr_common = [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
            '--freeze-attn', '--load-ckpt', base_ckpt,
        ]
        cmds.append(build_base_cmd(args, seed, fr_tag, fr_common + ['--save-ckpt']))
        for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_frozen_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
                '--freeze-attn', '--load-ckpt', fr_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_frozen_{args.dataset}_{label}_s{seed}', fr_common + [
                '--router-summary', r_sum, '--expert-summary', e_sum,
            ]))

        # 2. Separate second-stage attention for router and experts (Table 2, 6, 9)
        sep_tag = f'source_sep_{args.dataset}_T11_s{seed}'
        sep_ckpt = os.path.join(args.output_dir, f'{sep_tag}.pt')
        sep_common = [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--separate-stage2',
        ]
        cmds.append(build_base_cmd(args, seed, sep_tag, sep_common + ['--save-ckpt']))
        for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_sep_{args.dataset}_{label}_s{seed}', sep_common + [
                '--load-ckpt', sep_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_sep_{args.dataset}_{label}_s{seed}', sep_common + [
                '--router-summary', r_sum, '--expert-summary', e_sum,
            ]))

        # 3. Placebo perturbation of h with norm ||h_phi - h_0|| (Appendix D.1)
        placebo_base = f'source_placebo_{args.dataset}_T11_s{seed}'
        rq2_ckpt = os.path.join(args.output_dir, f'{placebo_base}.pt')
        cmds.append(build_base_cmd(args, seed, placebo_base, [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--save-ckpt',
        ]))
        cmds.append(build_base_cmd(args, seed, f'source_placebo_{args.dataset}_F_s{seed}', [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
            '--load-ckpt', rq2_ckpt, '--eval-only',
            '--eval-router-summary', 'placebo', '--eval-expert-summary', 'placebo',
        ]))
        cmds.append(build_base_cmd(args, seed, f'source_placebo_{args.dataset}_T_s{seed}', [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
            '--router-summary', 'placebo', '--expert-summary', 'placebo',
        ]))

        # 4. Whole-summary removal with additive experts (equal size, Table 2, 6, 9)
        add_tag = f'source_whole_add_{args.dataset}_T11_s{seed}'
        add_ckpt = os.path.join(args.output_dir, f'{add_tag}.pt')
        cmds.append(build_base_cmd(args, seed, add_tag, [
            '--placement', 'joint', '--expert-cond', 'additive', '--bias-mode', 'both', '--save-ckpt',
        ]))
        for label, r_sum, e_sum in (('F_drop_r', 'drop', 'phi'), ('F_drop_e', 'phi', 'drop'), ('F_drop_both', 'drop', 'drop')):
            cmds.append(build_base_cmd(args, seed, f'source_whole_add_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'additive', '--bias-mode', 'both',
                '--load-ckpt', add_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, extra in (
            ('T_drop_r', ['--placement', 'input', '--expert-cond', 'additive', '--bias-mode', 'both']),
            ('T_drop_e', ['--placement', 'gate', '--expert-cond', 'additive', '--bias-mode', 'both']),
            ('T_drop_both', ['--placement', 'onepass', '--expert-cond', 'additive', '--bias-mode', 'none']),
        ):
            cmds.append(build_base_cmd(args, seed, f'source_whole_add_{args.dataset}_{label}_s{seed}', extra))

        # 5. Whole-summary removal with additive context-free experts (Table 6 & Table 9)
        cf_tag = f'source_whole_add_ctxfree_{args.dataset}_T11_s{seed}'
        cf_ckpt = os.path.join(args.output_dir, f'{cf_tag}.pt')
        cmds.append(build_base_cmd(args, seed, cf_tag, [
            '--placement', 'joint', '--expert-cond', 'additive', '--bias-mode', 'both',
            '--context-free-experts', '--save-ckpt',
        ]))
        for label, r_sum, e_sum in (('F_drop_r', 'drop', 'phi'), ('F_drop_e', 'phi', 'drop'), ('F_drop_both', 'drop', 'drop')):
            cmds.append(build_base_cmd(args, seed, f'source_whole_add_ctxfree_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'additive', '--bias-mode', 'both',
                '--context-free-experts', '--load-ckpt', cf_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, extra in (
            ('T_drop_r', ['--placement', 'input', '--expert-cond', 'additive', '--bias-mode', 'both', '--context-free-experts']),
            ('T_drop_e', ['--placement', 'gate', '--expert-cond', 'additive', '--bias-mode', 'both', '--context-free-experts']),
            ('T_drop_both', ['--placement', 'onepass', '--expert-cond', 'additive', '--bias-mode', 'none', '--context-free-experts']),
        ):
            cmds.append(build_base_cmd(args, seed, f'source_whole_add_ctxfree_{args.dataset}_{label}_s{seed}', extra))

        # 6. Bias removal with unfrozen RoBERTa text encoder (Table 6 & Table 9)
        uf_tag = f'source_unfrozen_{args.dataset}_T11_s{seed}'
        uf_ckpt = os.path.join(args.output_dir, f'{uf_tag}.pt')
        uf_common = [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--unfreeze-text-encoder',
        ]
        cmds.append(build_base_cmd(args, seed, uf_tag, uf_common + ['--save-ckpt']))
        for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_unfrozen_{args.dataset}_{label}_s{seed}', uf_common + [
                '--load-ckpt', uf_ckpt, '--eval-only',
                '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'source_unfrozen_{args.dataset}_{label}_s{seed}', uf_common + [
                '--router-summary', r_sum, '--expert-summary', e_sum,
            ]))
    return cmds


def multi_path_commands(args, seeds, suite):
    pathway_flags = {
        'router': 'router-summary',
        'experts': 'expert-summary',
        'first_stage': 'stage1-summary',
        'view_fusion': 'fusion-summary',
    }
    if suite == 'rq2':
        pathway_flags = {key: pathway_flags[key] for key in ('router', 'experts')}
    elif suite == 'sixpath':
        pathway_flags = {
            'router': 'router-summary',
            'experts': 'expert-summary',
            'first_stage_text': 'stage1-text-summary',
            'first_stage_av': 'stage1-av-summary',
            'view_fusion': 'fusion-summary',
            'branch_gates': 'branch-gate-summary',
        }
    common = [
        '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
    ]
    if suite != 'rq2':
        common.extend(['--stage1-bias', '--fusion-bias-mode', 'phi'])
    if suite == 'sixpath':
        common.extend(['--branch-gate-bias-mode', 'phi'])
    if suite == 'fourpath_unfrozen':
        common.append('--unfreeze-text-encoder')
    if args.protocol == 'valid':
        common.append('--eval-valid')

    pathways = tuple(pathway_flags)
    settings = {key: {key} for key in pathways}
    settings['all'] = set(pathways)

    def mask_flags(removed, fixed=False):
        prefix = '--eval-' if fixed else '--'
        return [
            item
            for key, flag in pathway_flags.items()
            for item in (prefix + flag, 'zero' if key in removed else 'phi')
        ]

    intact, fixed, retrained, full_matrix = [], {key: [] for key in settings}, {key: [] for key in settings}, []
    prefix = f'{suite}_{args.dataset}' if not args.protocol else f'{suite}_{args.dataset}_{args.protocol}_protocol'
    for seed in seeds:
        base_tag = f'{prefix}_T{"1" * len(pathways)}_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        intact.append(build_base_cmd(args, seed, base_tag, common + ['--save-ckpt']))
        for key, removed in settings.items():
            code = ''.join('0' if pathway in removed else '1' for pathway in pathways)
            fixed[key].append(build_base_cmd(
                args, seed, f'{prefix}_F_{code}_s{seed}',
                common + ['--load-ckpt', ckpt, '--eval-only'] + mask_flags(removed, fixed=True),
            ))
            retrained[key].append(build_base_cmd(
                args, seed, f'{prefix}_T_{code}_s{seed}',
                common + mask_flags(removed),
            ))
        full_matrix.append(intact[-1])
        full_matrix.extend(fixed[key][-1] for key in settings)
        full_matrix.extend(retrained[key][-1] for key in settings)
    return pathways, intact, fixed, retrained, full_matrix


def run_calibrated_suite(args, seeds, defaults):
    from evaluate import cmd_structural_check
    from src.metrics import check_calibration_protocol

    pathways, intact, fixed, retrained, _ = multi_path_commands(args, seeds, args.suite)
    structural = cmd_structural_check(SimpleNamespace(
        config=args.config, dataset=args.dataset, feature_set=args.feature_set, backbone='auto',
        variant='tamed', placement='joint', expert_cond='dynamic', top_k=0,
        separate_stage2=False, removal_kind='bias', k_paths=len(pathways),
    ))

    def run_scores(commands):
        scores = []
        for command in commands:
            subprocess.run(command, check=True)
            tag = command[command.index('--run-name') + 1]
            with (Path(args.output_dir) / f'{tag}.json').open(encoding='utf-8') as stream:
                score = json.load(stream)
            scores.append(score)
        splits = ('valid', 'test') if args.protocol == 'valid' else ('test',)
        return {split: sum(row[f'{split}_wf1_raw'] for row in scores) / len(scores) for split in splits}

    baseline = run_scores(intact)
    fixed_scores = {key: run_scores(fixed[key]) for key in pathways}
    decision_split = args.protocol
    rel = {key: baseline[decision_split] - fixed_scores[key][decision_split] for key in pathways}
    trained = {}
    rec_all = rec_probe = None
    if structural['structural_pass']:
        probe = max(rel, key=rel.get)
        fixed_scores['all'] = run_scores(fixed['all'])
        trained['all'] = run_scores(retrained['all'])
        trained[probe] = run_scores(retrained[probe])
        rec_all = trained['all'][decision_split] - fixed_scores['all'][decision_split]
        rec_probe = trained[probe][decision_split] - fixed_scores[probe][decision_split]

    plan = check_calibration_protocol(
        rel, rec_all, rec_probe=rec_probe, n_seeds=len(seeds),
        keeps_param_count=structural['keeps_param_count'],
        shared_upstream_source=structural['shared_upstream_source'],
        probe_threshold=defaults['probe_threshold'], borderline_band=defaults['borderline_band'],
    )
    for key in plan['retrain_individually']:
        if key not in trained:
            trained[key] = run_scores(retrained[key])
    test_offset = trained['all']['test'] - fixed_scores['all']['test'] if 'all' in trained else None
    results = {}
    for key in pathways:
        test_rel = baseline['test'] - fixed_scores[key]['test']
        if key in trained:
            test_cost = baseline['test'] - trained[key]['test']
            source = 'retrained'
        else:
            test_cost = test_rel - test_offset
            source = 'calibrated_control'
        results[key] = {
            'reliance': test_rel, 'necessity_estimate': test_cost, 'source': source,
            'keep': test_cost >= defaults['decision_threshold'],
        }
    report = {
        'decision_split': decision_split, 'seeds': list(seeds), 'structural': structural,
        'protocol': plan, 'test_control_offset': test_offset, 'test_pathways': results,
    }
    out = Path(args.output_dir) / f'{args.suite}_{args.dataset}_{args.protocol}_protocol.json'
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(out)


def suite_new_corpora(args, seeds):
    """Table 2, Table 9, Appendix D.2: DailyDialog & EmoryNLP bias removal set in advance."""
    cmds = []
    for ds in ('DailyDialog', 'EmoryNLP'):
        for seed in seeds:
            base_tag = f'new_{ds}_T11_s{seed}'
            ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
            common = [
                '--backbone', 'single_text', '--hidden-dim', '256',
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
            ]
            cmds.append(build_base_cmd(
                args, seed, base_tag, common + ['--save-ckpt'], dataset=ds, feature_set='roberta',
            ))
            for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
                cmds.append(build_base_cmd(
                    args, seed, f'new_{ds}_{label}_s{seed}',
                    common + ['--load-ckpt', ckpt, '--eval-only', '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum],
                    dataset=ds, feature_set='roberta',
                ))
            for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
                cmds.append(build_base_cmd(
                    args, seed, f'new_{ds}_{label}_s{seed}',
                    common + ['--router-summary', r_sum, '--expert-summary', e_sum],
                    dataset=ds, feature_set='roberta',
                ))
    return cmds


def suite_rq3(args, seeds):
    """Table 4, Fig. 7, Fig. 8a, Appendix C.2-C.3: heads, component ablations, backbones, conditioning."""
    cmds = []
    for seed in seeds:
        if args.dataset == 'M3ED':
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(
                        args, seed, f'rq3_adf_{place}_{bmode}_s{seed}',
                        ['--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode],
                        feature_set='affectdenseface',
                    ))
            continue
        for var in ('tamed', 'plain_moe', 'plain_moe_sup', 'dense_single', 'dense_two_path'):
            cmds.append(build_base_cmd(args, seed, f'rq3_var_{var}_{args.dataset}_s{seed}', [
                '--variant', var, '--placement', 'gate', '--bias-mode', 'both',
            ]))

        ablations = [
            ('no_bias', ['--bias-mode', 'none']),
            ('no_bottleneck', ['--no-bottleneck']),
            ('wo_balance', ['--no-balance']),
        ]
        for name, extra in ablations:
            cmds.append(build_base_cmd(args, seed, f'rq3_abl_{name}_{args.dataset}_s{seed}', [
                '--placement', 'gate',
            ] + extra, feature_set='cached'))

        for name, extra in (
            ('plain_moe', ['--variant', 'plain_moe']),
            ('plain_moe_sup', ['--variant', 'plain_moe_sup']),
            ('causal_mask', ['--causal-mask']),
        ):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    tag = f'rq3_interaction_{name}_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    ] + extra, feature_set='cached'))

        # Expert count sweep N in {4, 8, 16, 32} (Appendix C.3)
        for n_exp in (4, 8, 16, 32):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_N{n_exp}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                        '--num-experts', str(n_exp),
                    ], feature_set='cached'))

        # Single-stream backbones (Fig. 7a)
        for bb in ('single_multimodal', 'single_text', 'bigru', 'bigru_skip'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_bb_{bb}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--backbone', bb, '--hidden-dim', '256',
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    ], feature_set='cached'))

        if args.emoberta_features_template:
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    tag = f'rq3_emoberta_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    ], feature_set='cached', text_template=args.emoberta_features_template))

        # Conditioning controls (i)-(v) (Appendix C.2 & Fig. 8a)
        cond_split = ['--meld-split', 'MELD-C'] if args.dataset == 'MELD' else []
        for cond in ('shortcut', 'rank7', 'parallel', 'film', 'dynamic'):
            for bmode in ('none', 'both'):
                cmds.append(build_base_cmd(args, seed, f'rq3_cond_{cond}_{bmode}_{args.dataset}_s{seed}', [
                    '--placement', 'input', '--expert-cond', cond, '--bias-mode', bmode,
                ] + cond_split, feature_set='cached'))
        for bmode in ('none', 'both'):
            stage1_summary = 'phi' if bmode == 'both' else 'zero'
            cmds.append(build_base_cmd(args, seed, f'rq3_cond_stage1_{bmode}_{args.dataset}_s{seed}', [
                '--placement', 'input', '--expert-cond', 'additive', '--bias-mode', 'none',
                '--stage1-bias', '--stage1-summary', stage1_summary,
            ] + cond_split, feature_set='cached'))
            for place in ('gate', 'joint'):
                cmds.append(build_base_cmd(args, seed, f'rq3_cond_{place}_{bmode}_{args.dataset}_s{seed}', [
                    '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                ] + cond_split, feature_set='cached'))

        # Learning-rate grid for INPUT conditioning controls on MELD-C (Appendix C.2)
        if args.dataset == 'MELD':
            for lr in (5e-6, 1e-5, 5e-5, 1e-4):
                for cond in ('additive', 'dynamic', 'film'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_lr_{cond}_{lr}_{args.dataset}_s{seed}', [
                        '--placement', 'input', '--expert-cond', cond, '--bias-mode', 'both', '--lr', str(lr),
                        '--meld-split', 'MELD-C',
                    ], feature_set='cached'))

    return cmds


def suite_sessions(args, seeds):
    """Appendix B.2: 5-fold IEMOCAP held-out session rotation (Sessions 1-5)."""
    cmds = []
    for ses in (1, 2, 3, 4, 5):
        for seed in seeds:
            places = ('input', 'joint', 'gate') if args.session_cond == 'dynamic' else ('input', 'gate')
            for place in places:
                cond = 'additive' if place == 'gate' else args.session_cond
                for bmode in ('none', 'both'):
                    tag = f'ses{ses}_{args.session_cond}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(
                        args, seed, tag,
                        ['--test-session', str(ses), '--placement', place, '--expert-cond', cond, '--bias-mode', bmode],
                        dataset='IEMOCAP',
                    ))
    return cmds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--suite',
        required=True,
        choices=[
            'rq1', 'rq2', 'source', 'fourpath', 'fourpath_unfrozen',
            'sixpath', 'new_corpora', 'rq3', 'sessions', 'all',
        ],
    )
    parser.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'EmoryNLP'])
    parser.add_argument('--meld-split', choices=['MELD-F', 'MELD-C', 'MELD-P'])
    parser.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
    parser.add_argument('--session-cond', default='dynamic', choices=['dynamic', 'additive'])
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--data-path-template', help='Pickle path with {dataset}, {feature_set}, {meld_split}, {session}, {seed}')
    for modality in ('text', 'audio', 'visual'):
        parser.add_argument(f'--{modality}-features-template', help='Feature path with the same fields as --data-path-template')
    parser.add_argument('--emoberta-features-template', help='Enable the EmoBERTa backbone control using these text features')
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--fifteen-seeds', action='store_true')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--protocol', choices=('valid', 'test'), help='Run the two-part check using scores from this split')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    args.dataset_configs = cfg['datasets']
    if args.seeds is not None:
        seeds = args.seeds
    elif args.fifteen_seeds:
        seeds = cfg['seeds_15']
    else:
        seeds = cfg['seeds']

    builders = {
        'rq1': suite_rq1,
        'rq2': suite_rq2,
        'source': suite_source,
        **{
            name: (lambda args, seeds, suite=name: multi_path_commands(args, seeds, suite)[-1])
            for name in ('fourpath', 'fourpath_unfrozen', 'sixpath')
        },
        'new_corpora': suite_new_corpora,
        'rq3': suite_rq3,
        'sessions': suite_sessions,
    }
    english = args.dataset in ('IEMOCAP', 'MELD')
    multimodal = english or args.dataset == 'M3ED'
    supported = {
        'rq1': multimodal, 'rq2': multimodal, 'source': english,
        'fourpath': multimodal, 'fourpath_unfrozen': english,
        'sixpath': args.dataset == 'MELD', 'new_corpora': True,
        'rq3': multimodal, 'sessions': True,
    }
    if args.suite != 'all' and not supported[args.suite]:
        raise ValueError(f'The paper does not run {args.suite} on {args.dataset}')
    if args.protocol:
        if args.suite not in ('rq2', 'fourpath', 'fourpath_unfrozen', 'sixpath'):
            raise ValueError('--protocol applies to the rq2, fourpath, fourpath_unfrozen and sixpath suites')
        if args.dry_run:
            pathways, intact, fixed, retrained, _ = multi_path_commands(args, seeds, args.suite)
            print('Intact and fixed-weight single removals')
            for cmd in intact + [cmd for key in pathways for cmd in fixed[key]]:
                print(subprocess.list2cmdline(cmd))
            print('Conditional fixed-weight all-off evaluation and retraining')
            for cmd in fixed['all'] + [cmd for commands in retrained.values() for cmd in commands]:
                print(subprocess.list2cmdline(cmd))
        else:
            run_calibrated_suite(args, seeds, cfg['defaults'])
        return
    if args.suite == 'all':
        cmds = []
        for key in (
            'rq1', 'rq2', 'source', 'fourpath', 'fourpath_unfrozen',
            'sixpath', 'new_corpora', 'rq3', 'sessions',
        ):
            if supported[key] and (key != 'sessions' or args.dataset == 'IEMOCAP'):
                cmds.extend(builders[key](args, seeds))
    else:
        cmds = builders[args.suite](args, seeds)

    if args.dry_run:
        for cmd in cmds:
            print(subprocess.list2cmdline(cmd))
        return

    for cmd in cmds:
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
