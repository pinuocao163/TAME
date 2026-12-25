import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = str(REPO_ROOT / 'scripts' / 'train.py')
DEFAULT_CONFIG = str(REPO_ROOT / 'configs' / 'datasets.json')


def build_base_cmd(args, seed, run_name, extra=None, dataset=None, feature_set=None):
    ds = args.dataset if dataset is None else dataset
    fs = args.feature_set if feature_set is None else feature_set
    cmd = [
        sys.executable,
        TRAIN_SCRIPT,
        '--dataset', ds,
        '--feature-set', fs,
        '--data-dir', args.data_dir,
        '--output-dir', args.output_dir,
        '--seed', str(seed),
        '--run-name', run_name,
        '--save-dialogues',
    ]
    if ds == 'MELD':
        cmd.extend(['--meld-split', args.meld_split])
    if args.no_cuda:
        cmd.append('--no-cuda')
    if extra:
        cmd.extend(extra)
    return cmd


def suite_rq1(args, seeds):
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

        for place in ('input', 'joint', 'gate'):
            cond = 'additive' if place == 'gate' else 'dynamic'
            for bmode in ('none', 'both'):
                tag = f'rq1_sparse_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--backbone', 'single_multimodal', '--hidden-dim', '256',
                    '--num-experts', '8', '--top-k', '2',
                    '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
                ]))

        for place in ('input', 'joint', 'gate'):
            cond = 'additive' if place == 'gate' else 'dynamic'
            for bmode in ('none', 'both'):
                tag = f'rq1_ctxfree_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--context-free-experts', '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
                ]))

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

        for npol in ('both_ln', 'neither_ln', 'shared_pre_ln'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    tag = f'rq1_norm_{npol}_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode, '--norm-policy', npol,
                    ]))

        dense_tag = f'rq1_frozen_base_{args.dataset}_s{seed}'
        dense_ckpt = os.path.join(args.output_dir, f'{dense_tag}.pt')
        cmds.append(build_base_cmd(args, seed, dense_tag, [
            '--variant', 'dense_single', '--bias-mode', 'both', '--save-ckpt',
        ]))
        for place in ('input', 'gate'):
            for bmode in ('none', 'both'):
                tag = f'rq1_frozen_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    '--freeze-attn', '--load-ckpt', dense_ckpt,
                ]))

        cmds.append(build_base_cmd(args, seed, f'rq1_onepass_{args.dataset}_s{seed}', [
            '--placement', 'onepass', '--bias-mode', 'none',
        ]))
    return cmds


def suite_rq2(args, seeds):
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
            ('F_mean_e', 'phi', 'mean'),
            ('F_resample_e', 'phi', 'resample'),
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
    cmds = []
    for seed in seeds:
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
    return cmds


def suite_fourpath(args, seeds):
    cmds = []
    for seed in seeds:
        base_tag = f'fourpath_{args.dataset}_T1111_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        common = [
            '--placement', 'joint', '--expert-cond', 'dynamic',
            '--bias-mode', 'both', '--stage1-bias', '--stage1-summary', 'phi',
            '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi',
        ]
        cmds.append(build_base_cmd(args, seed, base_tag, common + ['--save-ckpt']))

        eval_cells = [
            ('F_0111', 'zero', 'phi', 'phi', 'phi'),
            ('F_1011', 'phi', 'zero', 'phi', 'phi'),
            ('F_1101', 'phi', 'phi', 'zero', 'phi'),
            ('F_1110', 'phi', 'phi', 'phi', 'zero'),
            ('F_0000', 'zero', 'zero', 'zero', 'zero'),
        ]
        for label, rs, es, s1, fs in eval_cells:
            cmds.append(build_base_cmd(args, seed, f'fourpath_{args.dataset}_{label}_s{seed}', common + [
                '--load-ckpt', ckpt, '--eval-only',
                '--eval-router-summary', rs, '--eval-expert-summary', es,
                '--eval-stage1-summary', s1, '--eval-fusion-summary', fs,
            ]))

        retrain_cells = [
            ('T_0111', ['--router-summary', 'zero', '--expert-summary', 'phi', '--stage1-bias', '--stage1-summary', 'phi', '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi']),
            ('T_1011', ['--router-summary', 'phi', '--expert-summary', 'zero', '--stage1-bias', '--stage1-summary', 'phi', '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi']),
            ('T_1101', ['--router-summary', 'phi', '--expert-summary', 'phi', '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi']),
            ('T_1110', ['--router-summary', 'phi', '--expert-summary', 'phi', '--stage1-bias', '--stage1-summary', 'phi', '--fusion-bias-mode', 'phi', '--fusion-summary', 'zero']),
            ('T_0000', ['--router-summary', 'zero', '--expert-summary', 'zero', '--fusion-bias-mode', 'phi', '--fusion-summary', 'zero']),
        ]
        for label, extra in retrain_cells:
            cmds.append(build_base_cmd(args, seed, f'fourpath_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
            ] + extra))
    return cmds


def suite_rq3(args, seeds):
    cmds = []
    for seed in seeds:
        for var in ('tamed', 'lean', 'plain_moe', 'plain_moe_sup', 'dense_single', 'dense_two_path'):
            cmds.append(build_base_cmd(args, seed, f'rq3_var_{var}_{args.dataset}_s{seed}', [
                '--variant', var, '--placement', 'gate', '--bias-mode', 'both',
            ]))

        ablations = [
            ('fixed_bias', ['--fixed-bias']),
            ('no_bias', ['--bias-mode', 'none']),
            ('zero_diag', ['--zero-diag']),
            ('zero_diag_perm', ['--zero-diag', '--permute-speakers']),
            ('spk_only', ['--bias-mode', 'speaker', '--zero-diag']),
            ('dist_only', ['--bias-mode', 'distance']),
            ('no_bottleneck', ['--no-bottleneck']),
            ('determ_bn', ['--determ-bottleneck']),
            ('wo_ortho', ['--no-ortho']),
            ('wo_balance', ['--no-balance']),
            ('wo_lg_cap10', ['--no-vib', '--logvar-max', '10']),
            ('wo_lg_cap2', ['--no-vib', '--logvar-max', '2']),
            ('uniform_omega', ['--omega-mode', 'uniform']),
            ('permuted_omega', ['--omega-mode', 'permuted']),
            ('salt_omega', ['--omega-mode', 'salt']),
            ('lean_wo_dir', ['--variant', 'lean', '--no-edl']),
            ('causal_mask', ['--causal-mask']),
            ('stage1_bias', ['--stage1-bias', '--bias-mode', 'none']),
            ('top2_per_path', ['--top-k', '2']),
        ]
        for name, extra in ablations:
            cmds.append(build_base_cmd(args, seed, f'rq3_abl_{name}_{args.dataset}_s{seed}', [
                '--placement', 'gate',
            ] + extra))

        for rate in (0.05, 0.10, 0.15):
            cmds.append(build_base_cmd(args, seed, f'rq3_noise_{int(rate * 100)}_{args.dataset}_s{seed}', [
                '--placement', 'gate', '--speaker-noise', str(rate),
            ]))

        for n_exp in (4, 8, 16, 32):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_N{n_exp}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--placement', place, '--bias-mode', bmode, '--num-experts', str(n_exp),
                    ]))

        for bb in ('single_multimodal', 'single_text', 'bigru', 'bigru_skip'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_bb_{bb}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--backbone', bb, '--hidden-dim', '256', '--placement', place, '--bias-mode', bmode,
                    ]))

        for cond in ('shortcut', 'rank7', 'parallel', 'film', 'dynamic', 'static_gate'):
            for bmode in ('none', 'both'):
                cmds.append(build_base_cmd(args, seed, f'rq3_cond_{cond}_{bmode}_{args.dataset}_s{seed}', [
                    '--placement', 'input', '--expert-cond', cond, '--bias-mode', bmode,
                ]))

        if args.dataset == 'M3ED':
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(
                        args, seed, f'rq3_adf_{place}_{bmode}_s{seed}',
                        ['--placement', place, '--bias-mode', bmode],
                        feature_set='affectdenseface',
                    ))
    return cmds


def suite_tuning(args, seeds):
    cmds = []
    for seed in seeds:
        for lr in (5e-6, 1e-5, 5e-5, 1e-4):
            for mult in (1.0, 10.0, 100.0):
                for cond in ('additive', 'dynamic', 'film'):
                    tag = f'tune_{args.dataset}_{cond}_lr{lr}_m{int(mult)}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', 'input', '--expert-cond', cond, '--bias-mode', 'both',
                        '--lr', str(lr), '--gate-lr-mult', str(mult),
                    ]))
        for place in ('input', 'gate'):
            for bmode in ('none', 'both'):
                tag = f'tune_hscale_{args.dataset}_{place}_{bmode}_s{seed}'
                cmds.append(build_base_cmd(args, seed, tag, [
                    '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode, '--learn-h-scale',
                ]))
    return cmds


def suite_sessions(args, seeds):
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
        choices=['rq1', 'rq2', 'source', 'fourpath', 'rq3', 'tuning', 'sessions', 'all'],
    )
    parser.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED'])
    parser.add_argument('--meld-split', default='MELD-F', choices=['MELD-F', 'MELD-C', 'MELD-P'])
    parser.add_argument('--feature-set', default='auto', choices=['auto', 'sdt', 'wavlm_clip', 'affectdenseface'])
    parser.add_argument('--session-cond', default='dynamic', choices=['dynamic', 'additive'])
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--output-dir', default='results')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--fifteen-seeds', action='store_true')
    parser.add_argument('--no-cuda', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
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
        'fourpath': suite_fourpath,
        'rq3': suite_rq3,
        'tuning': suite_tuning,
        'sessions': suite_sessions,
    }
    if args.suite == 'all':
        cmds = []
        for key in ('rq1', 'rq2', 'source', 'fourpath', 'rq3', 'tuning', 'sessions'):
            cmds.extend(builders[key](args, seeds))
    else:
        cmds = builders[args.suite](args, seeds)

    if args.dry_run:
        for cmd in cmds:
            print(' '.join(cmd))
        return

    for cmd in cmds:
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
