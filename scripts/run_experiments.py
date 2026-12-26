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

        # Frozen attention from single dense FFN (Appendix C.2)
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

        # One-pass baseline without summary h (Fig. 8b)
        cmds.append(build_base_cmd(args, seed, f'rq1_onepass_{args.dataset}_s{seed}', [
            '--placement', 'onepass', '--bias-mode', 'none',
        ]))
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
        rq2_ckpt = os.path.join(args.output_dir, f'rq2_{args.dataset}_T11_s{seed}.pt')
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


def suite_fourpath(args, seeds):
    """Table 2, Table 8 (K=4), Table 9: router, experts, first-stage, and view-fusion biases."""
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
            ('T_0111', 'zero', 'phi', 'phi', 'phi'),
            ('T_1011', 'phi', 'zero', 'phi', 'phi'),
            ('T_1101', 'phi', 'phi', 'zero', 'phi'),
            ('T_1110', 'phi', 'phi', 'phi', 'zero'),
            ('T_0000', 'zero', 'zero', 'zero', 'zero'),
        ]
        for label, rs, es, s1, fs in retrain_cells:
            cmds.append(build_base_cmd(args, seed, f'fourpath_{args.dataset}_{label}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
                '--router-summary', rs, '--expert-summary', es,
                '--stage1-bias', '--stage1-summary', s1,
                '--fusion-bias-mode', 'phi', '--fusion-summary', fs,
            ]))
    return cmds


def suite_fourpath_unfrozen(args, seeds):
    """Table 9a (last row, K=4 unfrozen RoBERTa): router, experts, first-stage, view-fusion with --unfreeze-text-encoder."""
    cmds = []
    for seed in seeds:
        base_tag = f'fourpath_unfrozen_{args.dataset}_T1111_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        common = [
            '--placement', 'joint', '--expert-cond', 'dynamic',
            '--bias-mode', 'both', '--stage1-bias', '--stage1-summary', 'phi',
            '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi',
            '--unfreeze-text-encoder',
        ]
        cmds.append(build_base_cmd(args, seed, base_tag, common + ['--save-ckpt']))

        cells = [
            ('0111', 'zero', 'phi', 'phi', 'phi'),
            ('1011', 'phi', 'zero', 'phi', 'phi'),
            ('1101', 'phi', 'phi', 'zero', 'phi'),
            ('1110', 'phi', 'phi', 'phi', 'zero'),
            ('0000', 'zero', 'zero', 'zero', 'zero'),
        ]
        for code, rs, es, s1, fs in cells:
            cmds.append(build_base_cmd(args, seed, f'fourpath_unfrozen_{args.dataset}_F_{code}_s{seed}', common + [
                '--load-ckpt', ckpt, '--eval-only',
                '--eval-router-summary', rs, '--eval-expert-summary', es,
                '--eval-stage1-summary', s1, '--eval-fusion-summary', fs,
            ]))
        for code, rs, es, s1, fs in cells:
            cmds.append(build_base_cmd(args, seed, f'fourpath_unfrozen_{args.dataset}_T_{code}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
                '--router-summary', rs, '--expert-summary', es,
                '--stage1-bias', '--stage1-summary', s1,
                '--fusion-bias-mode', 'phi', '--fusion-summary', fs,
                '--unfreeze-text-encoder',
            ]))
    return cmds


def suite_sixpath(args, seeds):
    """Table 8 (K=6) & Table 9: router, experts, stage1-text, stage1-av, view-fusion, branch-gates."""
    cmds = []
    for seed in seeds:
        base_tag = f'sixpath_{args.dataset}_T111111_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        common = [
            '--placement', 'joint', '--expert-cond', 'dynamic',
            '--bias-mode', 'both',
            '--stage1-bias', '--stage1-text-summary', 'phi', '--stage1-av-summary', 'phi',
            '--fusion-bias-mode', 'phi', '--fusion-summary', 'phi',
            '--branch-gate-bias-mode', 'phi', '--branch-gate-summary', 'phi',
        ]
        cmds.append(build_base_cmd(args, seed, base_tag, common + ['--save-ckpt']))

        # Order: (router, experts, stage1_text, stage1_av, view_fusion, branch_gates)
        cells = [
            ('011111', 'zero', 'phi', 'phi', 'phi', 'phi', 'phi'),
            ('101111', 'phi', 'zero', 'phi', 'phi', 'phi', 'phi'),
            ('110111', 'phi', 'phi', 'zero', 'phi', 'phi', 'phi'),
            ('111011', 'phi', 'phi', 'phi', 'zero', 'phi', 'phi'),
            ('111101', 'phi', 'phi', 'phi', 'phi', 'zero', 'phi'),
            ('111110', 'phi', 'phi', 'phi', 'phi', 'phi', 'zero'),
            ('000000', 'zero', 'zero', 'zero', 'zero', 'zero', 'zero'),
        ]
        for code, rs, es, s1t, s1av, fs, bg in cells:
            cmds.append(build_base_cmd(args, seed, f'sixpath_{args.dataset}_F_{code}_s{seed}', common + [
                '--load-ckpt', ckpt, '--eval-only',
                '--eval-router-summary', rs, '--eval-expert-summary', es,
                '--eval-stage1-text-summary', s1t, '--eval-stage1-av-summary', s1av,
                '--eval-fusion-summary', fs, '--eval-branch-gate-summary', bg,
            ]))
        for code, rs, es, s1t, s1av, fs, bg in cells:
            cmds.append(build_base_cmd(args, seed, f'sixpath_{args.dataset}_T_{code}_s{seed}', [
                '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both',
                '--router-summary', rs, '--expert-summary', es,
                '--stage1-bias', '--stage1-text-summary', s1t, '--stage1-av-summary', s1av,
                '--fusion-bias-mode', 'phi', '--fusion-summary', fs,
                '--branch-gate-bias-mode', 'phi', '--branch-gate-summary', bg,
            ]))
    return cmds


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
        for var in ('tamed', 'plain_moe', 'plain_moe_sup', 'dense_single', 'dense_two_path'):
            cmds.append(build_base_cmd(args, seed, f'rq3_var_{var}_{args.dataset}_s{seed}', [
                '--variant', var, '--placement', 'gate', '--bias-mode', 'both',
            ]))

        ablations = [
            ('no_bias', ['--bias-mode', 'none']),
            ('no_bottleneck', ['--no-bottleneck']),
            ('wo_balance', ['--no-balance']),
            ('causal_mask', ['--causal-mask']),
            ('stage1_bias', ['--stage1-bias', '--bias-mode', 'none']),
        ]
        for name, extra in ablations:
            cmds.append(build_base_cmd(args, seed, f'rq3_abl_{name}_{args.dataset}_s{seed}', [
                '--placement', 'gate',
            ] + extra))

        # Expert count sweep N in {4, 8, 16, 32} (Appendix C.3)
        for n_exp in (4, 8, 16, 32):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_N{n_exp}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                        '--num-experts', str(n_exp),
                    ]))

        # Single-stream backbones (Fig. 7a)
        for bb in ('single_multimodal', 'single_text', 'bigru', 'bigru_skip'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_bb_{bb}_{place}_{bmode}_{args.dataset}_s{seed}', [
                        '--backbone', bb, '--hidden-dim', '256',
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode,
                    ]))

        # Conditioning controls (i)-(v) (Appendix C.2 & Fig. 8a)
        for cond in ('shortcut', 'rank7', 'parallel', 'film', 'dynamic'):
            for bmode in ('none', 'both'):
                cmds.append(build_base_cmd(args, seed, f'rq3_cond_{cond}_{bmode}_{args.dataset}_s{seed}', [
                    '--placement', 'input', '--expert-cond', cond, '--bias-mode', bmode,
                ]))

        # Learning-rate grid for INPUT conditioning controls on MELD-C (Appendix C.2)
        if args.dataset == 'MELD':
            for lr in (5e-6, 1e-5, 5e-5, 1e-4):
                for cond in ('additive', 'dynamic', 'film'):
                    cmds.append(build_base_cmd(args, seed, f'rq3_lr_{cond}_{lr}_{args.dataset}_s{seed}', [
                        '--placement', 'input', '--expert-cond', cond, '--bias-mode', 'both', '--lr', str(lr),
                    ]))

        # M3ED AffectDenseFace control (Fig. 7b & Appendix C.3)
        if args.dataset == 'M3ED':
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    cmds.append(build_base_cmd(
                        args, seed, f'rq3_adf_{place}_{bmode}_s{seed}',
                        ['--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode],
                        feature_set='affectdenseface',
                    ))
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
    parser.add_argument('--meld-split', default='MELD-F', choices=['MELD-F', 'MELD-C', 'MELD-P'])
    parser.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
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
        'fourpath_unfrozen': suite_fourpath_unfrozen,
        'sixpath': suite_sixpath,
        'new_corpora': suite_new_corpora,
        'rq3': suite_rq3,
        'sessions': suite_sessions,
    }
    if args.suite == 'all':
        cmds = []
        for key in (
            'rq1', 'rq2', 'source', 'fourpath', 'fourpath_unfrozen',
            'sixpath', 'new_corpora', 'rq3', 'sessions',
        ):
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
