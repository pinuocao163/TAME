import argparse
import json
import os
import pickle
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = str(REPO_ROOT / 'scripts' / 'train.py')
PRETRAINED_PUBMED_SCRIPT = str(REPO_ROOT / 'scripts' / 'train_pretrained_pubmed.py')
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
    if args.eval_valid:
        cmd.append('--eval-valid')
    cmd.extend(extra)
    return cmd


def suite_rq1(args, seeds):
    """Tables 1, 8, and 9: placements, sparse MoE, context-free & same-turn experts, controls."""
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

        # Both single-utterance controls retain the full-dialogue router and summary.
        for control, flag in (('ctxfree', '--context-free-experts'), ('same_turn', '--same-turn-experts')):
            for place in ('input', 'joint', 'gate'):
                cond = 'additive' if place == 'gate' else 'dynamic'
                for bmode in ('none', 'both'):
                    tag = f'rq1_{control}_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        flag, '--placement', place, '--expert-cond', cond, '--bias-mode', bmode,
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

        # Normalization policies (Table 9a & Appendix C.2)
        for npol in ('both_ln', 'neither_ln', 'shared_pre_ln'):
            for place in ('input', 'gate'):
                for bmode in ('none', 'both'):
                    tag = f'rq1_norm_{npol}_{args.dataset}_{place}_{bmode}_s{seed}'
                    cmds.append(build_base_cmd(args, seed, tag, [
                        '--placement', place, '--expert-cond', 'additive', '--bias-mode', bmode, '--norm-policy', npol,
                    ]))

        # No-summary baseline (Appendix D.1 whole-summary removal of both pathways)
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
    """Tables 10 and 11, Figures 3-6: reliance vs necessity & shared recovery."""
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

        # Sparse top-2 MoE bias removal (Table 10)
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
    """Tables 10 and 15, Figure 6, Appendix D.1: source controls, placebo, whole-additive, context-free, unfrozen text."""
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

        # 2. Separate second-stage attention for router and experts (Tables 10, 14, 15, Figure 6)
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

        # 3. Placebo perturbation of h at 1x, 0.5x, and 2x ||h_phi - h_0|| (Table 10 & Appendix A.4/D.1)
        placebo_base = f'source_placebo_{args.dataset}_T11_s{seed}'
        rq2_ckpt = os.path.join(args.output_dir, f'{placebo_base}.pt')
        cmds.append(build_base_cmd(args, seed, placebo_base, [
            '--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--save-ckpt',
        ]))
        for dest, router, experts in (('router', 'placebo', 'phi'), ('experts', 'phi', 'placebo'),
                                      ('both', 'placebo', 'placebo')):
            common = ['--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both']
            cmds.append(build_base_cmd(args, seed, f'source_placebo_{args.dataset}_F_{dest}_s{seed}', common + [
                '--load-ckpt', rq2_ckpt, '--eval-only',
                '--eval-router-summary', router, '--eval-expert-summary', experts,
            ]))
            cmds.append(build_base_cmd(args, seed, f'source_placebo_{args.dataset}_T_{dest}_s{seed}', common + [
                '--router-summary', router, '--expert-summary', experts,
            ]))
        for scale_tag, scale in (('half', '0.5'), ('2x', '2.0')):
            common = ['--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both', '--placebo-scale', scale]
            cmds.append(build_base_cmd(args, seed, f'source_placebo_{scale_tag}_{args.dataset}_F_both_s{seed}', common + [
                '--load-ckpt', rq2_ckpt, '--eval-only',
                '--eval-router-summary', 'placebo', '--eval-expert-summary', 'placebo',
            ]))
            cmds.append(build_base_cmd(args, seed, f'source_placebo_{scale_tag}_{args.dataset}_T_both_s{seed}', common + [
                '--router-summary', 'placebo', '--expert-summary', 'placebo',
            ]))

        # 4. Whole-summary removal with additive experts (equal size, Tables 10, 14, 15, Figure 6)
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

        # 5. Whole-summary removal with additive context-free experts (Tables 10 & 15)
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

        # 6. Bias removal with unfrozen RoBERTa text encoder (Tables 10 & 15)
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


def suite_saturation(args, seeds):
    """Appendix A.4 saturation interventions: pathway dropout during training and 50%/150% retraining budgets."""
    cmds = []
    for seed in seeds:
        base_common = ['--placement', 'joint', '--expert-cond', 'dynamic', '--bias-mode', 'both']
        # 1. Pathway dropout during training (Appendix A.4: shrinks recovery to 0.03-0.09)
        pd_base = f'sat_pathdrop_{args.dataset}_T11_s{seed}'
        pd_ckpt = os.path.join(args.output_dir, f'{pd_base}.pt')
        cmds.append(build_base_cmd(args, seed, pd_base, base_common + ['--pathway-dropout', '0.25', '--save-ckpt']))
        for label, r_sum, e_sum in (('F01', 'zero', 'phi'), ('F10', 'phi', 'zero'), ('F00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'sat_pathdrop_{args.dataset}_{label}_s{seed}', base_common + [
                '--load-ckpt', pd_ckpt, '--eval-only', '--eval-router-summary', r_sum, '--eval-expert-summary', e_sum,
            ]))
        for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
            cmds.append(build_base_cmd(args, seed, f'sat_pathdrop_{args.dataset}_{label}_s{seed}', base_common + [
                '--pathway-dropout', '0.25', '--router-summary', r_sum, '--expert-summary', e_sum,
            ]))
        # 2. Retraining budget 50% and 150% of epochs (Appendix A.4)
        for pct, scale in (('50pct', '0.5'), ('150pct', '1.5')):
            for label, r_sum, e_sum in (('T01', 'zero', 'phi'), ('T10', 'phi', 'zero'), ('T00', 'zero', 'zero')):
                cmds.append(build_base_cmd(args, seed, f'sat_budget_{pct}_{args.dataset}_{label}_s{seed}', base_common + [
                    '--epoch-scale', scale, '--router-summary', r_sum, '--expert-summary', e_sum,
                ]))
    return cmds


def suite_pretrained_pubmed(args, seeds, mode):
    """Table 4 & Appendix D.4-D.5: unmodified RoBERTa-Large input masking and Qwen2.5-1.5B layer-group masking."""
    manifest = args.manifest_json or os.path.join(args.data_dir, 'pubmed_rct20k_abstracts.json')
    pathways = ('prev_2', 'prev_1', 'next_1', 'next_2') if mode == 'roberta-input-mask' else ('L1-7', 'L8-14', 'L15-21', 'L22-28')
    tag_prefix = 'pubmed_roberta' if mode == 'roberta-input-mask' else 'pubmed_qwen'
    cmds = []
    for seed in seeds:
        base_tag = f'{tag_prefix}_intact_s{seed}'
        ckpt = os.path.join(args.output_dir, f'{base_tag}.pt')
        common = [
            sys.executable, PRETRAINED_PUBMED_SCRIPT,
            '--mode', mode, '--manifest-json', manifest,
            '--output-dir', args.output_dir, '--seed', str(seed), '--save-dialogues',
        ]
        if args.no_cuda:
            common.append('--no-cuda')
        if args.eval_valid:
            common.append('--eval-valid')
        cmds.append(common + ['--run-name', base_tag, '--save-ckpt'])
        for key in (*pathways, 'all'):
            rem = list(pathways) if key == 'all' else [key]
            cmds.append(common + [
                '--run-name', f'{tag_prefix}_F_{key}_s{seed}',
                '--load-ckpt', ckpt, '--eval-only', '--eval-removed', *rem,
            ])
            cmds.append(common + [
                '--run-name', f'{tag_prefix}_T_{key}_s{seed}', '--removed', *rem,
            ])
    return cmds


def protocol_name(args):
    name = f'{args.suite}_{args.dataset}_{args.protocol}_protocol'
    if args.text_encoder_top_layers is not None:
        name += f'_top{args.text_encoder_top_layers}'
    if getattr(args, 'context_free_experts', False):
        name += '_1utt'
    if getattr(args, 'extra_probes', 0):
        name += f'_probes{args.extra_probes}'
    if args.protocol_strategy != 'full':
        name += f'_{args.protocol_strategy}'
    if args.tolerance is not None:
        name += f'_tau{args.tolerance:g}'
    return name


def multi_path_commands(args, seeds, suite):
    if suite in ('pubmed_roberta', 'pubmed_qwen'):
        mode = 'roberta-input-mask' if suite == 'pubmed_roberta' else 'qwen-layer-groups'
        manifest = args.manifest_json or os.path.join(args.data_dir, 'pubmed_rct20k_abstracts.json')
        pathways = ('prev_2', 'prev_1', 'next_1', 'next_2') if mode == 'roberta-input-mask' else ('L1-7', 'L8-14', 'L15-21', 'L22-28')
        settings = {key: {key} for key in pathways}
        settings['all'] = set(pathways)
        prefix = protocol_name(args) if args.protocol else suite
        common = [
            sys.executable, PRETRAINED_PUBMED_SCRIPT,
            '--mode', mode, '--manifest-json', manifest,
            '--output-dir', args.output_dir, '--save-dialogues',
        ]
        if args.no_cuda:
            common.append('--no-cuda')
        if args.eval_valid:
            common.append('--eval-valid')
        if args.protocol == 'valid':
            common.append('--valid-only')

        def arm(seed, removed, fixed=False):
            rem = [p for p in pathways if p in removed]
            code = ''.join('0' if p in removed else '1' for p in pathways)
            kind = 'F' if fixed else 'T'
            extra = ['--seed', str(seed), '--run-name', f'{prefix}_{kind}_{code}_s{seed}']
            if fixed:
                ckpt = os.path.join(args.output_dir, f'{prefix}_T{"1" * len(pathways)}_s{seed}.pt')
                extra.extend(['--load-ckpt', ckpt, '--eval-only', '--eval-removed', *rem])
            else:
                if rem:
                    extra.extend(['--removed', *rem])
                if args.evaluate_test:
                    extra.append('--save-ckpt')
            return common + extra

        intact, fixed_d, retrained_d, full_matrix = [], {k: [] for k in settings}, {k: [] for k in settings}, []
        for seed in seeds:
            base_tag = f'{prefix}_T{"1" * len(pathways)}_s{seed}'
            intact.append(common + ['--seed', str(seed), '--run-name', base_tag, '--save-ckpt'])
            for key, removed in settings.items():
                fixed_d[key].append(arm(seed, removed, fixed=True))
                retrained_d[key].append(arm(seed, removed))
            full_matrix.append(intact[-1])
            full_matrix.extend(fixed_d[key][-1] for key in settings)
            full_matrix.extend(retrained_d[key][-1] for key in settings)
        return pathways, intact, fixed_d, retrained_d, full_matrix, arm

    pathway_flags = {
        'router': 'router-summary',
        'experts': 'expert-summary',
        'first_stage': 'stage1-summary',
        'view_fusion': 'fusion-summary',
    }
    dense_suite = suite in ('dialogue_acts', 'pubmed_rct', 'pubmed_skip', 'pubmed_heads', 'conll2003')
    if dense_suite:
        if suite == 'pubmed_heads':
            n_items = args.dataset_configs[args.dataset].get('n_heads', 4)
            pathway_flags = {f'head_{i}': None for i in range(1, n_items + 1)}
        else:
            n_layers = args.dataset_configs[args.dataset].get('n_layers', 4)
            pathway_flags = {f'layer_{i}': None for i in range(1, n_layers + 1)}
    elif suite == 'rq2':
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
    if dense_suite:
        kind_map = {'dialogue_acts': 'bias', 'pubmed_rct': 'residual', 'pubmed_skip': 'skip',
                    'pubmed_heads': 'head', 'conll2003': 'residual'}
        common = ['--backbone', 'dialogue_act_transformer', '--pathway-kind', kind_map[suite]]
    elif suite != 'rq2':
        common.extend(['--stage1-bias', '--fusion-bias-mode', 'phi'])
    if suite == 'sixpath':
        common.extend(['--branch-gate-bias-mode', 'phi'])
    if args.context_free_experts:
        common.append('--context-free-experts')
    if suite == 'fourpath_unfrozen':
        common.append('--unfreeze-text-encoder')
        if args.text_encoder_top_layers is not None:
            common.extend(['--text-encoder-top-layers', str(args.text_encoder_top_layers)])
    if args.protocol == 'valid':
        common.append('--valid-only')

    pathways = tuple(pathway_flags)
    settings = {key: {key} for key in pathways}
    settings['all'] = set(pathways)
    resampling_probe = args.resampling_probe
    if resampling_probe is not None and resampling_probe not in pathways:
        raise ValueError(f'Choose a probe from {", ".join(pathways)}')

    def mask_flags(removed, fixed=False):
        prefix = '--eval-' if fixed else '--'
        if dense_suite:
            return [prefix + 'layer-biases', *('zero' if key in removed else 'phi' for key in pathways)]
        return [
            item
            for key, flag in pathway_flags.items()
            for item in (prefix + flag, 'zero' if key in removed else 'phi')
        ]

    intact, fixed, retrained, full_matrix = [], {key: [] for key in settings}, {key: [] for key in settings}, []
    dataset = args.dataset
    prefix = protocol_name(args) if args.protocol else f'{suite}_{dataset}'
    if not args.protocol and args.text_encoder_top_layers is not None:
        prefix += f'_top{args.text_encoder_top_layers}'
    if not args.protocol and args.context_free_experts:
        prefix += '_1utt'

    def arm(seed, removed, fixed=False):
        code = ''.join('0' if pathway in removed else '1' for pathway in pathways)
        kind = 'F' if fixed else 'T'
        extra = mask_flags(removed, fixed=fixed)
        if fixed:
            ckpt = os.path.join(args.output_dir, f'{prefix}_T{"1" * len(pathways)}_s{seed}.pt')
            extra.extend(['--load-ckpt', ckpt, '--eval-only'])
        elif args.evaluate_test:
            extra.append('--save-ckpt')
        return build_base_cmd(args, seed, f'{prefix}_{kind}_{code}_s{seed}', common + extra, dataset=dataset)

    for seed in seeds:
        base_tag = f'{prefix}_T{"1" * len(pathways)}_s{seed}'
        intact.append(build_base_cmd(args, seed, base_tag, common + ['--save-ckpt'], dataset=dataset))
        for key, removed in settings.items():
            fixed[key].append(arm(seed, removed, fixed=True))
            retrained[key].append(arm(seed, removed))
        full_matrix.append(intact[-1])
        full_matrix.extend(fixed[key][-1] for key in settings)
        retraining_keys = settings if resampling_probe is None else (resampling_probe, 'all')
        full_matrix.extend(retrained[key][-1] for key in retraining_keys)
        if args.joint_pairs:
            if suite == 'fourpath' and dataset in ('MELD', 'IEMOCAP'):
                pairs = combinations(pathways, 2)
            elif suite == 'fourpath' and dataset == 'M3ED':
                pairs = [('experts', 'view_fusion')]
            elif suite == 'sixpath' and dataset == 'MELD':
                pairs = [('experts', 'first_stage_av')]
            else:
                raise ValueError('Table 19 pairs require a supported fourpath or sixpath setting')
            for pair in pairs:
                full_matrix.extend((arm(seed, set(pair), fixed=True), arm(seed, set(pair))))
    return pathways, intact, fixed, retrained, full_matrix, arm


def run_calibrated_suite(args, seeds, defaults):
    from evaluate import cmd_structural_check
    from src.metrics import (
        check_calibration_protocol,
        evaluate_gray_zone_decision,
        load_arm_records,
        paired_contrast_bootstrap_ci,
        search_ranked_design,
        select_removal_set,
    )

    pathways, intact, fixed, retrained, _, arm = multi_path_commands(args, seeds, args.suite)
    if args.suite in ('pubmed_roberta', 'pubmed_qwen'):
        # All weights stay in use for both input masking and causal layer-group attention cutting (Table 14 & App. D.4).
        structural = {
            'removal_kind': 'roberta-input-mask' if args.suite == 'pubmed_roberta' else 'qwen-layer-groups',
            'structural_pass': True,
            'structural_check': 'pass',
            'keeps_param_count': True,
            'shared_upstream_source': True,
        }
    else:
        removal_kind_map = {'pubmed_rct': 'residual', 'conll2003': 'residual', 'pubmed_skip': 'skip', 'pubmed_heads': 'head'}
        structural = cmd_structural_check(SimpleNamespace(
            config=args.config, dataset=args.dataset, feature_set=args.feature_set, backbone='auto',
            variant='tamed', placement='joint', expert_cond='dynamic', top_k=0,
            separate_stage2=False, removal_kind=removal_kind_map.get(args.suite, 'bias'),
            k_paths=len(pathways),
        ))

    def run_scores(commands, split):
        score_key = 'entity_f1_raw' if args.dataset == 'CoNLL2003' else 'wf1_raw'
        scores = []
        for command in commands:
            subprocess.run(command, check=True)
            tag = command[command.index('--run-name') + 1]
            with (Path(args.output_dir) / f'{tag}.json').open(encoding='utf-8') as stream:
                scores.append(json.load(stream)[f'{split}_{score_key}'])
        return sum(scores) / len(scores)

    decision_split = args.protocol
    threshold = defaults['decision_threshold'] if args.tolerance is None else args.tolerance
    band = tuple(threshold + endpoint - defaults['decision_threshold'] for endpoint in defaults['borderline_band'])
    rank_only = args.protocol_strategy == 'drop-lowest-ranked'
    design_only = args.protocol_strategy == 'stepwise-design'
    full_only = args.protocol_strategy == 'full-retrain'
    prior_only = args.protocol_strategy == 'prior-offset'
    baseline = run_scores(intact, decision_split)
    fixed_scores = {key: run_scores(fixed[key], decision_split) for key in pathways}
    rel = {key: baseline - fixed_scores[key] for key in pathways}
    trained = {}
    rec_all = rec_probe = None
    if not (rank_only or design_only or full_only):
        fixed_scores['all'] = run_scores(fixed['all'], decision_split)
        probe = max(rel, key=rel.get)
        trained[probe] = run_scores(retrained[probe], decision_split)
        rec_probe = trained[probe] - fixed_scores[probe]
        passes_prior = (args.probe_first_offset is None
                        or abs(rec_probe - args.probe_first_offset) <= defaults['probe_threshold'] + 1e-12)
        if structural['structural_pass'] and passes_prior and not prior_only:
            trained['all'] = run_scores(retrained['all'], decision_split)
            rec_all = trained['all'] - fixed_scores['all']

    gray_zone_extra_runs = 0
    probe_15s_cost = None
    if rank_only:
        lowest = min(rel, key=rel.get)
        plan = None
        decisions = {key: {'reliance': value, 'necessity_estimate': None, 'source': 'rank_only', 'keep': key != lowest}
                     for key, value in rel.items()}
    elif design_only:
        plan, decisions = None, None
    elif full_only:
        plan = None
        trained.update({key: run_scores(retrained[key], decision_split) for key in pathways})
    else:
        gray_zone_info = None
        if getattr(args, 'gray_zone_seeds', False) and structural['structural_pass'] and rec_all is not None:
            ref_gap = abs(rec_probe - args.probe_first_offset) if args.probe_first_offset is not None else None
            gray_zone_info = evaluate_gray_zone_decision(abs(rec_probe - rec_all), reference_gap=ref_gap)
            if gray_zone_info['action'] == 'upgrade_15s' and len(seeds) < 15:
                extra_seeds = [s for s in range(42, 57) if s not in seeds][: 15 - len(seeds)]
                _, intact_15, fixed_15, retrained_15, _, _ = multi_path_commands(args, extra_seeds, args.suite)
                base_extra = run_scores(intact_15, decision_split)
                fixed_probe_extra = run_scores(fixed_15[probe], decision_split)
                fixed_all_extra = run_scores(fixed_15['all'], decision_split)
                tr_probe_extra = run_scores(retrained_15[probe], decision_split)
                tr_all_extra = run_scores(retrained_15['all'], decision_split)
                n0, n1 = len(seeds), len(extra_seeds)
                rec_probe = (n0 * rec_probe + n1 * (tr_probe_extra - fixed_probe_extra)) / (n0 + n1)
                rec_all = (n0 * rec_all + n1 * (tr_all_extra - fixed_all_extra)) / (n0 + n1)
                baseline_15 = (n0 * baseline + n1 * base_extra) / (n0 + n1)
                tr_probe_15 = (n0 * trained[probe] + n1 * tr_probe_extra) / (n0 + n1)
                probe_15s_cost = baseline_15 - tr_probe_15
                gray_zone_extra_runs = n1 * 3  # intact + probe + control on extra seeds (Table 5 & App. D.5)
                gray_zone_info['upgraded_seeds'] = extra_seeds
                gray_zone_info['probe_gap_15s'] = abs(rec_probe - rec_all)
                gray_zone_info['extra_runs'] = gray_zone_extra_runs
        pathway_se = None
        use_adaptive_band = not getattr(args, 'fixed_band', False)
        boot_metric = 'entity_f1' if args.dataset == 'CoNLL2003' else 'wf1'
        boot_label_names = None
        if use_adaptive_band and structural['structural_pass'] and rec_all is not None:
            # Compute paired bootstrap SE s_hat_k of calibrated cost Rel(k) - Rec(S_all) = J - F_k - (T_all - F_all)
            # using entity-level F1 for CoNLL-2003 (Table 20) and W-F1 otherwise.
            if boot_metric == 'entity_f1':
                intact_tag = intact[0][intact[0].index('--run-name') + 1]
                intact_json = Path(args.output_dir) / f'{intact_tag}.json'
                if intact_json.exists():
                    boot_label_names = json.loads(intact_json.read_text(encoding='utf-8')).get('label_names')
                if boot_label_names is None:
                    ds_cfg = args.dataset_configs['CoNLL2003']
                    if '--data-path' in intact[0]:
                        conll_path = intact[0][intact[0].index('--data-path') + 1]
                    else:
                        conll_path = str(Path(args.data_dir) / ds_cfg['pickle_name'])
                    if Path(conll_path).exists():
                        with open(conll_path, 'rb') as f:
                            boot_label_names = pickle.load(f).get('label_names')
                if not boot_label_names:
                    raise ValueError('CoNLL2003 adaptive band requires label_names for entity-level F1 bootstrap')

            def _dlg_paths(cmds):
                suffix = '_valid_dialogues.pk' if decision_split == 'valid' else '_dialogues.pk'
                return [str(Path(args.output_dir) / f"{c[c.index('--run-name') + 1]}{suffix}") for c in cmds]
            try:
                arms_common = {
                    'J': load_arm_records(_dlg_paths(intact)),
                    'F_all': load_arm_records(_dlg_paths(fixed['all'])),
                    'T_all': load_arm_records(_dlg_paths(retrained['all'])),
                }
                pathway_se = {}
                for key in pathways:
                    if key == probe:
                        continue
                    arms_k = {**arms_common, 'F_k': load_arm_records(_dlg_paths(fixed[key]))}
                    ci_k = paired_contrast_bootstrap_ci(
                        arms_k, {'J': 1.0, 'F_k': -1.0, 'T_all': -1.0, 'F_all': 1.0},
                        n_draws=10000, alpha=0.05, seed=42,
                        metric=boot_metric, label_names=boot_label_names,
                    )
                    pathway_se[key] = ci_k['se']
            except FileNotFoundError:
                pathway_se = None
        plan = check_calibration_protocol(
            rel, rec_all, rec_probe=rec_probe, n_seeds=len(seeds),
            keeps_param_count=structural['keeps_param_count'],
            shared_upstream_source=structural['shared_upstream_source'],
            probe_threshold=defaults['probe_threshold'], borderline_band=band,
            reference_offset=args.probe_first_offset, use_prior_as_offset=prior_only,
            pathway_se=pathway_se,
        )
        if gray_zone_info is not None:
            plan['gray_zone_check'] = gray_zone_info
        for key in plan['retrain_individually']:
            if key not in trained:
                trained[key] = run_scores(retrained[key], decision_split)
    calibrated = bool(plan and plan['accepted'])

    def pathway_decisions():
        decisions = {}
        for key in pathways:
            if key in trained:
                cost = probe_15s_cost if (probe_15s_cost is not None and plan and key == plan['probe_key']) else (baseline - trained[key])
            else:
                cost = rel[key] - plan['offset_used']
            decisions[key] = {
                'reliance': rel[key], 'necessity_estimate': cost,
                'source': 'retrained' if key in trained else f"calibrated_{plan['offset_source']}",
                'keep': cost >= threshold - 1e-12,
            }
        return decisions

    if plan or full_only:
        decisions = pathway_decisions()
    joint_fitted = {}
    if 'all' in trained:
        joint_fitted[frozenset(pathways)] = (trained['all'], retrained['all'])
    initial_joint_fits = len(joint_fitted)
    initial_trained = len(trained)
    fixed_joint = {frozenset(pathways): fixed_scores['all']} if 'all' in fixed_scores else {}

    def fit_joint(candidate):
        if candidate not in joint_fitted:
            commands = [arm(seed, candidate) for seed in seeds]
            joint_fitted[candidate] = (run_scores(commands, decision_split), commands)
        return joint_fitted[candidate]

    def fixed_joint_score(candidate):
        if candidate not in fixed_joint:
            fixed_joint[candidate] = run_scores([arm(seed, candidate, fixed=True) for seed in seeds], decision_split)
        return fixed_joint[candidate]

    def joint_cost(candidate):
        if not calibrated:
            return baseline - fit_joint(candidate)[0]
        return baseline - fixed_joint_score(candidate) - plan['offset_used']

    def search():
        single_costs = {key: row['necessity_estimate'] for key, row in decisions.items()}
        return select_removal_set(single_costs, joint_cost, threshold, skip_by_single_sum=not calibrated)

    if rank_only:
        dropped, steps = [lowest], [{'candidate': [lowest], 'necessity_estimate': None, 'drop': True}]
    elif design_only:
        dropped, steps = search_ranked_design(rel, lambda candidate: baseline - fit_joint(candidate)[0], threshold)
    else:
        dropped, steps = search()
    search_models = len(joint_fitted) - initial_joint_fits
    final_score, final_commands = baseline, intact
    fallback_models = 0
    final_checks = []
    extra_checks = []
    selection_rounds = [steps]
    while True:
        rejects_calibration = False
        if dropped:
            candidate = frozenset(dropped)
            if len(dropped) == 1 and not design_only:
                key = dropped[0]
                final_commands = retrained[key]
                if key not in trained:
                    trained[key] = run_scores(final_commands, decision_split)
                final_score = trained[key]
            else:
                final_score, final_commands = fit_joint(candidate)
            final_cost = baseline - final_score
            recovery = gap = None
            if calibrated and not prior_only:
                fixed_score = fixed_scores[dropped[0]] if len(dropped) == 1 else fixed_joint_score(candidate)
                recovery = final_score - fixed_score
                gap = abs(recovery - rec_all)
                rejects_calibration = gap > defaults['probe_threshold'] + 1e-12
            accepted_final = not rejects_calibration and (rank_only or final_cost < threshold - 1e-12)
            final_checks.append({
                'candidate': dropped.copy(), 'retrained_cost': final_cost, 'recovery': recovery,
                'probe_gap': gap, 'rejects_calibration': rejects_calibration, 'accepted': accepted_final,
            })
            if not rejects_calibration and not accepted_final:
                dropped = dropped[:-1]
                final_score, final_commands = baseline, intact
                continue
        if calibrated and not rejects_calibration and getattr(args, 'extra_probes', 0):
            candidates = [key for key in pathways if key not in dropped and key not in trained]
            candidates.sort(key=lambda key: abs(decisions[key]['necessity_estimate'] - threshold))
            for key in candidates[:args.extra_probes]:
                trained[key] = run_scores(retrained[key], decision_split)
                recovery = trained[key] - fixed_scores[key]
                gap = abs(recovery - rec_all)
                rejects_calibration = gap > defaults['probe_threshold'] + 1e-12
                extra_checks.append({'pathway': key, 'recovery': recovery, 'probe_gap': gap,
                                     'rejects_calibration': rejects_calibration})
                if rejects_calibration:
                    break
            decisions = pathway_decisions()
        if rejects_calibration:
            calibrated = False
            for key in pathways:
                if key not in trained:
                    trained[key] = run_scores(retrained[key], decision_split)
                    fallback_models += 1
            decisions = pathway_decisions()
            before = len(joint_fitted)
            dropped, steps = search()
            selection_rounds.append(steps)
            search_models += len(joint_fitted) - before
            final_score, final_commands = baseline, intact
            continue
        break

    decision_models = initial_trained + fallback_models + len(extra_checks)
    decision_runs = decision_models * len(seeds) + gray_zone_extra_runs
    extra_runs = (len(trained) - decision_models + len(joint_fitted) - initial_joint_fits) * len(seeds)
    report = {
        'decision_split': decision_split, 'seeds': list(seeds), 'structural': structural,
        'strategy': args.protocol_strategy, 'decision_threshold': threshold, 'protocol': plan,
        'adaptive_band_metric': boot_metric if not getattr(args, 'fixed_band', False) else None,
        'calibration_accepted': calibrated if plan else None,
        'extra_probe_checks': extra_checks,
        'all_off_reliance': baseline - fixed_scores['all'] if 'all' in fixed_scores else None,
        'pathway_decisions': decisions,
    }
    report['training_models'] = {
        'full_retraining': len(pathways) if full_only else 0,
        'probe': int(plan is not None),
        'control': int('all' in trained),
        'borderline': len(plan['borderline_pathways']) if plan and plan['accepted'] else 0,
        'after_rejection': fallback_models + (len(pathways) - 1 if plan and not plan['accepted'] else 0),
        'extra_probes': len(extra_checks),
        'gray_zone_extra_runs': gray_zone_extra_runs,
        'joint_search': 0 if design_only else search_models,
        'ranked_search': search_models if design_only else 0,
        'final': extra_runs // len(seeds) - search_models,
    }
    report['final_design'] = {
        'dropped': dropped, 'steps': steps, 'selection_rounds': selection_rounds,
        'final_checks': final_checks, 'retrained_cost': baseline - final_score,
        'extra_training_runs': extra_runs,
        'total_training_runs_excluding_intact': decision_runs + extra_runs,
    }
    if decision_split == 'test':
        report.update(test_control_offset=rec_all, test_pathways=decisions)
    out = Path(args.output_dir) / f'{protocol_name(args)}.json'
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(out)

    if args.evaluate_test:
        def evaluate_checkpoints(commands):
            test_commands = []
            for original in commands:
                command = [arg for arg in original if arg not in ('--valid-only', '--save-ckpt')]
                tag_index = command.index('--run-name') + 1
                tag = command[tag_index]
                if '--eval-only' not in command:
                    checkpoint = Path(args.output_dir) / f'{tag}.pt'
                    command.extend(['--eval-only', '--load-ckpt', str(checkpoint)])
                command[tag_index] = f'{tag}_test'
                test_commands.append(command)
            return run_scores(test_commands, 'test')

        test_out = out.with_name(f'{out.stem}_test.json')
        test_report = {
            'validation_report': out.name, 'dropped': dropped,
            ('test_entity_f1' if args.dataset == 'CoNLL2003' else 'test_wf1'): evaluate_checkpoints(final_commands),
        }
        test_out.write_text(json.dumps(test_report, indent=2) + '\n', encoding='utf-8')
        print(test_out)


def suite_new_corpora(args, seeds):
    """Tables 10 and 15, Figure 6, Appendix D.2: DailyDialog & EmoryNLP bias removal set in advance."""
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
    """Tables 7 and 9, Appendix C.2-C.3: heads, component ablations, backbones, conditioning controls."""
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

        # Single-stream backbones (Table 9a)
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

        # Conditioning controls (i)-(vi) (Appendix C.2)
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
    """Appendix C.1: 5-fold IEMOCAP held-out session rotation (Sessions 1-5)."""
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
            'rq1', 'rq2', 'source', 'saturation', 'fourpath', 'fourpath_unfrozen',
            'sixpath', 'new_corpora', 'dialogue_acts', 'pubmed_rct', 'pubmed_skip',
            'pubmed_heads', 'pubmed_roberta', 'pubmed_qwen', 'conll2003', 'rq3', 'sessions', 'all',
        ],
    )
    parser.add_argument('--dataset', default='IEMOCAP', choices=['IEMOCAP', 'MELD', 'M3ED', 'DailyDialog', 'DailyDialogActs', 'EmoryNLP', 'PubMedRCT', 'CoNLL2003'])
    parser.add_argument('--meld-split', choices=['MELD-F', 'MELD-C', 'MELD-P'])
    parser.add_argument('--feature-set', default='auto', choices=['auto', 'wavlm_clip', 'sdt', 'cached', 'affectdenseface', 'roberta'])
    parser.add_argument('--session-cond', default='dynamic', choices=['dynamic', 'additive'])
    parser.add_argument('--data-dir', default='data')
    parser.add_argument('--manifest-json', default=None, help='PubMed RCT abstracts manifest for pubmed_roberta / pubmed_qwen (Table 4)')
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
    parser.add_argument('--protocol', choices=('valid', 'test'),
                        help='Use validation for design selection, or test for the retrospective comparison')
    parser.add_argument('--protocol-strategy', choices=('full', 'full-retrain', 'prior-offset', 'drop-lowest-ranked', 'stepwise-design'),
                        default='full', help='Choose a calibration or design-search strategy')
    band_group = parser.add_mutually_exclusive_group()
    band_group.add_argument('--adaptive-band', action='store_true',
                            help='Use Algorithm 1 noise-aware borderline band w_k = max(0.05, s_hat_k) (default when dialogues exist)')
    band_group.add_argument('--fixed-band', action='store_true',
                            help='Use fixed borderline band w = 0.05 instead of max(0.05, s_hat_k) (Table 5)')
    parser.add_argument('--gray-zone-seeds', action='store_true',
                        help='Upgrade intact/probe/control to 15 seeds when gap falls in (0.05, 0.11] (Table 5 & App. D.5)')
    parser.add_argument('--tolerance', type=float, help='Override the protocol tolerance and center the band on it')
    parser.add_argument('--eval-valid', action='store_true', help='Record validation scores alongside test scores in the full matrix')
    parser.add_argument('--evaluate-test', action='store_true', help='Score the final validation-selected design on the test split')
    prior = parser.add_mutually_exclusive_group()
    prior.add_argument('--use-corpus-prior', action='store_true',
                       help='Enable the K=2 validation corpus prior screen (Tables 5, 17, 18; disabled by default per Section 4.4)')
    prior.add_argument('--probe-first-offset', type=float, help='Override the known offset for the same corpus and removal')
    prior.add_argument('--no-corpus-prior', action='store_true', help='Explicitly disable corpus priors (default behavior)')
    parser.add_argument('--joint-pairs', action='store_true', help='Add the fixed-weight and retrained joint removals of Table 19')
    parser.add_argument('--resampling-probe', help='Run the extra Table 5 / Appendix D.5 seeds for this probe and the all-off control')
    parser.add_argument('--context-free-experts', action='store_true', help='Run the S5 one-utterance expert setting')
    parser.add_argument('--extra-probes', type=int, choices=(1, 2, 3), default=0,
                        help='Test the closest calibrated labels outside the final design (Table 21)')
    parser.add_argument('--text-encoder-top-layers', type=int, choices=(1, 2, 4, 8),
                        help='Train only this many top RoBERTa blocks in fourpath_unfrozen')
    args = parser.parse_args()
    if args.evaluate_test and args.protocol != 'valid':
        parser.error('--evaluate-test requires --protocol valid')
    if args.eval_valid and args.protocol:
        parser.error('--eval-valid is for collecting both splits in the full matrix')
    if (args.probe_first_offset is not None or args.no_corpus_prior or args.use_corpus_prior) and not args.protocol:
        parser.error('--use-corpus-prior, --probe-first-offset, and --no-corpus-prior require --protocol')
    if not args.protocol and (args.protocol_strategy != 'full' or args.tolerance is not None):
        parser.error('--protocol-strategy and --tolerance require --protocol')
    if args.joint_pairs and (args.protocol or args.suite not in ('fourpath', 'sixpath')):
        parser.error('--joint-pairs requires the full fourpath or sixpath suite')
    if args.resampling_probe and (
        args.protocol or args.joint_pairs or args.suite not in ('fourpath', 'fourpath_unfrozen', 'sixpath')
    ):
        parser.error('--resampling-probe requires fourpath, fourpath_unfrozen, or sixpath without --protocol or --joint-pairs')
    if args.text_encoder_top_layers is not None and args.suite != 'fourpath_unfrozen':
        parser.error('--text-encoder-top-layers requires --suite fourpath_unfrozen')
    if args.context_free_experts and (args.suite != 'fourpath' or args.dataset != 'IEMOCAP'):
        parser.error('--context-free-experts requires --suite fourpath --dataset IEMOCAP')
    if args.extra_probes and (not args.protocol or args.protocol_strategy != 'full'):
        parser.error('--extra-probes requires --protocol and the full strategy')
    return args


def main():
    args = parse_args()
    if args.suite == 'dialogue_acts':
        args.dataset = 'DailyDialogActs'
    if args.suite in ('pubmed_rct', 'pubmed_skip', 'pubmed_heads', 'pubmed_roberta', 'pubmed_qwen'):
        args.dataset = 'PubMedRCT'
    if args.suite == 'conll2003':
        args.dataset = 'CoNLL2003'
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
        'saturation': suite_saturation,
        **{
            name: (lambda args, seeds, suite=name: multi_path_commands(args, seeds, suite)[4])
            for name in ('fourpath', 'fourpath_unfrozen', 'sixpath', 'dialogue_acts', 'pubmed_rct', 'pubmed_skip', 'pubmed_heads', 'conll2003')
        },
        'pubmed_roberta': lambda args, seeds: suite_pretrained_pubmed(args, seeds, 'roberta-input-mask'),
        'pubmed_qwen': lambda args, seeds: suite_pretrained_pubmed(args, seeds, 'qwen-layer-groups'),
        'new_corpora': suite_new_corpora,
        'rq3': suite_rq3,
        'sessions': suite_sessions,
    }
    english = args.dataset in ('IEMOCAP', 'MELD')
    multimodal = english or args.dataset == 'M3ED'
    supported = {
        'rq1': multimodal, 'rq2': multimodal, 'source': english, 'saturation': english,
        'fourpath': multimodal, 'fourpath_unfrozen': english,
        'sixpath': args.dataset == 'MELD', 'new_corpora': True,
        'dialogue_acts': args.dataset == 'DailyDialogActs',
        'pubmed_rct': args.dataset == 'PubMedRCT',
        'pubmed_skip': args.dataset == 'PubMedRCT',
        'pubmed_heads': args.dataset == 'PubMedRCT',
        'pubmed_roberta': args.dataset == 'PubMedRCT',
        'pubmed_qwen': args.dataset == 'PubMedRCT',
        'conll2003': args.dataset == 'CoNLL2003',
        'rq3': multimodal, 'sessions': True,
    }
    if args.suite != 'all' and not supported[args.suite]:
        raise ValueError(f'The paper does not run {args.suite} on {args.dataset}')
    if args.protocol:
        if args.suite not in ('rq2', 'fourpath', 'fourpath_unfrozen', 'sixpath', 'dialogue_acts', 'pubmed_rct', 'pubmed_skip', 'pubmed_heads', 'pubmed_roberta', 'pubmed_qwen', 'conll2003'):
            raise ValueError('--protocol requires a pathway-removal suite')
        if args.probe_first_offset is None and args.use_corpus_prior and args.suite != 'rq2':
            args.probe_first_offset = cfg['defaults'].get('bias_probe_priors', {}).get(args.dataset)
        if args.protocol_strategy == 'prior-offset' and args.probe_first_offset is None:
            raise ValueError('The prior-offset strategy needs --use-corpus-prior or --probe-first-offset')
        if args.dry_run:
            pathways, intact, fixed, retrained, _, _ = multi_path_commands(args, seeds, args.suite)
            if args.probe_first_offset is not None:
                print(f'Known offset for the probe screen: {args.probe_first_offset:g}')
            print('Intact and fixed-weight single removals')
            for cmd in intact + [cmd for key in pathways for cmd in fixed[key]]:
                print(subprocess.list2cmdline(cmd))
            if args.protocol_strategy == 'drop-lowest-ranked':
                print('Retrain only the final design without the pathway of smallest reliance')
            elif args.protocol_strategy == 'stepwise-design':
                print('Retrain successive prefixes of the ablation ranking until the cost reaches the tolerance')
            elif args.protocol_strategy == 'full-retrain':
                print('Retrain every single removal, then test cumulative candidates in order of measured cost')
                for key in pathways:
                    for cmd in retrained[key]:
                        print(subprocess.list2cmdline(cmd))
            else:
                print('Fixed-weight all-off evaluation')
                for cmd in fixed['all']:
                    print(subprocess.list2cmdline(cmd))
                print('Conditional retraining')
                for key, commands in retrained.items():
                    if key != 'all' or args.protocol_strategy == 'full':
                        for cmd in commands:
                            print(subprocess.list2cmdline(cmd))
                print('Joint removals and final retraining depend on the observed costs')
        else:
            run_calibrated_suite(args, seeds, cfg['defaults'])
        return
    if args.suite == 'all':
        cmds = []
        for key in (
            'rq1', 'rq2', 'source', 'fourpath', 'fourpath_unfrozen',
            'sixpath', 'new_corpora', 'dialogue_acts', 'pubmed_rct', 'conll2003', 'rq3', 'sessions',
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
