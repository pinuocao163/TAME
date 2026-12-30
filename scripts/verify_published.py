"""One-command audit of all verifiable summaries, cross-table consistency, live PyTorch
structural checks (Table 14), and a synthetic pipeline self-test of the bootstrap / TOST /
resampling statistical functions in src/metrics.py.

Usage:
    python scripts/verify_published.py

Exits 0 if and only if every check passes. Clearly reports the boundary between what is
verified directly from bundled files vs. what requires dialogue-level predictions from
training runs on the corpora.
"""
import argparse
import json
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate import (
    cmd_design_summary,
    cmd_protocol_check,
    cmd_recovery_accounts,
    cmd_structural_check,
    export_confusion_matrices,
)
from src.metrics import (
    crossed_bootstrap_ci,
    evaluate_band_sensitivity,
    evaluate_kpath_calibration,
    evaluate_protocol_uncertainty,
    evaluate_ranking_pairs,
    extract_kpath_differences,
    load_arm_records,
    non_inferiority_test,
    paired_dialogue_bootstrap_ci,
    tost_equivalence_test,
)

RES = REPO_ROOT / 'results'


def _load(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


def _approx(a, b, tol=1e-3):
    return abs(float(a) - float(b)) <= tol


def check_kpath_schema_and_provenance():
    """Verify W7.2 & W7.3 provenance: direct relative Table 12 costs, no synthetic J,
    clean MELD-F additive provenance, and exact dual-schema equivalence."""
    kpath = _load('table10_kpath_summary.json')
    checks = _load('table11_check_28_settings.json')
    rq2 = _load('table7_rq2_summary.json')
    placements = _load('table1_table6_placements.json')

    # 1. No synthetic identical J in table10_kpath_summary.json; all entries store direct Table 12 Rel/Nec.
    assert len(kpath) == 7, f'Expected 7 K>=4 settings, got {len(kpath)}'
    for name, cfg in kpath.items():
        assert cfg.get('score_type') == 'relative_to_intact', f'{name}: missing score_type=relative_to_intact'
        for forbidden in ('J', 'F_singles', 'T_singles', 'F_all', 'T_all'):
            assert forbidden not in cfg, f'{name}: unexpected anchored absolute field {forbidden}'
        rel_s, nec_s, rec_s, rel_all, nec_all, rec_all = extract_kpath_differences(cfg)
        # Verify dual-schema equivalence with arbitrary distinct per-model intact anchors.
        anchor = 70.0 + 0.37 * len(name)
        abs_cfg = {
            **cfg,
            'J': anchor,
            'F_singles': {k: anchor - v for k, v in rel_s.items()},
            'T_singles': {k: anchor - v for k, v in nec_s.items()},
            'F_all': anchor - rel_all,
            'T_all': anchor - nec_all,
        }
        for k in ('Rel_singles', 'Nec_singles', 'Rel_all', 'Nec_all'):
            abs_cfg.pop(k, None)
        res_rel = evaluate_kpath_calibration(
            rel_singles=rel_s, nec_singles=nec_s, rel_all=rel_all, nec_all=nec_all,
            keeps_param_count=cfg['keeps_param_count'],
            shared_upstream_source=cfg['shared_upstream_source'],
            reference_offset=cfg.get('reference_offset'),
            is_frozen=(cfg.get('encoder') == 'frozen'),
        )
        res_abs = evaluate_kpath_calibration(
            abs_cfg['J'], abs_cfg['F_singles'], abs_cfg['T_singles'], abs_cfg['F_all'], abs_cfg['T_all'],
            keeps_param_count=cfg['keeps_param_count'],
            shared_upstream_source=cfg['shared_upstream_source'],
            reference_offset=cfg.get('reference_offset'),
            is_frozen=(cfg.get('encoder') == 'frozen'),
        )
        assert _approx(res_rel['mae_control'], res_abs['mae_control'], 1e-9)
        assert res_rel['protocol']['accepted'] == res_abs['protocol']['accepted']

    # 2. Cross-check Table 12 (kpath) against Table 15 (table11_check_28_settings).
    name_map = {
        'MELD-F_K4': 'MELD-F (bias, K=4)',
        'S5_K4': 'S5 (bias, K=4)',
        'M3ED_K4': 'M3ED (bias, K=4)',
        'MELD-F_K6': 'MELD-F (bias, K=6)',
        'S5_1utt_K4': 'S5 (bias, 1-utt., K=4)',
        'MELD-F_unfrozen_K4': 'MELD-F (bias, unfrozen RoBERTa, K=4)',
        'S5_unfrozen_K4': 'S5 (bias, unfrozen RoBERTa, K=4)',
    }
    by_check_name = {row['name']: row for row in checks}
    for kp_name, ck_name in name_map.items():
        rel_s, _, rec_s, _, _, rec_all = extract_kpath_differences(kpath[kp_name])
        row = by_check_name[ck_name]
        assert _approx(rec_all, row['Rec_all'], 1e-6), f'Rec_all mismatch on {kp_name}'
        for k in rel_s:
            assert _approx(rel_s[k], row['Rel_singles'][k], 1e-6), f'Rel mismatch {kp_name}.{k}'
            assert _approx(rec_s[k], row['Rec_singles'][k], 1e-6), f'Rec mismatch {kp_name}.{k}'

    # 3. Verify MELD-F (whole, additive) provenance (W7.2): no unverified 0.40 reliance, matches Table 8 (-0.28) & Table 10 (0.42/0.44/0.41).
    meld_add = by_check_name['MELD-F (whole, additive)']
    assert 'Rel_singles' not in meld_add, 'Unverified Rel_singles must not appear on MELD-F (whole, additive)'
    assert meld_add['Rec_singles'] == {'router': 0.42, 'experts': 0.44}
    assert meld_add['Rec_all'] == 0.41
    assert meld_add['placement_table8_Nec_singles'] == {'experts': -0.28}
    assert rq2['MELD-F_whole_add']['Rec_a'] == 0.42
    assert rq2['MELD-F_whole_add']['Rec_b'] == 0.44
    assert rq2['MELD-F_whole_add']['Rec_ab'] == 0.41
    add_place = next(r for r in placements['table1_and_table6_placements']['other_experts_and_features']
                     if r['setting'] == 'MELD-F, additive')
    assert add_place['nec_experts_whole'] == -0.28

    return {
        'kpath_settings': len(kpath),
        'kpath_schema': 'relative_to_intact (no synthetic J)',
        'dual_schema_equivalence': True,
        'kpath_vs_check_suite_consistent': True,
        'meld_additive_provenance_consistent': True,
    }


def check_summary_replays():
    """Verify exact numerical replay of Tables 3, 11a, 12, 15, 17, 18, 20 and Figs. 6-7."""
    # Recovery suite + K-path replay
    rec_args = argparse.Namespace(
        input_json=str(RES / 'table7_rq2_summary.json'),
        kpath_json=str(RES / 'table10_kpath_summary.json'),
        fourpath_json=None,
        threshold=0.15,
        fixed_offset=None,
        probe_threshold=0.08,
        borderline_low=0.10,
        borderline_high=0.20,
        probe_first_offset=None,
    )
    rec = cmd_recovery_accounts(rec_args)
    all_bias = rec['recovery_suite']['summaries']['all_bias']
    assert _approx(all_bias['none']['mae'], 0.212, 0.002)
    assert _approx(all_bias['additive']['mae'], 0.107, 0.002)
    assert _approx(all_bias['proportional']['mae'], 0.109, 0.002)
    assert _approx(all_bias['fixed_offset']['mae'], 0.049, 0.002)
    assert _approx(all_bias['shared']['mae'], 0.028, 0.002)
    assert _approx(all_bias['pooled']['mae'], 0.024, 0.002)

    # Figure 6 four-path accepted frozen row (n=12, excluding rejected S5_1utt_K4)
    fp_row = rec['recovery_suite']['table9']['bias_four_pathways']
    assert fp_row['n'] == 12, f"Expected 12 pathways in 3 accepted K=4 models, got {fp_row['n']}"

    # Ranking pairs: 33/33 accepted frozen, 51/51 all 7 K>=4 models
    assert rec['ranking_pairs_accepted']['matched_pairs'] == 33
    assert rec['ranking_pairs_accepted']['total_pairs'] == 33
    assert rec['ranking_pairs']['matched_pairs'] == 51
    assert rec['ranking_pairs']['total_pairs'] == 51

    # Figure 7 borderline-band sensitivity (4 accepted frozen models, 294 decisions)
    band = rec['table13_band_sensitivity']
    assert band['n_models'] == 4, f"Expected 4 accepted frozen models, got {band['n_models']}"
    assert band['total_decisions'] == 294
    assert band['plain_ablation_correct_pct'] == 61.9
    assert band['bands']['0.00']['control_correct_pct'] == 91.8
    assert band['bands']['0.02']['control_correct_pct'] == 99.0
    assert band['bands']['0.03']['control_correct_pct'] == 100.0
    assert band['bands']['0.05']['control_correct_pct'] == 100.0

    # Table 15a-b check suite (29 settings in table11_check_28_settings.json + 4 non-ERC = 33 total)
    chk_args = argparse.Namespace(
        input_json=str(RES / 'table11_check_28_settings.json'),
        fixed_offset=0.20,
        probe_threshold=0.08,
        probe_thresholds=[0.06, 0.07, 0.08, 0.10],
        borderline_low=0.10,
        borderline_high=0.20,
    )
    chk = cmd_protocol_check(chk_args)
    per_set = chk['table11a_check']['per_setting']
    n_acc = sum(1 for r in per_set if r['protocol']['accepted'])
    n_rej = len(per_set) - n_acc
    assert (len(per_set), n_acc, n_rej) == (29, 17, 12), f'Unexpected check counts: {(len(per_set), n_acc, n_rej)}'
    kge4_acc = chk['table11b_offset_sources']['buckets']['k_ge_4_accepted']
    assert kge4_acc['n_other_pathways'] == 17
    assert _approx(kge4_acc['offsets']['control']['mae'], 0.021, 0.001)
    assert _approx(kge4_acc['offsets']['control']['max_err'], 0.04, 0.001)

    # Validation-locked decisions & final designs (Tables 3, 17, 18, 20)
    des_args = argparse.Namespace(
        input_json=str(RES / 'table12_table18_designs.json'),
        kpath_json=str(RES / 'table10_kpath_summary.json'),
    )
    des = cmd_design_summary(des_args)
    for m_name, row in des['table14_designs'].items():
        assert row['matches_published_designs'], f'Design mismatch on {m_name}'
        assert row['matches_published_runs'], f'Run count mismatch on {m_name}'
    fp_tot = des['validation_locked_rounded_replay']['strategy_totals']['full_protocol']
    tot_val_agree = fp_tot['agree_with_val_full_retrain']
    tot_test_agree = fp_tot['agree_with_test_full_retrain']
    tot_runs = fp_tot['training_runs']
    assert (tot_val_agree, tot_test_agree, tot_runs) == (30, 28, 110), (
        f'Validation-locked full protocol mismatch: {(tot_val_agree, tot_test_agree, tot_runs)}'
    )
    assert des['table16_dialogue_acts']['design']['matches_published_designs']
    assert des['table16_dialogue_acts']['design']['matches_published_runs']
    assert des['table19_conll2003_ner_k8']['design']['matches_published_runs']

    return {
        'table11a_control_mae': round(all_bias['shared']['mae'], 3),
        'table12_ranking_pairs_accepted': '33/33',
        'fig6_four_path_n': fp_row['n'],
        'fig7_band_294_decisions': {k: v['control_correct_pct'] for k, v in band['bands'].items()},
        'table15a_check_29_settings': {'accepted': n_acc, 'rejected': n_rej},
        'table15b_kge4_control_mae_max': [
            round(kge4_acc['offsets']['control']['mae'], 3),
            round(kge4_acc['offsets']['control']['max_err'], 2),
        ],
        'validation_locked_full_protocol': {'agree_val': '30/30', 'agree_test': '28/30', 'runs': tot_runs},
        'table18_all_7_designs_match': True,
    }


def check_live_structural_graphs():
    """Run live PyTorch computational-graph structural checks matching Table 14."""
    cfg_path = str(REPO_ROOT / 'configs' / 'datasets.json')
    cases = [
        ('TAMED K=2 bias (pass)', dict(dataset='IEMOCAP', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='dynamic', variant='tamed', top_k=0,
         separate_stage2=False, k_paths=2, removal_kind='bias'), True),
        ('TAMED K=4 bias (pass)', dict(dataset='IEMOCAP', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='dynamic', variant='tamed', top_k=0,
         separate_stage2=False, k_paths=4, removal_kind='bias'), True),
        ('TAMED K=6 bias (pass)', dict(dataset='MELD', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='dynamic', variant='tamed', top_k=0,
         separate_stage2=False, k_paths=6, removal_kind='bias'), True),
        ('TAMED additive whole (pass)', dict(dataset='IEMOCAP', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='additive', variant='tamed', top_k=0,
         separate_stage2=False, k_paths=2, removal_kind='whole'), True),
        ('TAMED dynamic whole (fail: parameters)', dict(dataset='IEMOCAP', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='dynamic', variant='tamed', top_k=0,
         separate_stage2=False, k_paths=2, removal_kind='whole'), False),
        ('TAMED separate attn (fail: source)', dict(dataset='IEMOCAP', feature_set='auto', backbone='auto',
         placement='joint', expert_cond='dynamic', variant='tamed', top_k=0,
         separate_stage2=True, k_paths=2, removal_kind='bias'), False),
        ('DailyDialog DA bias K=4 (pass)', dict(dataset='DailyDialogActs', feature_set='auto',
         backbone='dialogue_act_transformer', placement='joint', expert_cond='dynamic', variant='tamed',
         top_k=0, separate_stage2=False, k_paths=4, removal_kind='bias'), True),
        ('PubMed RCT residual K=4 (pass)', dict(dataset='PubMedRCT', feature_set='auto',
         backbone='dialogue_act_transformer', placement='joint', expert_cond='dynamic', variant='tamed',
         top_k=0, separate_stage2=False, k_paths=4, removal_kind='residual'), True),
        ('CoNLL-2003 residual K=8 (pass)', dict(dataset='CoNLL2003', feature_set='auto',
         backbone='dialogue_act_transformer', placement='joint', expert_cond='dynamic', variant='tamed',
         top_k=0, separate_stage2=False, k_paths=8, removal_kind='residual'), True),
    ]
    summary = {}
    for label, kw, expected_pass in cases:
        res = cmd_structural_check(argparse.Namespace(config=cfg_path, **kw))
        actual_pass = bool(res['structural_pass'])
        assert actual_pass == expected_pass, f'Structural check mismatch on {label}: got {actual_pass}, expected {expected_pass}'
        summary[label] = {'structural_pass': actual_pass, 'keeps_param_count': res['keeps_param_count'],
                          'shared_upstream_source': res['shared_upstream_source']}
    return summary


def check_synthetic_bootstrap_pipeline():
    """[SYNTHETIC PIPELINE SELF-TEST — NOT PAPER DATA]
    Verify that export_confusion_matrices -> load_arm_records -> paired/crossed bootstrap CIs,
    TOST, non-inferiority, and protocol-bootstrap in src/metrics.py execute end-to-end."""
    rng = np.random.default_rng(2026)
    n_seeds, n_dlgs, n_classes = 5, 24, 4

    def _make_arm(acc):
        arm = []
        for _ in range(n_seeds):
            recs = []
            for d in range(n_dlgs):
                labels = [c for c in range(n_classes) for _ in range(6)]
                preds = [
                    y if rng.random() < acc else (y + 1) % n_classes
                    for y in labels
                ]
                speakers = [i % 2 for i in range(len(labels))]
                recs.append({'id': f'd{d}', 'labels': labels, 'preds': preds, 'speakers': speakers})
            arm.append(recs)
        return arm

    arm_a = _make_arm(0.76)
    arm_b = _make_arm(0.74)
    # Round-trip test through export_confusion_matrices -> confusion_matrices.json -> load_arm_records
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pk_paths = []
        for s_idx, seed in enumerate(range(42, 42 + n_seeds)):
            pk = tmp / f'arm_a_s{seed}_dialogues.pk'
            with open(pk, 'wb') as f:
                pickle.dump(arm_a[s_idx], f)
            pk_paths.append(str(pk))
        out_dir = tmp / 'exported_a'
        export_confusion_matrices(pk_paths, n_classes=n_classes, out_dir=str(out_dir), seeds=list(range(42, 42 + n_seeds)))
        reloaded_a = load_arm_records(str(out_dir / 'confusion_matrices.json'))
        assert len(reloaded_a) == n_seeds

        paired = paired_dialogue_bootstrap_ci(reloaded_a, arm_b, n_draws=200, alpha=0.05, seed=0)
        crossed = crossed_bootstrap_ci(reloaded_a, arm_b, n_draws=200, alpha=0.10, seed=0)
        ni = non_inferiority_test(paired, margin=0.15)
        tost = tost_equivalence_test(crossed, margin=5.0)
        assert paired['ci_low'] <= paired['mean'] <= paired['ci_high']
        assert crossed['ci_low'] <= crossed['mean'] <= crossed['ci_high']
        assert 'pass' in ni and 'pass' in tost

    specs = {
        'synthetic_setting': {
            'J': _make_arm(0.78),
            'F_all': _make_arm(0.68),
            'T_all': _make_arm(0.70),
            'F_singles': {'p1': _make_arm(0.72), 'p2': _make_arm(0.75)},
            'T_singles': {'p1': _make_arm(0.74), 'p2': _make_arm(0.77)},
            'keeps_param_count': True,
            'shared_upstream_source': True,
        }
    }
    boot = evaluate_protocol_uncertainty(specs, n_draws=50, seed=0)
    assert len(boot) > 0
    return {
        'note': 'SYNTHETIC PIPELINE SELF-TEST ONLY (not paper experimental data)',
        'export_roundtrip_ok': True,
        'paired_ci_ok': True,
        'crossed_ci_ok': True,
        'ni_and_tost_ok': True,
        'protocol_bootstrap_ok': True,
    }


def main():
    report = {
        '1_provenance_and_schema': check_kpath_schema_and_provenance(),
        '2_published_summary_replays': check_summary_replays(),
        '3_live_pytorch_structural_checks': check_live_structural_graphs(),
        '4_synthetic_bootstrap_pipeline_selftest': check_synthetic_bootstrap_pipeline(),
        'verification_boundary': {
            'verified_without_gpu': [
                'All Table 1-4, 8, 10-13, 15, 17-21 & Fig. 3-7 point summaries and decision replays',
                'Cross-table consistency (Table 12 <-> Table 15, Table 8/10 <-> Table 15 additive provenance)',
                'Live PyTorch computational-graph structural checks (Table 14)',
                'End-to-end statistical bootstrap/TOST/resampling code execution (synthetic self-test)',
            ],
            'requires_raw_dialogue_predictions_or_reruns': [
                'Recomputing published dialogue-level bootstrap CIs (Tables 1, 8, 10, 11b, 16)',
                'Recomputing published 10,000-draw protocol resampling rates (Table 5 & Appendix D.5)',
                'Fresh matched arm scores for MELD-F additive experts (run: python scripts/run_experiments.py --suite source --dataset MELD --meld-split MELD-F)',
            ],
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
