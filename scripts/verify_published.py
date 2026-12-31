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
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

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
from scripts.train_pretrained_pubmed import (
    QWEN_LAYER_GROUPS,
    ROBERTA_PATHWAYS,
    QwenContextMaskClassifier,
    RoBERTaInputMaskClassifier,
    build_qwen_cut_causal_mask,
    format_roberta_window,
)
from src.diagnostics import inspect_structural_check
from src.metrics import (
    additive_gradient_implied_all,
    align_dialogue_records,
    check_calibration_protocol,
    crossed_bootstrap_ci,
    crossed_contrast_bootstrap_ci,
    entity_f1_from_windows,
    evaluate_band_sensitivity,
    evaluate_gray_zone_decision,
    evaluate_kpath_calibration,
    evaluate_protocol_uncertainty,
    evaluate_ranking_pairs,
    extract_kpath_differences,
    load_arm_records,
    non_inferiority_test,
    paired_contrast_bootstrap_ci,
    paired_dialogue_bootstrap_ci,
    tost_equivalence_test,
    wf1_from_counts,
)
from src.models import DialogueActTransformer, TAMEDModel

RES = REPO_ROOT / 'results'


def _load(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


def _approx(a, b, tol=1e-3):
    return abs(float(a) - float(b)) <= tol


def check_kpath_schema_and_provenance():
    """Verify Table 12 relative-difference schema, cross-table consistency, Table 9 correlation,
    Table 10 placebo/pooled entries, and MELD-F additive provenance."""
    kpath = _load('table10_kpath_summary.json')
    checks = _load('table11_check_28_settings.json')
    rq2 = _load('table7_rq2_summary.json')
    placements = _load('table1_table6_placements.json')

    # Verify Table 7 updated SDs & Table 8 updated j=i mask entries
    assert placements['table5_systems']['wavlm_clip']['TAMED']['IEMOCAP'] == [74.26, 0.15]
    assert placements['table5_systems']['sdt_cached_external']['PCGNet']['IEMOCAP'] == [70.12, 0.14]
    st_rows = placements['table1_and_table6_placements']['wavlm_clip_dynamic_same_turn_attention']
    assert st_rows[0]['nec_experts_whole'] == 0.29 and st_rows[0]['nec_experts_whole_ci95'] == [0.11, 0.47]
    assert st_rows[1]['nec_experts_whole'] == 0.47 and st_rows[1]['nec_experts_whole_ci95'] == [0.26, 0.68]

    # Verify Table 9 cross-corpus correlation r = 0.96
    t9 = placements['table9_interaction']
    assert len(t9['cross_corpus']) == 14 and len(t9['other_splits_and_visual']) == 5
    s5_vals = [row['iemocap_s5'] for row in t9['cross_corpus']]
    mp_vals = [row['meld_p'] for row in t9['cross_corpus']]
    r_val = float(np.corrcoef(s5_vals, mp_vals)[0, 1])
    assert _approx(r_val, 0.96, 0.005), f'Table 9 cross-corpus r mismatch: {r_val}'

    # Verify Table 10 pooled and placebo entries are present
    assert rq2['MELD-F+S5']['crossed_ci95_reported']['Rec_ab'] == [0.20, 0.07, 0.32]
    assert rq2['MELD-F_placebo_same']['Rec_ab'] == 0.19 and rq2['S5_placebo_same']['Rec_ab'] == 0.23
    assert rq2['MELD-F_placebo_half_2x']['Rec_ab_half'] == 0.15 and rq2['MELD-F_placebo_half_2x']['Rec_ab_2x'] == 0.22
    assert rq2['S5_placebo_half_2x']['Rec_ab_half'] == 0.18 and rq2['S5_placebo_half_2x']['Rec_ab_2x'] == 0.25

    # 1. Verify all 7 K>=4 settings have distinct independent J_intact matching Table 12 and direct Rel/Nec.
    assert len(kpath) == 7, f'Expected 7 K>=4 settings, got {len(kpath)}'
    j_intacts = [cfg['J_intact'] for cfg in kpath.values()]
    assert len(set(j_intacts)) == 7, f'Expected 7 distinct J_intact values, got {j_intacts}'
    for name, cfg in kpath.items():
        assert cfg.get('score_type') == 'relative_to_intact', f'{name}: missing score_type=relative_to_intact'
        for forbidden in ('J', 'F_singles', 'T_singles', 'F_all', 'T_all'):
            assert forbidden not in cfg, f'{name}: unexpected anchored absolute field {forbidden}'
        rel_s, nec_s, rec_s, rel_all, nec_all, rec_all = extract_kpath_differences(cfg)
        # Verify dual-schema equivalence using each model's true independent J_intact.
        anchor = float(cfg['J_intact'])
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

    # 3. Verify MELD-F (whole, additive) provenance: no unverified Rel_singles, matches Table 8 (-0.28) & Table 10 (0.42/0.44/0.41).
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
        'table9_cross_corpus_r': round(r_val, 2),
        'table10_placebo_and_pooled_present': True,
        'meld_additive_provenance_consistent': True,
    }


def check_summary_replays():
    """Verify exact numerical replay of Tables 3, 11a, 12, 15, 17, 18, 20, 21 and Figure 6."""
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

    # Appendix D.3 threshold/borderline-band sensitivity (4 accepted frozen models, 294 decisions)
    band = rec['table13_band_sensitivity']
    assert band['n_models'] == 4, f"Expected 4 accepted frozen models, got {band['n_models']}"
    assert band['total_decisions'] == 294
    assert band['plain_ablation_correct_pct'] == 61.9
    assert band['bands']['0.00']['control_correct_pct'] == 91.8
    assert band['bands']['0.02']['control_correct_pct'] == 99.0
    assert band['bands']['0.03']['control_correct_pct'] == 100.0
    assert band['bands']['0.05']['control_correct_pct'] == 100.0

    # Table 15a-b check suite: all 35 settings (22 accepted, 13 rejected; tolerance sweep 21/22/22/23)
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
    assert (len(per_set), n_acc, n_rej) == (35, 22, 13), f'Unexpected check counts: {(len(per_set), n_acc, n_rej)}'
    sweep = chk['table11a_check']['threshold_sweep']
    assert [sweep[t]['combined_accepted'] for t in ('0.06', '0.07', '0.08', '0.10')] == [21, 22, 22, 23]
    kge4_acc = chk['table11b_offset_sources']['buckets']['k_ge_4_accepted']
    assert kge4_acc['n_other_pathways'] == 17
    assert _approx(kge4_acc['offsets']['control']['mae'], 0.021, 0.001)
    assert _approx(kge4_acc['offsets']['control']['max_err'], 0.04, 0.001)
    k2_acc = chk['table11b_offset_sources']['buckets']['k_eq_2_accepted']
    assert k2_acc['n_other_pathways'] == 12
    assert _approx(k2_acc['offsets']['control']['mae'], 0.029, 0.001)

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
    # Table 3: 22 frozen pathways, locked on validation without priors (Full protocol: 75 runs, 5.28 h, 12/12, 0.014, 22, 21)
    designs_raw = _load('table12_table18_designs.json')
    kpath_raw = _load('table10_kpath_summary.json')
    frozen_models = ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6', 'S5_1utt_K4')
    t3_runs = t3_val = t3_test = t3_settled = t3_s_ok = 0
    t3_hrs, t3_errs = 0.0, []
    for m in frozen_models:
        v = designs_raw['validation_locked_26_pathways'][m]
        rel_v, nec_v = v['Rel_val'], v['Nec_val']
        nec_t = kpath_raw[m]['Nec_singles']
        eta_v = round(v['ctrl_Rel'] - v['ctrl_Nec'], 2)
        probe_v = max(rel_v, key=rel_v.get)
        acc_v = abs((rel_v[probe_v] - nec_v[probe_v]) - eta_v) <= 0.08 + 1e-9
        est_v = {k: rel_v[k] - eta_v for k in rel_v} if acc_v else nec_v
        tr_v = ({probe_v} | {k for k, c in est_v.items() if abs(c - 0.15) <= 0.05 + 1e-9}) if acc_v else set(rel_v)
        r_m = 5 * (len(tr_v) + 1)
        t3_runs += r_m
        t3_hrs += r_m * (designs_raw['table14_designs'][m]['full_hours'] / designs_raw['table14_designs'][m]['full_runs'])
        for k in rel_v:
            keep_pred = (nec_v[k] if k in tr_v else est_v[k]) >= 0.15 - 1e-9
            t3_val += int(keep_pred == (nec_v[k] >= 0.15 - 1e-9))
            t3_test += int(keep_pred == (nec_t[k] >= 0.15 - 1e-9))
            if k not in tr_v:
                t3_settled += 1
                t3_s_ok += int(keep_pred == (nec_v[k] >= 0.15 - 1e-9))
                t3_errs.append(abs(est_v[k] - nec_v[k]))
    assert (t3_runs, round(t3_hrs, 2), t3_s_ok, t3_settled, round(float(np.mean(t3_errs)), 3), t3_val, t3_test) == (
        75, 5.28, 12, 12, 0.014, 22, 21
    ), f'Table 3 replay mismatch'

    # Table 3 & Appendix D.3 mean-recovery baselines (split 0.025, global 0.054, even 3-each 0.033 max 0.09)
    t3_budgets = {}
    for m in frozen_models:
        v = designs_raw['validation_locked_26_pathways'][m]
        rel_v, nec_v = v['Rel_val'], v['Nec_val']
        eta_v = round(v['ctrl_Rel'] - v['ctrl_Nec'], 2)
        p_v = max(rel_v, key=rel_v.get)
        if abs((rel_v[p_v] - nec_v[p_v]) - eta_v) <= 0.08 + 1e-9:
            tr_v = {p_v} | {k for k, r in rel_v.items() if abs((r - eta_v) - 0.15) <= 0.05 + 1e-9}
        else:
            tr_v = set(rel_v)
        t3_budgets[m] = len(tr_v) + 1
    all_v_frz = sorted((designs_raw['validation_locked_26_pathways'][m]['Rel_val'][k], m, k)
                       for m in frozen_models for k in designs_raw['validation_locked_26_pathways'][m]['Rel_val'])
    t3_glob = {(m, k) for _, m, k in all_v_frz[:15]}
    t3_split, t3_left = set(), 0
    for m in frozen_models:
        rel_v = designs_raw['validation_locked_26_pathways'][m]['Rel_val']
        b = min(t3_budgets[m], len(rel_v))
        t3_left += t3_budgets[m] - b
        t3_split.update((m, k) for k in sorted(rel_v, key=rel_v.get)[:b])
    t3_rem = sorted((designs_raw['validation_locked_26_pathways'][m]['Rel_val'][k], m, k)
                    for m in frozen_models for k in designs_raw['validation_locked_26_pathways'][m]['Rel_val']
                    if (m, k) not in t3_split)
    t3_split.update((m, k) for _, m, k in t3_rem[:t3_left])
    t3_even = {(m, k) for m in frozen_models
               for k in sorted(designs_raw['validation_locked_26_pathways'][m]['Rel_val'],
                               key=designs_raw['validation_locked_26_pathways'][m]['Rel_val'].get)[:3]}

    def _eval_t3_mr(chosen):
        v_ok = t_ok = s_ok = s_n = 0
        errs = []
        for m in frozen_models:
            v = designs_raw['validation_locked_26_pathways'][m]
            rel_v, nec_v, nec_t = v['Rel_val'], v['Nec_val'], kpath_raw[m]['Nec_singles']
            tr = {k for k in rel_v if (m, k) in chosen}
            off = float(np.mean([rel_v[k] - nec_v[k] for k in tr])) if tr else 0.0
            for k in rel_v:
                est = nec_v[k] if k in tr else rel_v[k] - off
                v_ok += int((est >= 0.15 - 1e-9) == (nec_v[k] >= 0.15 - 1e-9))
                t_ok += int((est >= 0.15 - 1e-9) == (nec_t[k] >= 0.15 - 1e-9))
                if k not in tr:
                    s_n += 1
                    s_ok += int((est >= 0.15 - 1e-9) == (nec_v[k] >= 0.15 - 1e-9))
                    errs.append(abs(est - nec_v[k]))
        return s_ok, s_n, round(float(np.mean(errs)), 3), round(max(errs), 2), v_ok, t_ok

    assert _eval_t3_mr(t3_split) == (7, 7, 0.025, 0.06, 22, 21), 'Table 3 split+mean_rec mismatch'
    assert _eval_t3_mr(t3_glob)[2] == 0.054, 'Table 3 global+mean_rec error mismatch'
    assert (_eval_t3_mr(t3_even)[2], _eval_t3_mr(t3_even)[3], _eval_t3_mr(t3_even)[4]) == (0.033, 0.09, 22)

    # Table 17: Least damage first (global vs split by model, raw & + mean recovery) on frozen test + val-locked
    all_frz_t = sorted((kpath_raw[m]['Rel_singles'][k], m, k) for m in frozen_models for k in kpath_raw[m]['Rel_singles'])
    glob_tr = {(m, k) for _, m, k in all_frz_t[:14]}
    glob_max = max(abs(kpath_raw[m]['Rel_singles'][k] - kpath_raw[m]['Nec_singles'][k])
                   for m in frozen_models for k in kpath_raw[m]['Rel_singles'] if (m, k) not in glob_tr)
    assert _approx(glob_max, 0.40, 1e-6), f'Table 17 global least-damage max error mismatch: {glob_max}'
    glob_mr_wrong, glob_mr_max = 0, 0.0
    for m in frozen_models:
        rel_t, nec_t = kpath_raw[m]['Rel_singles'], kpath_raw[m]['Nec_singles']
        tr = {k for k in rel_t if (m, k) in glob_tr}
        off = float(np.mean([rel_t[k] - nec_t[k] for k in tr])) if tr else 0.0
        for k in set(rel_t) - tr:
            glob_mr_wrong += int(((rel_t[k] - off) >= 0.15 - 1e-9) != (nec_t[k] >= 0.15 - 1e-9))
            glob_mr_max = max(glob_mr_max, abs((rel_t[k] - off) - nec_t[k]))
    assert (glob_mr_wrong, round(glob_mr_max, 2)) == (1, 0.34), 'Table 17 global+mean_rec mismatch'
    split_mr_wrong, split_mr_max = 0, 0.0
    for m in frozen_models:
        rel_t, nec_t = kpath_raw[m]['Rel_singles'], kpath_raw[m]['Nec_singles']
        eta_t = round(kpath_raw[m]['Rel_all'] - kpath_raw[m]['Nec_all'], 2)
        prior_t = kpath_raw[m]['reference_offset']
        p_t = max(rel_t, key=rel_t.get)
        pass_p = abs((rel_t[p_t] - nec_t[p_t]) - prior_t) <= 0.08 + 1e-9
        acc_t = pass_p and abs((rel_t[p_t] - nec_t[p_t]) - eta_t) <= 0.08 + 1e-9
        b_t = (len({p_t} | {k for k, r in rel_t.items() if abs((r - eta_t) - 0.15) <= 0.05 + 1e-9}) + 1) if acc_t else min(len(rel_t) + int(pass_p), len(rel_t))
        tr = set(sorted(rel_t, key=rel_t.get)[:b_t])
        off = float(np.mean([rel_t[k] - nec_t[k] for k in tr])) if tr else 0.0
        for k in set(rel_t) - tr:
            split_mr_wrong += int(((rel_t[k] - off) >= 0.15 - 1e-9) != (nec_t[k] >= 0.15 - 1e-9))
            split_mr_max = max(split_mr_max, abs((rel_t[k] - off) - nec_t[k]))
    assert split_mr_wrong == 0 and _approx(split_mr_max, 0.045, 1e-6), f'Table 17 split+mean_rec mismatch: {(split_mr_wrong, split_mr_max)}'
    # Table 17 validation-locked split + mean recovery = 30/30 val, 28/30 test
    val_mr_v = val_mr_t = 0
    for m, v in designs_raw['validation_locked_26_pathways'].items():
        rel_v, nec_v, nec_t = v['Rel_val'], v['Nec_val'], kpath_raw[m]['Nec_singles']
        eta_v, prior_v = round(v['ctrl_Rel'] - v['ctrl_Nec'], 2), v['reference_offset']
        p_v = max(rel_v, key=rel_v.get)
        pass_p = abs((rel_v[p_v] - nec_v[p_v]) - prior_v) <= 0.08 + 1e-9
        acc_v = pass_p and abs((rel_v[p_v] - nec_v[p_v]) - eta_v) <= 0.08 + 1e-9
        b_v = (len({p_v} | {k for k, r in rel_v.items() if abs((r - eta_v) - 0.15) <= 0.05 + 1e-9}) + 1) if acc_v else min(len(rel_v) + int(pass_p), len(rel_v))
        tr = set(sorted(rel_v, key=rel_v.get)[:b_v])
        off = float(np.mean([rel_v[k] - nec_v[k] for k in tr])) if tr else 0.0
        for k in rel_v:
            est = nec_v[k] if k in tr else rel_v[k] - off
            val_mr_v += int((est >= 0.15 - 1e-9) == (nec_v[k] >= 0.15 - 1e-9))
            val_mr_t += int((est >= 0.15 - 1e-9) == (nec_t[k] >= 0.15 - 1e-9))
    assert (val_mr_v, val_mr_t) == (30, 28), f'Table 17 val split+mean_rec mismatch: {(val_mr_v, val_mr_t)}'

    # Appendix D.3 validation-split 294-decision band sensitivity
    val_band = des['table13_band_sensitivity_validation']
    assert val_band['total_decisions'] == 294 and val_band['plain_ablation_correct_pct'] == 56.5
    assert val_band['bands']['0.00']['control_correct'] == 272 and val_band['bands']['0.00']['control_correct_pct'] == 92.5
    assert val_band['bands']['0.00']['fixed_correct_pct'] == 76.2
    assert val_band['bands']['0.03']['control_correct'] == 292 and val_band['bands']['0.03']['control_correct_pct'] == 99.3
    assert val_band['bands']['0.05']['control_correct'] == 294 and val_band['bands']['0.05']['control_correct_pct'] == 100.0
    assert val_band['bands']['0.05']['fixed_correct_pct'] == 92.5

    # Table 21 false keep / false drop split (12/4, 8/1, 4/0, 1/0) & 8 accepted models settled test (27/27; 0/14 keep, 0/13 drop)
    ot_map = {k: (designs_raw[k]['Rel_singles'], designs_raw[k]['Nec_singles'],
                  round(designs_raw[k]['Rel_all'] - designs_raw[k]['Nec_all'], 2))
              for k in ('table16_dialogue_acts', 'table17_pubmed_rct', 'table19_conll2003_ner_k8')}
    stress_models = [((kpath_raw[m]['Rel_singles'], kpath_raw[m]['Nec_singles'],
                       round(kpath_raw[m]['Rel_all'] - kpath_raw[m]['Nec_all'], 2)),
                      designs_raw['table14_designs'][m]['protocol_drop'])
                     for m in frozen_models[:4]] + [
        (ot_map[k], designs_raw[k]['protocol_drop']) for k in ('table16_dialogue_acts', 'table17_pubmed_rct', 'table19_conll2003_ner_k8')
    ]
    fk_c, fd_c = [0] * 4, [0] * 4
    for (rel_s, _, eta_s), drop_s in stress_models:
        p_s = max(rel_s, key=rel_s.get)
        rem_s = set(rel_s) - {p_s}
        corr_s = {k: round(rel_s[k] - eta_s, 2) for k in rem_s}
        cal_s = sorted([k for k in rel_s if k in rem_s and k not in drop_s.split('+') and abs(corr_s[k] - 0.15) > 0.05 + 1e-9],
                       key=lambda k: abs(corr_s[k] - 0.15))
        for pr in range(4):
            for k in cal_s[pr:]:
                pk = corr_s[k] >= 0.15 - 1e-9
                for sh in (-0.15, 0.15):
                    tk = (corr_s[k] + sh) >= 0.15 - 1e-9
                    fk_c[pr] += int(pk and not tk)
                    fd_c[pr] += int((not pk) and tk)
    assert list(zip(fk_c, fd_c)) == [(12, 4), (8, 1), (4, 0), (1, 0)], f'Table 21 false keep/drop mismatch: {list(zip(fk_c, fd_c))}'

    # Appendix D.5: two-least-damaging mean-recovery baseline (8 accepted K>=4 & 5 non-shared K=4) + 27 settled test labels
    qwen_d = designs_raw['table23_additional_checks']['decoder_only_qwen25_1_5b_pubmed_rct']
    acc8_models = {m: (kpath_raw[m]['Rel_singles'], kpath_raw[m]['Nec_singles'],
                       round(kpath_raw[m]['Rel_all'] - kpath_raw[m]['Nec_all'], 2)) for m in frozen_models[:4]}
    acc8_models.update(ot_map)
    acc8_models['Qwen2.5-1.5B'] = ({k: v['Rel'] for k, v in qwen_d['groups'].items()},
                                   {k: v['Nec'] for k, v in qwen_d['groups'].items()}, qwen_d['eta'])
    s_need = s_disp = s_fk = s_fd = 0
    two_l_acc, ctrl_acc = [], []
    for rel_s, nec_s, eta_s in acc8_models.values():
        p_s = max(rel_s, key=rel_s.get)
        ks = sorted(rel_s, key=rel_s.get)
        off2 = float(np.mean([rel_s[k] - nec_s[k] for k in ks[:2]]))
        two_l_acc.extend(abs((rel_s[k] - off2) - nec_s[k]) for k in ks[2:])
        ctrl_acc.extend(abs((rel_s[k] - eta_s) - nec_s[k]) for k in rel_s if k != p_s)
        for k in rel_s:
            if k != p_s and abs(round(rel_s[k] - eta_s, 2) - 0.15) > 0.05 + 1e-9:
                pk, tk = (round(rel_s[k] - eta_s, 2) >= 0.15 - 1e-9), (nec_s[k] >= 0.15 - 1e-9)
                if tk:
                    s_need += 1; s_fd += int(not pk)
                else:
                    s_disp += 1; s_fk += int(pk)
    assert (s_need, s_disp, s_fk, s_fd) == (13, 14, 0, 0)
    assert (round(float(np.mean(two_l_acc)), 3), round(max(two_l_acc), 2)) == (0.031, 0.07)
    assert (round(float(np.mean(ctrl_acc)), 3), round(max(ctrl_acc), 2)) == (0.021, 0.04)
    unfr_raw = designs_raw['table12_layerwise_unfreezing_meld_k4']
    ns5_models = [
        (kpath_raw['S5_1utt_K4']['Rel_singles'], kpath_raw['S5_1utt_K4']['Nec_singles']),
        (kpath_raw['MELD-F_unfrozen_K4']['Rel_singles'], kpath_raw['MELD-F_unfrozen_K4']['Nec_singles']),
        (kpath_raw['S5_unfrozen_K4']['Rel_singles'], kpath_raw['S5_unfrozen_K4']['Nec_singles']),
        (dict(zip(('r', 'e', 'f', 'v'), unfr_raw['top_4']['Rel'])), dict(zip(('r', 'e', 'f', 'v'), unfr_raw['top_4']['Nec']))),
        (dict(zip(('r', 'e', 'f', 'v'), unfr_raw['top_8']['Rel'])), dict(zip(('r', 'e', 'f', 'v'), unfr_raw['top_8']['Nec']))),
    ]
    ns5_signed, ns5_diffs = [], []
    for rel_s, nec_s in ns5_models:
        ks = sorted(rel_s, key=rel_s.get)
        r0, r1 = rel_s[ks[0]] - nec_s[ks[0]], rel_s[ks[1]] - nec_s[ks[1]]
        ns5_diffs.append(round(abs(r0 - r1), 2))
        off2 = 0.5 * (r0 + r1)
        ns5_signed.extend((rel_s[k] - off2) - nec_s[k] for k in ks[2:])
    assert len(ns5_signed) == 10 and all(x > 0 for x in ns5_signed)
    assert (round(float(np.mean(ns5_signed)), 3), round(max(ns5_signed), 2)) == (0.095, 0.12)
    assert ns5_diffs[0] == 0.11 and max(ns5_diffs[1:]) <= 0.06 and min(ns5_diffs[1:]) >= 0.01

    # Table 19 & Appendix A.4: joint-pair MAE (0.023, max 0.05) and additive-gradient implied values (-0.29, -0.54)
    assert _approx(des['table15_k4_pair_mae'], 0.023, 0.001)
    for m_name, expected_imp in (('MELD-F_K4', -0.29), ('S5_K4', -0.54)):
        rel_s, nec_s, _, _, _, _ = extract_kpath_differences(kpath_raw[m_name])
        pair_recs = [v['Rel'] - v['Nec'] for v in designs_raw['table15_joint_removals'][m_name].values()]
        single_recs = [rel_s[k] - nec_s[k] for k in rel_s]
        imp = additive_gradient_implied_all(single_recs, pair_recs)['implied_all']
        assert _approx(imp, expected_imp, 1e-6), f'Appendix A.4 implied_all mismatch on {m_name}: {imp}'

    # Table 22: 21-threshold sweep on validation-locked 22 frozen pathways (incl. split & global mean recovery)
    t22_runs, t22_prot_ok, t22_least_diff, t22_glob_diff = [], 0, 0, 0
    t22_split_mr_maes, t22_glob_mr_maes = [], []
    for ti in range(5, 26):
        tau_i = ti / 100.0
        r_tot, budgets = 0, {}
        for m in frozen_models:
            v = designs_raw['validation_locked_26_pathways'][m]
            rel_v, nec_v = v['Rel_val'], v['Nec_val']
            eta_v = round(v['ctrl_Rel'] - v['ctrl_Nec'], 2)
            probe_v = max(rel_v, key=rel_v.get)
            acc_v = abs((rel_v[probe_v] - nec_v[probe_v]) - eta_v) <= 0.08 + 1e-9
            est_v = {k: rel_v[k] - eta_v for k in rel_v} if acc_v else nec_v
            tr_v = ({probe_v} | {k for k, c in est_v.items() if abs(c - tau_i) <= 0.05 + 1e-9}) if acc_v else set(rel_v)
            budgets[m] = len(tr_v) + 1
            r_tot += 5 * budgets[m]
            t22_prot_ok += sum((((nec_v[k] if k in tr_v else est_v[k]) >= tau_i - 1e-9) == (nec_v[k] >= tau_i - 1e-9))
                               for k in rel_v)
        chosen, leftover = set(), 0
        for m in frozen_models:
            rel_v = designs_raw['validation_locked_26_pathways'][m]['Rel_val']
            b = min(budgets[m], len(rel_v))
            leftover += budgets[m] - b
            chosen.update((m, k) for k in sorted(rel_v, key=rel_v.get)[:b])
        rem = sorted((designs_raw['validation_locked_26_pathways'][m]['Rel_val'][k], m, k)
                     for m in frozen_models for k in designs_raw['validation_locked_26_pathways'][m]['Rel_val']
                     if (m, k) not in chosen)
        chosen.update((m, k) for _, m, k in rem[:leftover])
        all_t22 = sorted((designs_raw['validation_locked_26_pathways'][m]['Rel_val'][k], m, k)
                         for m in frozen_models for k in designs_raw['validation_locked_26_pathways'][m]['Rel_val'])
        chosen_g = {(m, k) for _, m, k in all_t22[:sum(budgets.values())]}
        es_mr, eg_mr = [], []
        for m in frozen_models:
            v = designs_raw['validation_locked_26_pathways'][m]
            rel_v, nec_v = v['Rel_val'], v['Nec_val']
            trs = {k for k in rel_v if (m, k) in chosen}
            trg = {k for k in rel_v if (m, k) in chosen_g}
            offs = float(np.mean([rel_v[k] - nec_v[k] for k in trs])) if trs else 0.0
            offg = float(np.mean([rel_v[k] - nec_v[k] for k in trg])) if trg else 0.0
            for k in rel_v:
                pred_l = (nec_v[k] if k in trs else rel_v[k]) >= tau_i - 1e-9
                pred_lg = (nec_v[k] if k in trg else rel_v[k] - offg) >= tau_i - 1e-9
                t22_least_diff += int(pred_l != (nec_v[k] >= tau_i - 1e-9))
                t22_glob_diff += int(pred_lg != (nec_v[k] >= tau_i - 1e-9))
                if k not in trs:
                    es_mr.append(abs((rel_v[k] - offs) - nec_v[k]))
                if k not in trg:
                    eg_mr.append(abs((rel_v[k] - offg) - nec_v[k]))
        t22_split_mr_maes.append(float(np.mean(es_mr)))
        t22_glob_mr_maes.append(float(np.mean(eg_mr)))
        t22_runs.append(r_tot)
    assert t22_prot_ok == 22 * 21 and t22_least_diff == 2 and t22_glob_diff == 3
    assert [t22_runs[i] for i in (0, 5, 10, 15, 20)] == [95, 100, 75, 85, 95]
    assert _approx(float(np.mean(t22_runs)), 91.4, 0.1)
    assert (round(min(t22_split_mr_maes), 3), round(max(t22_split_mr_maes), 3)) == (0.022, 0.040)
    assert (round(min(t22_glob_mr_maes), 3), round(max(t22_glob_mr_maes), 3)) == (0.037, 0.072)

    # Proposition 2(iii): max excess recovery over probe across 28 structurally valid settings = 0.03 (above zero in 8)
    checks_raw = _load('table11_check_28_settings.json')
    excesses = []
    for c in checks_raw:
        if c.get('summary_only') or not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        rel_c, rec_c = c.get('Rel_singles', {}), c['Rec_singles']
        p_c = c.get('probe_key') or max(rel_c, key=rel_c.get)
        excesses.append(max(round(rec_c[k] - rec_c[p_c], 2) for k in rec_c if k != p_c))
    assert (len(excesses), round(max(excesses), 2), sum(x > 0 for x in excesses)) == (28, 0.03, 8)

    assert des['table16_dialogue_acts']['design']['matches_published_designs']
    assert des['table16_dialogue_acts']['design']['matches_published_runs']
    assert des['table19_conll2003_ner_k8']['design']['matches_published_runs']

    return {
        'table3_frozen_no_priors': {'runs': t3_runs, 'gpu_h': round(t3_hrs, 2), 'settled': f'{t3_s_ok}/{t3_settled}',
                                    'cost_err': round(float(np.mean(t3_errs)), 3), 'agree_val': f'{t3_val}/22', 'agree_test': f'{t3_test}/22'},
        'table11a_control_mae': round(all_bias['shared']['mae'], 3),
        'table12_ranking_pairs_accepted': '33/33',
        'fig6_four_path_n': fp_row['n'],
        'app_d3_band_294_decisions': {
            'test': {k: v['control_correct_pct'] for k, v in band['bands'].items()},
            'validation': {k: v['control_correct_pct'] for k, v in val_band['bands'].items()},
        },
        'table15a_check_35_settings': {'accepted': n_acc, 'rejected': n_rej,
                                       'sweep_06_07_08_10': [sweep[t]['combined_accepted'] for t in ('0.06', '0.07', '0.08', '0.10')]},
        'table15b_kge4_control_mae_max': [
            round(kge4_acc['offsets']['control']['mae'], 3),
            round(kge4_acc['offsets']['control']['max_err'], 2),
        ],
        'validation_locked_table17_full_protocol': {'agree_val': '30/30', 'agree_test': '28/30', 'runs': tot_runs,
                                                    'least_global_max_err': round(glob_max, 2),
                                                    'least_global_mr_max_err': round(glob_mr_max, 2),
                                                    'least_split_mr_val_test': f'{val_mr_v}/{val_mr_t}'},
        'table18_all_7_designs_match': True,
        'table19_k4_pair_mae_and_a4_implied': {'pair_mae': round(des['table15_k4_pair_mae'], 3), 'MELD-F': -0.29, 'S5': -0.54},
        'table21_false_keep_drop_0_to_3': [f'{fk}/{fd}' for fk, fd in zip(fk_c, fd_c)],
        'two_least_damaging_baseline': {'accepted_8_mean_max': [0.031, 0.07], 'non_shared_5_mean_max': [0.095, 0.12]},
        'table22_21_thresholds': {'runs_05_10_15_20_25': [95, 100, 75, 85, 95], 'mean_runs': round(float(np.mean(t22_runs)), 1),
                                  'prot_agree': '462/462', 'least_split_diff': '2/462', 'least_global_diff': '3/462',
                                  'split_mr_mae': [0.022, 0.040], 'global_mr_mae': [0.037, 0.072]},
        'prop2_iii_excess_over_probe': {'n_settings': len(excesses), 'nu': 0.03, 'n_above_zero': 8},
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
        ('PubMed RCT skip connections K=4 (pass)', dict(dataset='PubMedRCT', feature_set='auto',
         backbone='dialogue_act_transformer', placement='joint', expert_cond='dynamic', variant='tamed',
         top_k=0, separate_stage2=False, k_paths=4, removal_kind='skip'), True),
        ('PubMed RCT attention heads K=4 (fail: parameters)', dict(dataset='PubMedRCT', feature_set='auto',
         backbone='dialogue_act_transformer', placement='joint', expert_cond='dynamic', variant='tamed',
         top_k=0, separate_stage2=False, k_paths=4, removal_kind='head'), False),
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

    # Also verify Table 14 input-masking (RoBERTa-Large) and decoder-only layer-group cutting (Qwen2.5-1.5B)
    # via lightweight local mock backbones (zero network access).
    class _MockRoBERTa(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = argparse.Namespace(hidden_size=16)
            self.encoder = argparse.Namespace(layer=torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)]))

    class _MockQwen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = argparse.Namespace(hidden_size=16)
            self.layers = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(28)])

    mock_rob = _MockRoBERTa()
    rob_intact = RoBERTaInputMaskClassifier(top_layers=2, encoder=mock_rob)
    rob_retrained = {k: RoBERTaInputMaskClassifier(top_layers=2, encoder=mock_rob) for k in (*ROBERTA_PATHWAYS, 'all')}
    rob_res = inspect_structural_check(rob_intact, retrained_models=rob_retrained, removal_kind='roberta-input-mask')
    assert rob_res['structural_pass']
    summary['RoBERTa-Large input masks K=4 (pass)'] = {
        'structural_pass': rob_res['structural_pass'],
        'keeps_param_count': rob_res['keeps_param_count'],
        'shared_upstream_source': rob_res['shared_upstream_source'],
    }

    mock_qwen = _MockQwen()
    qwen_intact = QwenContextMaskClassifier(top_layers=2, backbone=mock_qwen)
    qwen_retrained = {k: QwenContextMaskClassifier(top_layers=2, cut_groups=(k,), backbone=mock_qwen) for k in QWEN_LAYER_GROUPS}
    qwen_retrained['all'] = QwenContextMaskClassifier(top_layers=2, cut_groups=tuple(QWEN_LAYER_GROUPS), backbone=mock_qwen)
    qwen_res = inspect_structural_check(qwen_intact, retrained_models=qwen_retrained, removal_kind='qwen-layer-groups')
    assert qwen_res['structural_pass']
    summary['Qwen2.5-1.5B layer-group masks K=4 (pass)'] = {
        'structural_pass': qwen_res['structural_pass'],
        'keeps_param_count': qwen_res['keeps_param_count'],
        'shared_upstream_source': qwen_res['shared_upstream_source'],
    }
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

    # Per-seed validation split regression test (IEMOCAP 108/12 per seed, Appendix B.1):
    # seeds 42..46 each draw 12 of 120 dialogues (0 common across all 5 seeds, union = 52).
    all_120 = [f'Ses0{1 + i // 30}_{i:03d}' for i in range(120)]
    val_ids_by_seed = []
    for s in range(42, 47):
        idx = sorted(range(len(all_120)), key=lambda i: all_120[i])
        np.random.RandomState(s).shuffle(idx)
        val_ids_by_seed.append([all_120[i] for i in idx[:12]])
    assert len(set(val_ids_by_seed[0]) & set(val_ids_by_seed[1])) == 1
    assert len(set.intersection(*map(set, val_ids_by_seed))) == 0
    assert len(set.union(*map(set, val_ids_by_seed))) == 52

    def _make_per_seed_arm(acc):
        arm = []
        for s_ids in val_ids_by_seed:
            recs = []
            for did in s_ids:
                labels = [c for c in range(n_classes) for _ in range(5)]
                preds = [y if rng.random() < acc else (y + 1) % n_classes for y in labels]
                recs.append({'id': did, 'labels': labels, 'preds': preds, 'speakers': [i % 2 for i in range(len(labels))]})
            arm.append(recs)
        return arm

    ps_arms = {
        'J': _make_per_seed_arm(0.80),
        'F_k': _make_per_seed_arm(0.73),
        'T_all': _make_per_seed_arm(0.72),
        'F_all': _make_per_seed_arm(0.68),
    }
    w_cal = {'J': 1.0, 'F_k': -1.0, 'T_all': -1.0, 'F_all': 1.0}
    ps_paired = paired_contrast_bootstrap_ci(ps_arms, w_cal, n_draws=200, alpha=0.05, seed=0)
    ps_crossed = crossed_contrast_bootstrap_ci(ps_arms, w_cal, n_draws=200, alpha=0.05, seed=0)
    expected_ps_mean = float(np.mean([
        sum(
            w * wf1_from_counts(
                [y for r in ps_arms[a][s] for y in r['labels']],
                [p for r in ps_arms[a][s] for p in r['preds']],
            )
            for a, w in w_cal.items()
        )
        for s in range(n_seeds)
    ]))
    assert _approx(ps_paired['mean'], expected_ps_mean, 1e-9)
    assert _approx(ps_crossed['mean'], expected_ps_mean, 1e-9)
    assert ps_paired['se'] > 0.0 and ps_paired['ci_low'] <= ps_paired['mean'] <= ps_paired['ci_high']
    # Within-seed arm ID mismatch must still fail loudly.
    bad_arms = {**ps_arms, 'F_k': [list(s) for s in ps_arms['F_k']]}
    bad_arms['F_k'][2] = [{**bad_arms['F_k'][2][0], 'id': 'MISMATCH_ID'}, *bad_arms['F_k'][2][1:]]
    try:
        align_dialogue_records(bad_arms)
        raise AssertionError('Expected ValueError for within-seed dialogue ID mismatch')
    except ValueError:
        pass

    # CoNLL-2003 sentence-level entity F1 bootstrap regression test (Table 20):
    # includes multi-window sentences with a BIO entity span crossing the 128-token boundary.
    bio_tags = ['O', 'B-PER', 'I-PER', 'B-ORG', 'I-ORG', 'B-LOC', 'I-LOC', 'B-MISC', 'I-MISC']

    def _make_ner_arm(drop_boundary_prob, drop_entity_prob):
        arm = []
        for _ in range(n_seeds):
            recs = []
            for sid in range(18):
                # Multi-window sentence on even sid: B-PER at end of window 0, I-PER at start of window 1.
                if sid % 2 == 0:
                    g0 = [0, 1, 2, 0, 3, 4, 0, 1]
                    g1 = [2, 0, 5, 0, 7, 8, 0]
                    p0 = list(g0)
                    p1 = list(g1)
                    if rng.random() < drop_boundary_prob:
                        p1[0] = 0  # break I-PER continuation across the window boundary
                    if rng.random() < drop_entity_prob:
                        p0[4] = 0  # drop B-ORG
                    recs.append({'id': (f'sent_{sid}', 0), 'labels': g0, 'preds': p0})
                    recs.append({'id': (f'sent_{sid}', 128), 'labels': g1, 'preds': p1})
                else:
                    g0 = [0, 5, 6, 0, 1, 0, 3, 4, 0]
                    p0 = list(g0)
                    if rng.random() < drop_entity_prob:
                        p0[1] = 0
                    recs.append({'id': (f'sent_{sid}', 0), 'labels': g0, 'preds': p0})
            arm.append(recs)
        return arm

    ner_arms = {
        'J': _make_ner_arm(0.05, 0.05),
        'F_k': _make_ner_arm(0.45, 0.35),
        'T_all': _make_ner_arm(0.30, 0.25),
        'F_all': _make_ner_arm(0.65, 0.55),
    }
    ner_ef1 = paired_contrast_bootstrap_ci(
        ner_arms, w_cal, n_draws=200, alpha=0.05, seed=0, metric='entity_f1', label_names=bio_tags
    )
    ner_ef1_crossed = crossed_contrast_bootstrap_ci(
        ner_arms, w_cal, n_draws=200, alpha=0.05, seed=0, metric='entity_f1', label_names=bio_tags
    )
    ner_wf1 = paired_contrast_bootstrap_ci(ner_arms, w_cal, n_draws=200, alpha=0.05, seed=0, metric='wf1')
    expected_ef1_mean = float(np.mean([
        sum(w * entity_f1_from_windows(ner_arms[a][s], bio_tags) for a, w in w_cal.items())
        for s in range(n_seeds)
    ]))
    assert _approx(ner_ef1['mean'], expected_ef1_mean, 1e-9)
    assert _approx(ner_ef1_crossed['mean'], expected_ef1_mean, 1e-9)
    assert ner_ef1['se'] > 0.0 and ner_ef1['ci_low'] <= ner_ef1['mean'] <= ner_ef1['ci_high']
    assert abs(ner_ef1['mean'] - ner_wf1['mean']) > 0.5, 'Expected entity_f1 and token wf1 contrasts to differ'
    ner_boot = evaluate_protocol_uncertainty(
        {'conll_synth': {
            'J': ner_arms['J'], 'F_all': ner_arms['F_all'], 'T_all': ner_arms['T_all'],
            'F_singles': {'layer_1': ner_arms['F_k'], 'layer_2': _make_ner_arm(0.20, 0.15)},
            'T_singles': {'layer_1': _make_ner_arm(0.25, 0.20), 'layer_2': _make_ner_arm(0.15, 0.10)},
            'keeps_param_count': True, 'shared_upstream_source': True,
            'metric': 'entity_f1', 'label_names': bio_tags,
        }},
        n_draws=40, seed=0,
    )
    assert len(ner_boot) > 0

    return {
        'note': 'SYNTHETIC PIPELINE SELF-TEST ONLY (not paper experimental data)',
        'export_roundtrip_ok': True,
        'paired_ci_ok': True,
        'crossed_ci_ok': True,
        'ni_and_tost_ok': True,
        'protocol_bootstrap_ok': True,
        'per_seed_validation_split_bootstrap_ok': True,
        'conll_entity_f1_bootstrap_ok': True,
    }


def check_paper_extensions_and_models():
    """Verify paper extensions added in final main.pdf:
      - Table 4 Qwen2.5-1.5B & RoBERTa-Large summary + mask builders
      - Table 16 MELD-F & M3ED 15-seed 90% CIs
      - Appendix A.4 training cross-entropy additive-gradient identity, placebo_scale, pathway_dropout
      - Algorithm 1 adaptive band w_k = max(0.05, s_hat_k) and Step 4 gray-zone 5->15s helper
      - Live forward/ablation passes on DialogueActTransformer (skip & head) and TAMEDModel (placebo & dropout)
    """
    designs = _load('table12_table18_designs.json')
    checks = designs['table23_additional_checks']

    # 1. Table 16: all 6 rows (5s and 15s for MELD-F, S5, M3ED) in both crossed and seed-only scopes
    for scope_key in ('k4_corrected_cost_error_90ci_5seeds', 'k4_corrected_cost_error_90ci_seed_only'):
        block = checks[scope_key]
        for model_key in ('MELD-F', 'S5', 'M3ED', 'S5_15seeds', 'MELD-F_15seeds', 'M3ED_15seeds'):
            assert model_key in block, f'Missing {model_key} in {scope_key}'

    # 2. Table 4 Qwen2.5-1.5B & Appendix A.4 training cross-entropy additive-gradient identity
    qwen = checks['decoder_only_qwen25_1_5b_pubmed_rct']
    assert qwen['model'] == 'Qwen2.5-1.5B' and qwen['probe_gap'] == 0.04
    assert (qwen['full_runs'], qwen['protocol_runs']) == (25, 20)
    ce = checks['appendix_a4_training_cross_entropy_k4_nats']
    assert _approx(ce['MELD-F']['pair_sum'] - 2 * ce['MELD-F']['single_sum'], ce['MELD-F']['implied_all'], 1e-6)
    assert _approx(ce['S5']['pair_sum'] - 2 * ce['S5']['single_sum'], ce['S5']['implied_all'], 1e-6)
    ag_test = additive_gradient_implied_all([0.02, 0.02, 0.02, 0.018], [0.02, 0.02, 0.02, 0.02, 0.02, 0.023])
    assert _approx(ag_test['implied_all'], -0.033, 1e-6)

    # 3. Algorithm 1 adaptive band w_k = max(0.05, s_hat_k) & gray-zone 5->15s decision
    plan_fixed = check_calibration_protocol(
        {'r': 0.64, 'e': 0.33, 'f': 0.53, 'v': 0.45}, 0.28, rec_probe=0.30,
        pathway_se={'r': 0.04, 'e': 0.04, 'f': 0.04, 'v': 0.04},
    )
    assert plan_fixed['borderline_pathways'] == ['v']
    plan_wide = check_calibration_protocol(
        {'r': 0.64, 'e': 0.33, 'f': 0.53, 'v': 0.45}, 0.28, rec_probe=0.30,
        pathway_se={'r': 0.04, 'e': 0.12, 'f': 0.04, 'v': 0.04},
    )
    assert set(plan_wide['borderline_pathways']) == {'e', 'v'}
    assert evaluate_gray_zone_decision(0.04)['action'] == 'accept_5s'
    assert evaluate_gray_zone_decision(0.09)['action'] == 'upgrade_15s'
    assert evaluate_gray_zone_decision(0.13)['action'] == 'reject_5s'

    # 4. Pretrained PubMed RCT mask builders (RoBERTa-Large input mask & Qwen2.5-1.5B 4D causal cut mask)
    sents = ['S0', 'S1', 'Target', 'S3', 'S4']
    left, cur, right = format_roberta_window(sents, 2, removed=('prev_1', 'next_2'))
    assert left == 'S0 <mask>' and cur == 'Target' and right == 'S3 <mask>'
    attn_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
    cut = build_qwen_cut_causal_mask(attn_mask, [3, 2])
    assert cut.shape == (2, 1, 6, 6)
    # Query at token 3 (target sentence) must NOT attend to keys 0,1,2 (preceding sentences), CAN attend to key 3.
    assert bool((cut[0, 0, 3, :3] < -1e10).all()) and float(cut[0, 0, 3, 3]) == 0.0
    # Query at token 1 (preceding sentence) still attends causally to keys 0,1.
    assert float(cut[0, 0, 1, 0]) == 0.0 and float(cut[0, 0, 1, 1]) == 0.0 and float(cut[0, 0, 1, 2]) < -1e10

    # 5. Live PyTorch forward + ablation passes on DialogueActTransformer (skip & head) and TAMEDModel (placebo_scale & pathway_dropout)
    torch.manual_seed(0)
    bsz, seq_len = 2, 5
    textf = torch.randn(seq_len, bsz, 32)
    visuf = torch.randn(seq_len, bsz, 16)
    acouf = torch.randn(seq_len, bsz, 16)
    umask = torch.ones(bsz, seq_len)
    qmask = torch.zeros(bsz, seq_len, 2)
    qmask[:, :, 0] = 1.0
    for kind in ('skip', 'head'):
        m = DialogueActTransformer(32, 32, 4, 5, 1, 0.1, ('phi',) * 4, pathway_kind=kind, n_layers=4).eval()
        out0 = m(textf, visuf, acouf, umask, qmask, [seq_len, seq_len])[0]
        m.set_ablation_override(layer_biases=('zero', 'phi', 'phi', 'phi'))
        out1 = m(textf, visuf, acouf, umask, qmask, [seq_len, seq_len])[0]
        m.clear_ablation_override()
        assert out0.shape == (bsz, seq_len, 5) and not torch.allclose(out0, out1)
    m_head_retrain = DialogueActTransformer(32, 32, 4, 5, 1, 0.1, ('zero', 'phi', 'phi', 'phi'), pathway_kind='head', n_layers=4).eval()
    assert m_head_retrain(textf, visuf, acouf, umask, qmask, [seq_len, seq_len])[0].shape == (bsz, seq_len, 5)

    tamed = TAMEDModel(
        'IEMOCAP', 1.0, 32, 16, 16, 4, 6, 32, 2, 0.1,
        placement='joint', expert_cond='dynamic', bias_mode='both',
        placebo_scale=2.0, pathway_dropout=0.25,
    )
    tamed.train()
    out_t = tamed(textf, visuf, acouf, umask, qmask, [seq_len, seq_len])
    assert out_t[4].shape == (bsz, seq_len, 6)

    # 6. Verify run_experiments.py --dry-run on new suites and --protocol valid on pretrained PubMed suites
    for extra in (
        ['--suite', 'saturation', '--dataset', 'MELD'],
        ['--suite', 'pubmed_skip'],
        ['--suite', 'pubmed_heads'],
        ['--suite', 'pubmed_roberta'],
        ['--suite', 'pubmed_roberta', '--protocol', 'valid'],
        ['--suite', 'pubmed_qwen'],
        ['--suite', 'pubmed_qwen', '--protocol', 'valid'],
    ):
        subprocess.run([sys.executable, str(REPO_ROOT / 'scripts' / 'run_experiments.py'), *extra, '--dry-run'],
                       check=True, stdout=subprocess.DEVNULL)

    return {
        'table16_all_6_models_present': True,
        'table4_qwen25_1_5b_and_masks_ok': True,
        'appendix_a4_ce_identity_ok': True,
        'algorithm1_adaptive_band_and_gray_zone_ok': True,
        'live_forward_skip_head_placebo_dropout_ok': True,
        'run_experiments_dry_run_new_suites_ok': True,
    }


def main():
    report = {
        '1_provenance_and_schema': check_kpath_schema_and_provenance(),
        '2_published_summary_replays': check_summary_replays(),
        '3_live_pytorch_structural_checks': check_live_structural_graphs(),
        '4_synthetic_bootstrap_pipeline_selftest': check_synthetic_bootstrap_pipeline(),
        '5_paper_extensions_and_models': check_paper_extensions_and_models(),
        'verification_boundary': {
            'verified_without_gpu': [
                'All Tables 1-5, 7-22 & Figures 3-6 point summaries, cross-corpus correlations, threshold sweeps, and decision replays',
                'Cross-table consistency (Table 12 <-> Table 15 [35 settings], Table 8/10 <-> Table 15 additive provenance, Tables 3, 17, 19, 22 & Prop. 2(iii))',
                'All 13 live PyTorch computational-graph structural checks covering every row of Table 14 (including skip connections, attention heads, RoBERTa input masks, and Qwen2.5-1.5B layer-group masks)',
                'Live forward/ablation checks for skip connections, attention heads, placebo scale, pathway dropout, RoBERTa input masks, and Qwen2.5-1.5B layer-group causal masks',
                'Algorithm 1 adaptive band w_k = max(0.05, s_hat_k), Step 4 gray-zone 5->15s check, and end-to-end bootstrap/TOST/resampling pipeline self-test',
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
