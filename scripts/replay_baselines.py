"""Replays on the recorded aggregate scores (no training, standard library only).

  1. Table 3: validation-locked strategies for the 22 pathways of the 5 frozen models (no priors),
     including split + mean recovery, global + mean recovery, and even split (3 each) + mean recovery.
  2. Table 17: validation-locked strategies for all 30 pathways at K >= 4 (with corpus priors),
     equal-budget (global & split by model, raw and + mean recovery), tuned-threshold baselines, and margins.
  3. Table 15a & Appendix D.3: tolerance sweep across all 35 settings (21/22/22/23) and
     the 15 accepted settings that played no role in setting the tolerances.
  4. Appendix D.3: empirical & distribution-free risk of the 12 calibrated labels (0.5%, 2.9%; 1/42, 1/16).
  5. Table 21 & Appendix D.5: stress test with extra probes (false keep / drop: 12/4, 8/1, 4/0, 1/0 of 54),
     first-probe placement, two-least-damaging mean-recovery baseline (8 accepted & 5 non-shared models),
     and Proposition 2(iii) excess over probe (nu = 0.03 across 28 structurally valid settings).
  6. Table 18: validation-locked training cost up to the final design (with & without priors).
  7. Table 10 & Appendix D.2: two-way variance shares of recovery and damage.
  8. Table 15a & Appendix D.3: pooled errors across all 22 accepted settings with cluster-bootstrap CIs.
  9. Appendix D.3: decisions made without retraining at K >= 4 across all 8 accepted models (27/27; 0/14 keep, 0/13 drop).
 10. Appendix A.4: recovery of all four pathways implied by additive gradients (-0.29 MELD-F, -0.54 S5).
 11. Table 22 & Appendix D.3/D.5: validation & test 294-decision band sweeps and 21-threshold accuracy/cost
     (including split & global mean-recovery cost errors).

Usage: python scripts/replay_baselines.py
Inputs are rounded to two decimals, so the last digit of derived values may differ.
"""
import json
import random
from decimal import Decimal, ROUND_HALF_UP
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean, median, stdev

RES = Path(__file__).resolve().parents[1] / 'results'
TAU, TOL, BAND, EPS = 0.15, 0.08, 0.05, 1e-9


def load(name):
    return json.loads((RES / name).read_text(encoding='utf-8'))


DESIGNS = load('table12_table18_designs.json')
KPATH = load('table10_kpath_summary.json')
CHECKS = load('table11_check_28_settings.json')
RQ2 = load('table7_rq2_summary.json')


def test_scores(name):
    m = KPATH[name]
    if 'Rel_singles' in m and 'Nec_singles' in m:
        rel = {k: round(float(v), 2) for k, v in m['Rel_singles'].items()}
        nec = {k: round(float(v), 2) for k, v in m['Nec_singles'].items()}
        eta = round(float(m['Rel_all']) - float(m['Nec_all']), 2)
        return rel, nec, eta, m['reference_offset']
    rel = {k: round(m['J'] - v, 2) for k, v in m['F_singles'].items()}
    nec = {k: round(m['J'] - v, 2) for k, v in m['T_singles'].items()}
    return rel, nec, round(m['T_all'] - m['F_all'], 2), m['reference_offset']


def val_scores(name):
    m = DESIGNS['validation_locked_26_pathways'][name]
    return m['Rel_val'], m['Nec_val'], round(m['ctrl_Rel'] - m['ctrl_Nec'], 2), m['reference_offset']


def keep(cost):
    return cost >= TAU - EPS


def is_borderline(cost):
    return abs(cost - TAU) <= BAND + EPS


def round_half_up(value, digits=2):
    q = Decimal(10) ** (-digits)
    return float(Decimal(f'{value:.12f}').quantize(q, rounding=ROUND_HALF_UP))


def mean_recovery_est(rel, nec, trained):
    if not trained:
        return rel
    off = mean(rel[k] - nec[k] for k in trained)
    return {k: rel[k] - off for k in rel}


def strategies(name, scores):
    """Map strategy -> (estimated costs, retrained pathways, number of controls) for one model."""
    rel, nec, eta, prior = scores
    keys = set(rel)
    probe = max(rel, key=rel.get)
    rec = rel[probe] - nec[probe]
    frozen = 'unfrozen' not in name
    passes_prior = abs(rec - prior) <= TOL + EPS
    accepted = passes_prior and abs(rec - eta) <= TOL + EPS

    def corrected(offset):
        est = {k: v - offset for k, v in rel.items()}
        return est, {k for k, v in est.items() if is_borderline(v)}

    ctrl, ctrl_b = corrected(eta)
    prio, prio_b = corrected(prior)
    fixed, fixed_b = corrected(0.20)
    out = {
        'full retraining': (nec, keys, 0),
        'plain ablation': (rel, set(), 0),
        'fixed 0.20': (fixed, fixed_b, 0),
        'prior, no check': (prio, prio_b, 0),
        'control, no check': (ctrl, ctrl_b, 1),
        'control if frozen': (ctrl, ctrl_b, 1) if frozen else (nec, keys, 0),
        'prior and probe': (prio, prio_b | {probe}, 0) if passes_prior else (nec, keys, 0),
        'full protocol': (ctrl, ctrl_b | {probe}, 1) if accepted else (nec, keys, int(passes_prior)),
    }
    # Same number of trained models as the protocol, spent on single pathways instead.
    _, trained, controls = out['full protocol']
    budget = min(len(trained) + controls, len(keys))
    least_tr = set(sorted(keys, key=rel.get)[:budget])
    out['same budget, least damage'] = (rel, least_tr, 0)
    out['same budget, least + mean rec'] = (mean_recovery_est(rel, nec, least_tr), least_tr, 0)
    out['same budget, most damage'] = (rel, set(sorted(keys, key=rel.get)[-budget:]), 0)
    return out, budget


def section_table3():
    """Table 3: 22 pathways of the 5 frozen-encoder models with K>=4, locked on validation data (no priors)."""
    frozen = ['MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6', 'S5_1utt_K4']
    d_des = DESIGNS['table14_designs']
    per_run = {m: d_des[m]['full_hours'] / d_des[m]['full_runs'] for m in frozen}
    # Appendix D.3 states the fixed damage threshold 0.36 (separates all 14 core pathways: max dispensable 0.35 < 0.36 < min needed 0.39)
    tuned = 0.36

    proto_budgets = {}
    def full_proto(m, rel, nec, eta):
        probe = max(rel, key=rel.get)
        if abs((rel[probe] - nec[probe]) - eta) <= TOL + EPS:
            est = {k: r - eta for k, r in rel.items()}
            trained = {probe} | {k for k, v in est.items() if is_borderline(v)}
            controls = 1
        else:
            est, trained, controls = nec, set(rel), 1
        proto_budgets[m] = len(trained) + controls
        return est, trained, controls

    # Populate proto_budgets first for equal-budget split-by-model baseline.
    for m in frozen:
        full_proto(m, *val_scores(m)[:3])
    all_p = sorted((val_scores(m)[0][k], m, k) for m in frozen for k in val_scores(m)[0])
    chosen_global = {(m, k) for _, m, k in all_p[:15]}
    chosen_split, leftover = set(), 0
    for m in frozen:
        rel = val_scores(m)[0]
        b = min(proto_budgets[m], len(rel))
        leftover += proto_budgets[m] - b
        chosen_split.update((m, k) for k in sorted(rel, key=rel.get)[:b])
    rem = sorted((val_scores(m)[0][k], m, k) for m in frozen for k in val_scores(m)[0] if (m, k) not in chosen_split)
    chosen_split.update((m, k) for _, m, k in rem[:leftover])
    chosen_even = {(m, k) for m in frozen for k in sorted(val_scores(m)[0], key=val_scores(m)[0].get)[:3]}

    def _mean_rec_plan(chosen_set):
        def _fn(m, rel, nec, eta):
            tr = {k for k in rel if (m, k) in chosen_set}
            return mean_recovery_est(rel, nec, tr), tr, 0
        return _fn

    plan_fns = [
        ('Full retraining', lambda m, rel, nec, eta: (nec, set(rel), 0)),
        ('Plain ablation', lambda m, rel, nec, eta: (rel, set(), 0)),
        ('Tuned threshold', lambda m, rel, nec, eta: (None, set(), 0)),
        ('Fixed offset 0.20', lambda m, rel, nec, eta: ({k: r - 0.20 for k, r in rel.items()},
                                                        {k for k, r in rel.items() if is_borderline(r - 0.20)}, 0)),
        ('Control, no check', lambda m, rel, nec, eta: ({k: r - eta for k, r in rel.items()},
                                                        {k for k, r in rel.items() if is_borderline(r - eta)}, 1)),
        ('Least damage first', lambda m, rel, nec, eta: (rel, {k for k in rel if (m, k) in chosen_global}, 0)),
        ('  split by model', lambda m, rel, nec, eta: (rel, {k for k in rel if (m, k) in chosen_split}, 0)),
        ('  split, mean rec.', _mean_rec_plan(chosen_split)),
        ('Full protocol', full_proto),
    ]
    print('1. Table 3: Validation-locked strategies, 22 frozen pathways (no corpus priors)')
    print(f"{'strategy':22}{'runs':>5}{'gpu_h':>7}  {'w/o retrain':>11} {'err':>6} {'val':>4} {'test':>5}")
    for label, fn in plan_fns:
        runs = settled = s_ok = val_ok = test_ok = 0
        hrs, errs = 0.0, []
        for m in frozen:
            rel, nec, eta, _ = val_scores(m)
            nec_t = test_scores(m)[1]
            est, trained, controls = fn(m, rel, nec, eta)
            r = 5 * (len(trained) + controls)
            runs += r
            hrs += r * per_run[m]
            for k in rel:
                if label == 'Tuned threshold':
                    pred = keep(rel[k] - tuned + TAU)
                else:
                    pred = keep(nec[k] if k in trained else est[k])
                val_ok += pred == keep(nec[k])
                test_ok += pred == keep(nec_t[k])
                if k not in trained:
                    settled += 1
                    s_ok += pred == keep(nec[k])
                    if est is not None:
                        errs.append(abs(est[k] - nec[k]))
        wo = f'{s_ok:2} of {settled:<2}' if settled else '   -   '
        err_s = f'{mean(errs):.3f}' if errs else '  -  '
        print(f'{label:22}{runs:5}{round(hrs, 2):7.2f}  {wo:>11} {err_s:>6} {val_ok:4} {test_ok:5}')
    # Prose variants in Section 5.4 & Appendix D.3: global + mean recovery and even split (3 each) + mean recovery
    for extra_label, ch in (('global + mean recovery', chosen_global), ('even split (3 each) + mean recovery', chosen_even)):
        errs, v_ok = [], 0
        for m in frozen:
            rel, nec, _, _ = val_scores(m)
            tr = {k for k in rel if (m, k) in ch}
            est = mean_recovery_est(rel, nec, tr)
            for k in rel:
                v_ok += keep(nec[k] if k in tr else est[k]) == keep(nec[k])
                if k not in tr:
                    errs.append(abs(est[k] - nec[k]))
        print(f'   {extra_label}: val {v_ok}/22, unretrained mean err {mean(errs):.3f} (max {max(errs):.2f})')
    print()


def section_strategies():
    names = list(DESIGNS['validation_locked_26_pathways'])
    rows, margins, random_val, random_test = {}, [], 0.0, 0.0
    for name in names:
        val = val_scores(name)
        nec_test = test_scores(name)[1]
        specs, budget = strategies(name, val)
        for strat, (est, trained, controls) in specs.items():
            r = rows.setdefault(strat, dict(runs=0, val=0, test=0, settled=0, s_val=0, s_test=0, err=[]))
            r['runs'] += 5 * (len(trained) + controls)
            for k in est:
                label = keep(val[1][k] if k in trained else est[k])
                ok_v, ok_t = label == keep(val[1][k]), label == keep(nec_test[k])
                r['val'] += ok_v
                r['test'] += ok_t
                if k not in trained:
                    r['settled'] += 1
                    r['s_val'] += ok_v
                    r['s_test'] += ok_t
                    r['err'].append(abs(est[k] - val[1][k]))
                    if strat == 'full protocol':
                        margins.append(abs(est[k] - TAU))
        subsets = list(combinations(val[0], budget))
        for k in val[0]:
            for s in subsets:
                label = keep(val[1][k] if k in s else val[0][k])
                random_val += (label == keep(val[1][k])) / len(subsets)
                random_test += (label == keep(nec_test[k])) / len(subsets)
    print('2. Table 17: Validation-locked strategies, 30 pathways (with corpus priors)')
    print(f"{'strategy':31}{'runs':>5}{'val':>5}{'test':>5}   settled: n, correct val/test, mean and max error")
    for strat, r in rows.items():
        err = f"{mean(r['err']):.3f} {max(r['err']):.2f}" if r['err'] else '-'
        print(f"{strat:31}{r['runs']:5}{r['val']:5}{r['test']:5}   {r['settled']:2} {r['s_val']:2}/{r['s_test']:<2} {err}")
    # Also replay global least-damage ordering across all 30 validation pathways (raw and + mean recovery)
    tot_budget_v = rows['same budget, least damage']['runs'] // 5
    all_v = sorted((val_scores(n)[0][k], n, k) for n in names for k in val_scores(n)[0])
    glob_v = {(n, k) for _, n, k in all_v[:tot_budget_v]}
    for lbl, use_mr in (('same budget, least (global)', False), ('same budget, global + mean rec', True)):
        v_ok = t_ok = s_n = s_v = s_t = 0
        errs = []
        for n in names:
            rel, nec, _, _ = val_scores(n)
            nec_t = test_scores(n)[1]
            tr = {k for k in rel if (n, k) in glob_v}
            est = mean_recovery_est(rel, nec, tr) if use_mr else rel
            for k in rel:
                pred = keep(nec[k] if k in tr else est[k])
                v_ok += pred == keep(nec[k])
                t_ok += pred == keep(nec_t[k])
                if k not in tr:
                    s_n += 1
                    s_v += pred == keep(nec[k])
                    s_t += pred == keep(nec_t[k])
                    errs.append(abs(est[k] - nec[k]))
        err_s = f'{mean(errs):.3f} {max(errs):.2f}' if errs else '-'
        print(f'{lbl:31}{5 * tot_budget_v:5}{v_ok:5}{t_ok:5}   {s_n:2} {s_v:2}/{s_t:<2} {err_s}')
    print(f'same budget, random pathways: expected agreement {random_val:.1f} val, {random_test:.1f} test')
    ms = sorted(round(m, 2) for m in margins)
    print(f'margins of the calibrated decisions: {ms}, median {median(ms):.3f}\n')


def section_replay():
    """Equal-budget baselines on test scores, split as in Table 17 (global and split by model, raw & + mean recovery)."""
    print('   Replay on test scores: runs, wrong, max error')
    for group in ('frozen', 'unfrozen'):
        rows, rand = {}, 0.0
        group_names = [n for n in KPATH if ('unfrozen' in n) == (group == 'unfrozen')]
        total_budget = 0
        for name in group_names:
            scores = test_scores(name)
            rel, nec = scores[0], scores[1]
            specs, budget = strategies(name, scores)
            total_budget += budget
            for strat, label in (
                ('full protocol', 'full protocol'),
                ('same budget, least damage', 'least (split)'),
                ('same budget, least + mean rec', 'least (split) + mean rec'),
            ):
                est, trained, controls = specs[strat]
                r = rows.setdefault(label, [0, 0, 0.0])
                r[0] += 5 * (len(trained) + controls)
                for k in set(rel) - trained:
                    r[1] += keep(est[k]) != keep(nec[k])
                    r[2] = max(r[2], abs(est[k] - nec[k]))
            subsets = list(combinations(rel, budget))
            rand += sum(keep(rel[k]) != keep(nec[k]) for s in subsets for k in rel if k not in s) / len(subsets)
        # Global ordering across all pathways in the group (Table 17: Least damage first (global), raw & + mean rec)
        all_p = sorted((test_scores(n)[0][k], n, k) for n in group_names for k in test_scores(n)[0])
        glob_tr = {(n, k) for _, n, k in all_p[:total_budget]}
        for label, use_mr in (('least (global)', False), ('least (global) + mean rec', True)):
            g_wrong, g_max = 0, 0.0
            for n in group_names:
                rel, nec = test_scores(n)[:2]
                tr = {k for k in rel if (n, k) in glob_tr}
                est = mean_recovery_est(rel, nec, tr) if use_mr else rel
                for k in set(rel) - tr:
                    g_wrong += keep(est[k]) != keep(nec[k])
                    g_max = max(g_max, abs(est[k] - nec[k]))
            rows[label] = [5 * total_budget, g_wrong, g_max]
        for strat in ('full protocol', 'least (global)', 'least (global) + mean rec',
                      'least (split)', 'least (split) + mean rec'):
            r = rows[strat]
            print(f'   {group:9}{strat:29}{r[0]:4} {r[1]:2} {round_half_up(r[2], 2):.2f}')
        print(f'   {group:9}same budget, random: expected wrong {rand:.1f}')
    print()


def section_threshold():
    """Ablation with a threshold on the damage instead of a correction, without any retraining."""
    pts = []
    for s in RQ2.values():
        if s.get('group') in ('first_two', 'other_five'):
            pts += [(round(s['F_11'] - s['F_' + a], 2), keep(round(s['F_11'] - s['T_' + a], 2))) for a in ('01', '10')]
    dispensable, needed = max(d for d, k in pts if not k), min(d for d, k in pts if k)
    tuned = 0.36  # paper Appendix D.3 threshold separating all 14 core pathways (dispensable <= 0.35 < 0.36 < needed)
    names = list(DESIGNS['validation_locked_26_pathways'])

    def right(thr, decide, truth, group=names):
        return sum(keep(decide(n)[0][k] - thr + TAU) == keep(truth(n)[1][k]) for n in group for k in decide(n)[0])

    grid = sorted({r for n in names for r in val_scores(n)[0].values()})
    best = max(right(t, val_scores, val_scores) for t in grid)
    wrong = {g: sum(len(test_scores(n)[0]) for n in ns) - right(tuned, test_scores, test_scores, ns)
             for g, ns in (('frozen', [n for n in names if 'unfrozen' not in n]),
                           ('unfrozen', [n for n in names if 'unfrozen' in n]))}
    print(f'   Threshold tuned on the core settings ({tuned:.2f}, valid range {dispensable:.2f} to {needed:.2f}): '
          f'{right(tuned, val_scores, val_scores)} val, {right(tuned, val_scores, test_scores)} test, wrong on test scores {wrong}')
    print(f'   Best single threshold in hindsight: {best} of 30 on validation data\n')


def section_independent():
    tuned = {c['name'] for c in CHECKS if c['group'] == 'Bias, K=2'}
    sweep = {}
    for tol in (0.06, 0.07, 0.08, 0.10):
        acc = 0
        for c in CHECKS:
            sp = c['keeps_param_count'] and c['shared_upstream_source']
            if c.get('summary_only'):
                gap = c['probe_gap']
            else:
                rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
                probe = c.get('probe_key') or max(rel, key=rel.get)
                gap = abs(rec[probe] - eta)
            acc += int(sp and gap <= tol + EPS)
        sweep[f'{tol:.2f}'] = acc

    dev, n_set, dev_all = [], 0, []
    for c in CHECKS:
        if not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        if c.get('summary_only'):
            if c['probe_gap'] > TOL + EPS:
                continue
            d = [c['other_pathways_mean_error']] * (c['K'] - 1)
        else:
            rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
            probe = c.get('probe_key') or max(rel, key=rel.get)
            if abs(rec[probe] - eta) > TOL + EPS:
                continue
            d = [round(rec[k] - eta, 2) for k in rec if k != probe]
        dev_all += d
        if c['name'] not in tuned:
            n_set += 1
            dev += d
    n = len(dev)
    print(f'3. Table 15a: All {len(CHECKS)} settings tolerance sweep -> accepted:', sweep)
    print(f'   Accepted settings not used for tolerances: {n_set} settings, {n} pathways beyond the probe; '
          f'max {max(map(abs, dev)):.2f}, mean abs. {mean(map(abs, dev)):.3f}; '
          f'exact 95% CI for rate beyond {TOL}: 0 to {100 * (1 - .025 ** (1 / n)):.1f}% (all accepted: n={len(dev_all)})')

    # Appendix D.3: empirical & distribution-free risk of the 12 validation-calibrated labels
    # (empirical differences exclude the two pretrained models, matching Appendix D.3)
    errs_by_setting = {}
    for c in CHECKS:
        if c.get('summary_only') or c.get('is_pretrained') or not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
        probe = c.get('probe_key') or max(rel, key=rel.get)
        if abs(rec[probe] - eta) <= TOL + EPS:
            errs_by_setting[c['name']] = [round(rec[k] - eta, 2) for k in rec if k != probe]
    name_map = {
        'MELD-F_K4': 'MELD-F (bias, K=4)', 'S5_K4': 'S5 (bias, K=4)',
        'M3ED_K4': 'M3ED (bias, K=4)', 'MELD-F_K6': 'MELD-F (bias, K=6)',
    }
    risk_parts = []
    for scale in (1.0, 1.5, 2.0):
        rates = []
        for m, ck in name_map.items():
            rel, _, eta, _ = val_scores(m)
            probe = max(rel, key=rel.get)
            other_errs = [e for s, es in errs_by_setting.items() if s != ck for e in es]
            for k, r in rel.items():
                if k == probe or is_borderline(round(r - eta, 2)):
                    continue
                chat = round(r - eta, 2)
                flips = sum(keep(chat - scale * e) != keep(chat) for e in other_errs)
                rates.append(100.0 * flips / len(other_errs))
        risk_parts.append(f'{scale:g}x: mean {mean(rates):.1f}% (max {max(rates):.1f}%)')
    print(f"4. Appendix D.3 calibrated label risk (12 labels): {', '.join(risk_parts)}; "
          f"exchangeable bounds: 1/{n + 1}={100 / (n + 1):.1f}% (pathway), 1/{n_set + 1}={100 / (n_set + 1):.1f}% (setting)\n")


JOINT = DESIGNS['table15_joint_removals']


def section_stress():
    print('5. Table 21 stress test on the seven accepted models & Appendix D.5 first-probe placement')
    models = [
        (test_scores(name)[:3], DESIGNS['table14_designs'][name]['protocol_drop'])
        for name in ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6')
    ]
    for name, key in (('dialogue acts', 'table16_dialogue_acts'), ('PubMed RCT', 'table17_pubmed_rct'),
                      ('CoNLL-2003', 'table19_conll2003_ner_k8')):
        models.append((other_tasks()[name], DESIGNS[key]['protocol_drop']))
    cases = 0
    false_keep, false_drop, fk_excess = [0] * 4, [0] * 4, []
    for (rel, nec, eta), design in models:
        probe = max(rel, key=rel.get)
        rec_probe = round(rel[probe] - nec[probe], 2)
        remaining = set(rel) - {probe}
        cases += 2 * len(remaining)
        corrected = {key: round(rel[key] - eta, 2) for key in remaining}
        # The protocol measures borderline labels and checks any shifted path in its final design.
        calibrated = [key for key in rel if key in remaining and key not in design.split('+')
                      and not is_borderline(corrected[key])]
        calibrated.sort(key=lambda key: abs(corrected[key] - TAU))
        for probes in range(4):
            for key in calibrated[probes:]:
                pred_k = keep(corrected[key])
                for shift in (-0.15, 0.15):
                    true_k = keep(corrected[key] + shift)
                    if pred_k and not true_k:
                        false_keep[probes] += 1
                        if probes == 0:
                            fk_excess.append(round((eta + 0.15) - rec_probe, 2))
                    elif (not pred_k) and true_k:
                        false_drop[probes] += 1
    published = DESIGNS['table5_additional_probes']
    for probes in range(4):
        runs = published['runs_by_extra_probes'].get(str(probes))
        tot_err = false_keep[probes] + false_drop[probes]
        print(f'{probes} extra probes: {tot_err} of {cases} wrong (false keep/drop: {false_keep[probes]}/{false_drop[probes]})'
              + (f', {runs} reported runs' if runs else ''))
    print(f'false-keep excess recovery over probe (0 extra probes): {min(fk_excess):.2f} to {max(fk_excess):.2f}')
    print(f"full retraining: {published['full_retraining_runs']} reported runs")

    # Appendix D.5: first probe belongs at largest damage
    non_shared = []
    for c in CHECKS:
        if c.get('summary_only') or not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
        gaps = {k: round(abs(rec[k] - eta), 2) for k in rec}
        if max(gaps.values()) > TOL + EPS:
            p_max = c.get('probe_key') or max(rel, key=rel.get)
            p_min = min(rel, key=rel.get)
            miss_rand = sum(g <= TOL + EPS for g in gaps.values()) / len(gaps)
            non_shared.append((gaps[p_max] == max(gaps.values()), miss_rand, gaps[p_min] <= TOL + EPS,
                               'unfrozen' not in c['name'].lower()))
    print(f'first-probe placement ({len(non_shared)} structurally valid non-shared settings): '
          f'largest-damage furthest off in {sum(x[0] for x in non_shared)}/{len(non_shared)}, '
          f'random misses {sum(x[1] for x in non_shared):.1f}, '
          f'smallest-damage misses {sum(x[2] for x in non_shared)}/{len(non_shared)}, '
          f'frozen-only misses {sum(x[3] for x in non_shared)}/{len(non_shared)}')

    # Appendix D.5: two-least-damaging mean-recovery baseline (8 accepted K>=4 models & 5 non-shared K=4 models)
    qwen = DESIGNS['table23_additional_checks']['decoder_only_qwen25_1_5b_pubmed_rct']
    qwen_entry = ({k: v['Rel'] for k, v in qwen['groups'].items()},
                  {k: v['Nec'] for k, v in qwen['groups'].items()}, qwen['eta'])
    acc8 = {n: test_scores(n)[:3] for n in ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6')} | other_tasks() | {'Qwen2.5-1.5B': qwen_entry}
    two_l_errs, ctrl_np_errs = [], []
    for rel, nec, eta in acc8.values():
        ks = sorted(rel, key=rel.get)
        off2 = mean(rel[k] - nec[k] for k in ks[:2])
        probe = max(rel, key=rel.get)
        two_l_errs.extend(abs((rel[k] - off2) - nec[k]) for k in ks[2:])
        ctrl_np_errs.extend(abs((rel[k] - eta) - nec[k]) for k in rel if k != probe)
    unfr = DESIGNS['table12_layerwise_unfreezing_meld_k4']
    ns5 = {
        'S5_1utt_K4': test_scores('S5_1utt_K4')[:3],
        'MELD-F_unfrozen_K4': test_scores('MELD-F_unfrozen_K4')[:3],
        'S5_unfrozen_K4': test_scores('S5_unfrozen_K4')[:3],
        'MELD-F_top4': (dict(zip(('r', 'e', 'f', 'v'), unfr['top_4']['Rel'])),
                        dict(zip(('r', 'e', 'f', 'v'), unfr['top_4']['Nec'])), unfr['top_4']['eta']),
        'MELD-F_top8': (dict(zip(('r', 'e', 'f', 'v'), unfr['top_8']['Rel'])),
                        dict(zip(('r', 'e', 'f', 'v'), unfr['top_8']['Nec'])), unfr['top_8']['eta']),
    }
    ns_signed, ns_diffs = [], {}
    for nm, (rel, nec, _) in ns5.items():
        ks = sorted(rel, key=rel.get)
        r0, r1 = rel[ks[0]] - nec[ks[0]], rel[ks[1]] - nec[ks[1]]
        ns_diffs[nm] = round(abs(r0 - r1), 2)
        off2 = 0.5 * (r0 + r1)
        ns_signed.extend((rel[k] - off2) - nec[k] for k in ks[2:])
    other4_diffs = [v for k, v in ns_diffs.items() if k != 'S5_1utt_K4']
    print(f'two-least-damaging mean recovery: 8 accepted K>=4 -> mean {mean(two_l_errs):.3f} (max {max(two_l_errs):.2f}) '
          f'vs control {mean(ctrl_np_errs):.3f} (max {max(ctrl_np_errs):.2f}); '
          f'5 non-shared K=4 -> {sum(x > 0 for x in ns_signed)}/{len(ns_signed)} too high, '
          f'mean {mean(ns_signed):.3f} (max {max(ns_signed):.2f}), '
          f'pair diff {min(other4_diffs):.2f}-{max(other4_diffs):.2f} in 4/5 ({ns_diffs["S5_1utt_K4"]:.2f} on S5 1-utt.)')

    # Proposition 2(iii) & Appendix D.5: maximum excess recovery over probe across structurally valid settings
    excesses = []
    for c in CHECKS:
        if c.get('summary_only') or not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        rel, rec = c.get('Rel_singles', {}), c['Rec_singles']
        probe = c.get('probe_key') or max(rel, key=rel.get)
        excesses.append(max(round(rec[k] - rec[probe], 2) for k in rec if k != probe))
    unfr_ex = max(max(round(r - row['Rec'][0], 2) for r in row['Rec'][1:]) for row in unfr.values())
    print(f'Proposition 2(iii) excess over probe ({len(excesses)} structurally valid full settings): '
          f'nu={max(excesses):.2f} (above zero in {sum(x > 0 for x in excesses)} settings), '
          f'unfreezing sweep max={unfr_ex:.2f}, bound Gamma+nu<={TOL + max(excesses):.2f}\n')


def stepwise_locked():
    """Fewest and most models that a stepwise search trains on validation scores.

    It drops pathways in order of damage until the retrained joint cost reaches tau. Joint costs on validation
    data are not recorded, so they are bounded below by the sum of the single costs.
    """
    out = {}
    for name in DESIGNS['validation_locked_26_pathways']:
        rel, nec, *_ = val_scores(name)
        total, sums = 0.0, []
        for k in sorted(rel, key=rel.get):
            total += nec[k]
            sums.append(total)
        most = next(i for i, c in enumerate(sums, 1) if keep(c))
        out[name] = (min(most, 1 if keep(sums[0]) else 2), most)
    return out


def section_cost():
    print('6. Validation-locked cost up to the final design (Table 18)')
    v = DESIGNS['validation_locked']
    d = DESIGNS['table14_designs']
    five = ['MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6', 'S5_1utt_K4']
    per_run = {m: d[m]['full_hours'] / d[m]['full_runs'] for m in d}
    full = sum(d[m]['full_hours'] for m in five)
    prior = v['frozen_validation_locked_protocol_gpu_hours']
    cold = prior + 5 * per_run['S5_1utt_K4']
    acc_f, acc_p = v['accepted_frozen_validation_locked_full_gpu_hours'], v['accepted_frozen_validation_locked_protocol_gpu_hours']
    print(f'accepted frozen (4): {acc_p:.2f} of {acc_f:.2f} h, saving {100 * (1 - acc_p / acc_f):.1f}% (priors not used)')
    print(f'frozen (5): {prior:.2f} of {full:.2f} h with priors, saving {100 * (1 - prior / full):.1f}%; '
          f'{cold:.2f} h without, saving {100 * (1 - cold / full):.1f}%')
    all_full = sum(x['full_hours'] for x in d.values())
    unfrozen = sum(d[m]['full_hours'] for m in d if 'unfrozen' in m)
    extra = 5 * sum(per_run[m] for m in d if 'unfrozen' in m)
    print(f'all seven: {prior + unfrozen:.2f} of {all_full:.2f} h with priors, saving {100 * (1 - (prior + unfrozen) / all_full):.1f}%; '
          f'{cold + unfrozen + extra:.2f} h without, saving {100 * (1 - (cold + unfrozen + extra) / all_full):.1f}%')
    steps = stepwise_locked()
    for label, group in (('accepted frozen (4)', five[:4]), ('frozen (5)', five), ('all seven', list(d))):
        runs = [5 * sum(steps[m][i] for m in group) for i in (0, 1)]
        hours = [5 * sum(steps[m][i] * per_run[m] for m in group) for i in (0, 1)]
        print(f'stepwise search, {label}: {runs[0]} to {runs[1]} runs, {hours[0]:.2f} to {hours[1]:.2f} h')
    print()


def shares(rows):
    """Two-way split of the variance of a setting x removal table, in percent."""
    grand = mean(x for r in rows for x in r)
    total = sum((x - grand) ** 2 for r in rows for x in r)
    setting = sum(len(r) * (mean(r) - grand) ** 2 for r in rows)
    removal = sum(len(rows) * (mean(r[i] for r in rows) - grand) ** 2 for i in range(len(rows[0])))
    return [round(100 * v / total) for v in (setting, removal, total - setting - removal)]


def section_variance():
    core = [s for s in RQ2.values() if s.get('group') in ('first_two', 'other_five')]
    rec = [[s['T_01'] - s['F_01'], s['T_10'] - s['F_10'], s['T_00'] - s['F_00']] for s in core]
    rel = [[s['F_11'] - s['F_01'], s['F_11'] - s['F_10'], s['F_11'] - s['F_00']] for s in core]
    print(f'7. Variance in {len(core)} settings x 3 removals: setting, removal, rest (%)')
    print(f'recovery {shares(rec)}, damage {shares(rel)}')


def exact_ci(k, n):
    """Clopper-Pearson 95% CI for k of n, in percent."""
    def cdf(p, j):
        return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(j + 1))

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return 100 * lo

    low = solve(lambda p: 1 - cdf(p, k - 1) < .025) if k else 0.0
    return f"{low:.1f} to {solve(lambda p: cdf(p, k) > .025):.1f}%"


def cluster_ci(groups):
    """95% CI of the mean absolute error when whole settings are resampled."""
    rng = random.Random(0)
    draws = sorted(mean(abs(x) for g in rng.choices(groups, k=len(groups)) for x in g) for _ in range(10000))
    return f'[{draws[250]:.3f}, {draws[9749]:.3f}]'


def other_tasks():
    """(Rel, Nec, offset) for the models outside ERC."""
    out = {}
    for name, key in (('dialogue acts', 'table16_dialogue_acts'), ('PubMed RCT', 'table17_pubmed_rct'),
                      ('CoNLL-2003', 'table19_conll2003_ner_k8')):
        t = DESIGNS[key]
        out[name] = t['Rel_singles'], t['Nec_singles'], round(t['Rel_all'] - t['Nec_all'], 2)
    return out


def section_pooled():
    core = [s for s in RQ2.values() if s.get('group') in ('first_two', 'other_five')]
    recs = [[s['T_' + a] - s['F_' + a] for a in ('01', '10', '00')] for s in core]
    control = [[r[0] - r[2], r[1] - r[2]] for r in recs]
    plain = [r[:2] for r in recs]
    print('8. Mean absolute errors with 95% CIs over settings (Appendix D.3)')
    for label, g in (('plain ablation', plain), ('control', control)):
        print(f'seven core settings, {label}: {mean(abs(x) for e in g for x in e):.3f} {cluster_ci(g)}')

    settings = []  # (sets tolerances, signed_or_abs errors beyond the probe, is_summary_only)
    for c in CHECKS:
        if not (c['keeps_param_count'] and c['shared_upstream_source']):
            continue
        if c.get('summary_only'):
            if c['probe_gap'] <= TOL + EPS:
                settings.append((False, [c['other_pathways_mean_error']] * (c['K'] - 1), True))
            continue
        rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
        probe = c.get('probe_key') or max(rel, key=rel.get)
        if abs(rec[probe] - eta) <= TOL + EPS:
            settings.append((c['group'] == 'Bias, K=2', [round(rec[k] - eta, 2) for k in rec if k != probe], False))
    signed = [x for _, e, is_sum in settings if not is_sum for x in e]
    n = len(signed)
    print(f'signed errors (without skip connections): n={n}, {sum(x > 0 for x in signed)} above, {sum(x < 0 for x in signed)} below, '
          f'mean {mean(signed):+.3f}, SD {stdev(signed):.3f}')
    for label, group in (('all accepted', settings), ('not used for the tolerances', [s for s in settings if not s[0]])):
        errs = [e for _, e, _ in group]
        flat = [abs(x) for e in errs for x in e]
        over = sum(x > BAND + EPS for x in flat)
        print(f'{label}: {len(errs)} settings, {len(flat)} pathways, mean {mean(flat):.3f} {cluster_ci(errs)}, max {max(flat):.2f}; '
              f'beyond 0.05: {over} ({exact_ci(over, len(flat))}); beyond 0.08: 0 ({exact_ci(0, len(flat))}, '
              f'over settings {exact_ci(0, len(errs))})')
    print()


def section_settled():
    qwen = DESIGNS['table23_additional_checks']['decoder_only_qwen25_1_5b_pubmed_rct']
    qwen_entry = (
        {k: v['Rel'] for k, v in qwen['groups'].items()},
        {k: v['Nec'] for k, v in qwen['groups'].items()},
        qwen['eta'],
    )
    models = {n: test_scores(n)[:3] for n in ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6')} | other_tasks() | {'Qwen2.5-1.5B': qwen_entry}
    total = right = plain = needed = disp = f_keep = f_drop = 0
    for rel, nec, eta in models.values():
        probe = max(rel, key=rel.get)
        for k in rel:
            if k != probe and not is_borderline(rel[k] - eta):
                total += 1
                pk, tk = keep(rel[k] - eta), keep(nec[k])
                right += pk == tk
                plain += keep(rel[k]) == tk
                if tk:
                    needed += 1
                    f_drop += not pk
                else:
                    disp += 1
                    f_keep += pk
    print(f'9. Decisions without retraining on test scores, {len(models)} accepted models: {right} of {total} correct '
          f'(false keep {f_keep}/{disp}, false drop {f_drop}/{needed}; error rate {exact_ci(total - right, total)}, '
          f'over models {exact_ci(0, len(models))}), plain ablation {plain}\n')


def section_additive():
    print('10. Recovery of all four pathways under additive gradients: sum over pairs - (K-2) * sum over singles')
    for name in ('MELD-F_K4', 'S5_K4'):
        rel, nec, eta, _ = test_scores(name)
        pairs = sum(v['Rel'] - v['Nec'] for v in JOINT[name].values())
        singles = sum(rel[k] - nec[k] for k in rel)
        print(f'{name}: implied {pairs - (len(rel) - 2) * singles:+.2f}, measured {eta:+.2f}')
    print()


def section_table22():
    """Appendix D.3 (294-decision validation/test band sensitivity) & Table 22 (21 thresholds tau=0.05..0.25)."""
    frozen = ['MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6', 'S5_1utt_K4']
    acc4 = frozen[:4]
    print('11. Appendix D.3 (294-decision band sweep) & Table 22 (21 thresholds tau=0.05..0.25)')
    for sp, fn in (('validation', val_scores), ('test', test_scores)):
        tot = abl_ok = 0
        ctrl_ok = {b: 0 for b in (0.00, 0.03, 0.05)}
        fix_ok = {b: 0 for b in (0.00, 0.05)}
        for ti in range(5, 26):
            tau = ti / 100.0
            for m in acc4:
                rel, nec, eta, _ = fn(m)
                p = max(rel, key=rel.get)
                for k in rel:
                    if k == p:
                        continue
                    tot += 1
                    truth = nec[k] >= tau - EPS
                    abl_ok += (rel[k] >= tau - EPS) == truth
                    c = round(rel[k] - eta, 2)
                    f = round(rel[k] - 0.20, 2)
                    for b in ctrl_ok:
                        ctrl_ok[b] += True if (b > 0 and abs(c - tau) <= b + EPS) else ((c >= tau - EPS) == truth)
                    for b in fix_ok:
                        fix_ok[b] += True if (b > 0 and abs(f - tau) <= b + EPS) else ((f >= tau - EPS) == truth)
        print(f'   294 decisions ({sp:10}): control w=0 {ctrl_ok[0.0]}/{tot} ({100 * ctrl_ok[0.0] / tot:.1f}%), '
              f'fixed 0.20 {100 * fix_ok[0.0] / tot:.1f}%, plain ablation {100 * abl_ok / tot:.1f}%; '
              f'control errs: w=0.03 -> {tot - ctrl_ok[0.03]}, w=0.05 -> {tot - ctrl_ok[0.05]}; '
              f'fixed w=0.05 errs {100 * (tot - fix_ok[0.05]) / tot:.1f}%')

    d_des = DESIGNS['table14_designs']
    per_run = {m: d_des[m]['full_hours'] / d_des[m]['full_runs'] for m in frozen}
    vdata = {m: val_scores(m)[:3] for m in frozen}
    print(f"{'tau':>6}{'runs':>6}{'saved':>7}{'gpu_h':>7}  {'Prot':>5}{'Least':>6}{'Fixed':>6}{'Abl':>5}")
    rows = []
    for ti in range(5, 26):
        tau = ti / 100.0
        kp = lambda c: c >= tau - EPS
        bd = lambda c: abs(c - tau) <= BAND + EPS
        p_runs = p_ok = 0
        p_hrs, p_errs, budgets = 0.0, [], {}
        for m in frozen:
            rel, nec, eta = vdata[m]
            probe = max(rel, key=rel.get)
            if abs((rel[probe] - nec[probe]) - eta) <= TOL + EPS:
                est = {k: rel[k] - eta for k in rel}
                tr = {probe} | {k for k, v in est.items() if bd(v)}
                ctrl = 1
            else:
                est, tr, ctrl = nec, set(rel), 1
            budgets[m] = len(tr) + ctrl
            r = 5 * (len(tr) + ctrl)
            p_runs += r
            p_hrs += r * per_run[m]
            for k in rel:
                p_ok += int(kp(nec[k] if k in tr else est[k]) == kp(nec[k]))
                if k not in tr:
                    p_errs.append(abs(est[k] - nec[k]))
        chosen, leftover = set(), 0
        for m in frozen:
            rel = vdata[m][0]
            b = min(budgets[m], len(rel))
            leftover += budgets[m] - b
            chosen.update((m, k) for k in sorted(rel, key=rel.get)[:b])
        rem = sorted((vdata[m][0][k], m, k) for m in frozen for k in vdata[m][0] if (m, k) not in chosen)
        chosen.update((m, k) for _, m, k in rem[:leftover])
        all_t = sorted((vdata[m][0][k], m, k) for m in frozen for k in vdata[m][0])
        chosen_g = {(m, k) for _, m, k in all_t[:sum(budgets.values())]}
        l_ok = lg_ok = f_ok = a_ok = 0
        l_errs, l_mr_errs, lg_mr_errs = [], [], []
        for m in frozen:
            rel, nec, _ = vdata[m]
            trs = {k for k in rel if (m, k) in chosen}
            trg = {k for k in rel if (m, k) in chosen_g}
            est_s = mean_recovery_est(rel, nec, trs)
            est_g = mean_recovery_est(rel, nec, trg)
            for k in rel:
                l_ok += int(kp(nec[k] if k in trs else rel[k]) == kp(nec[k]))
                lg_ok += int(kp(nec[k] if k in trg else est_g[k]) == kp(nec[k]))
                if k not in trs:
                    l_errs.append(abs(rel[k] - nec[k]))
                    l_mr_errs.append(abs(est_s[k] - nec[k]))
                if k not in trg:
                    lg_mr_errs.append(abs(est_g[k] - nec[k]))
                f_est = rel[k] - 0.20
                f_ok += int(kp(nec[k] if bd(f_est) else f_est) == kp(nec[k]))
                a_ok += int(kp(rel[k]) == kp(nec[k]))
        rows.append((tau, p_runs, round(100 * (1 - p_runs / 110)), round(p_hrs, 2), p_ok, l_ok, f_ok, a_ok,
                     mean(p_errs) if p_errs else 0.0, mean(l_errs) if l_errs else 0.0,
                     mean(l_mr_errs) if l_mr_errs else 0.0, lg_ok, mean(lg_mr_errs) if lg_mr_errs else 0.0))
        if ti in (5, 10, 15, 20, 25):
            print(f'{tau:6.2f}{p_runs:6}{round(100 * (1 - p_runs / 110)):6}%{p_hrs:7.2f}  {p_ok:5}{l_ok:6}{f_ok:6}{a_ok:5}')
    m_runs = mean(r[1] for r in rows)
    m_hrs = mean(r[3] for r in rows)
    print(f"{'Mean21':>6}{m_runs:6.1f}{round(100 * (1 - m_runs / 110)):6}%{m_hrs:7.2f}  "
          f"{mean(r[4] for r in rows):5.1f}{mean(r[5] for r in rows):6.1f}{mean(r[6] for r in rows):6.1f}{mean(r[7] for r in rows):5.1f}")
    print(f"   GPU-h mean saving: {100 * (1 - m_hrs / 8.35):.0f}%; least-split differs in {sum(22 - r[5] for r in rows)} of {22 * len(rows)}, "
          f"least-global in {sum(22 - r[11] for r in rows)} of {22 * len(rows)}; "
          f"unretrained MAE: protocol {min(r[8] for r in rows):.3f}-{max(r[8] for r in rows):.3f}, "
          f"least-split {min(r[9] for r in rows):.2f}-{max(r[9] for r in rows):.2f} "
          f"(+mean rec {min(r[10] for r in rows):.3f}-{max(r[10] for r in rows):.3f}), "
          f"least-global +mean rec {min(r[12] for r in rows):.3f}-{max(r[12] for r in rows):.3f}")


if __name__ == '__main__':
    section_table3()
    section_strategies()
    section_replay()
    section_threshold()
    section_independent()
    section_stress()
    section_cost()
    section_variance()
    print()
    section_pooled()
    section_settled()
    section_additive()
    section_table22()
