"""Replays on the recorded aggregate scores (no training, standard library only).

  1. Validation-locked strategies for the 30 pathways at K >= 4 (Tables 3 and 17), with the
     equal-budget and tuned-threshold baselines and the margins of the calibrated decisions.
  2. Accepted settings that played no role in setting the tolerances (Table 15a).
  3. Stress test with one or more extra probes (Table 21).
  4. Training cost with and without corpus priors (Table 18).
  5. Share of the variance in recovery that the setting explains (Table 10).
  6. Errors in all accepted settings, pooled over tasks, with cluster-bootstrap CIs (Table 15a).
  7. Decisions made without retraining at K >= 4, over all tasks, on test scores.
  8. Recovery of all pathways that additive gradients would imply (Appendix A.4).

Usage: python scripts/replay_baselines.py
Inputs are rounded to two decimals, so the last digit of derived values may differ.
"""
import json
import random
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
    out['same budget, least damage'] = (rel, set(sorted(keys, key=rel.get)[:budget]), 0)
    out['same budget, most damage'] = (rel, set(sorted(keys, key=rel.get)[-budget:]), 0)
    return out, budget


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
    print('1. Validation-locked strategies, 30 pathways')
    print(f"{'strategy':27}{'runs':>5}{'val':>5}{'test':>5}   settled: n, correct val/test, mean and max error")
    for strat, r in rows.items():
        err = f"{mean(r['err']):.3f} {max(r['err']):.2f}" if r['err'] else '-'
        print(f"{strat:27}{r['runs']:5}{r['val']:5}{r['test']:5}   {r['settled']:2} {r['s_val']:2}/{r['s_test']:<2} {err}")
    print(f'same budget, random pathways: expected agreement {random_val:.1f} val, {random_test:.1f} test')
    ms = sorted(round(m, 2) for m in margins)
    print(f'margins of the calibrated decisions: {ms}, median {median(ms):.3f}\n')


def section_replay():
    """Equal-budget baselines on test scores, split as in Table 14."""
    print('   Replay on test scores: runs, wrong, max error')
    for group in ('frozen', 'unfrozen'):
        rows, rand = {}, 0.0
        for name in KPATH:
            if ('unfrozen' in name) != (group == 'unfrozen'):
                continue
            scores = test_scores(name)
            rel, nec = scores[0], scores[1]
            specs, budget = strategies(name, scores)
            for strat in ('full protocol', 'same budget, least damage'):
                est, trained, controls = specs[strat]
                r = rows.setdefault(strat, [0, 0, 0.0])
                r[0] += 5 * (len(trained) + controls)
                for k in set(rel) - trained:
                    r[1] += keep(est[k]) != keep(nec[k])
                    r[2] = max(r[2], abs(est[k] - nec[k]))
            subsets = list(combinations(rel, budget))
            rand += sum(keep(rel[k]) != keep(nec[k]) for s in subsets for k in rel if k not in s) / len(subsets)
        for strat, r in rows.items():
            print(f'   {group:9}{strat:27}{r[0]:4} {r[1]:2} {r[2]:.2f}')
        print(f'   {group:9}same budget, random: expected wrong {rand:.1f}')
    print()


def section_threshold():
    """Ablation with a threshold on the damage instead of a correction, without any retraining."""
    pts = []
    for s in RQ2.values():
        if s.get('group') in ('first_two', 'other_five'):
            pts += [(round(s['F_11'] - s['F_' + a], 2), keep(round(s['F_11'] - s['T_' + a], 2))) for a in ('01', '10')]
    dispensable, needed = max(d for d, k in pts if not k), min(d for d, k in pts if k)
    tuned = (dispensable + needed) / 2
    names = list(DESIGNS['validation_locked_26_pathways'])

    def right(thr, decide, truth, group=names):
        return sum(keep(decide(n)[0][k] - thr + TAU) == keep(truth(n)[1][k]) for n in group for k in decide(n)[0])

    grid = sorted({r for n in names for r in val_scores(n)[0].values()})
    best = max(right(t, val_scores, val_scores) for t in grid)
    wrong = {g: sum(len(test_scores(n)[0]) for n in ns) - right(tuned, test_scores, test_scores, ns)
             for g, ns in (('frozen', [n for n in names if 'unfrozen' not in n]),
                           ('unfrozen', [n for n in names if 'unfrozen' in n]))}
    print(f'   Threshold tuned on the core settings (between {dispensable:.2f} and {needed:.2f}): '
          f'{right(tuned, val_scores, val_scores)} val, {right(tuned, val_scores, test_scores)} test, wrong on test scores {wrong}')
    print(f'   Best single threshold in hindsight: {best} of 30 on validation data\n')


def section_independent():
    tuned = {c['name'] for c in CHECKS if c['group'] == 'Bias, K=2'}
    dev, n_set, dev_all = [], 0, []
    for c in CHECKS:
        rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
        probe = c.get('probe_key') or max(rel, key=rel.get)
        if not (c['keeps_param_count'] and c['shared_upstream_source']) or abs(rec[probe] - eta) > TOL + EPS:
            continue
        d = [round(rec[k] - eta, 2) for k in rec if k != probe]
        dev_all += d
        if c['name'] not in tuned:
            n_set += 1
            dev += d
    n = len(dev)
    print('2. Accepted settings that did not set the tolerances')
    print(f'{n_set} settings, {n} pathways beyond the probe; within 0.05: {sum(abs(x) <= .05 + EPS for x in dev)}, '
          f'max {max(map(abs, dev)):.2f}, mean {mean(dev):+.3f}, mean abs. {mean(map(abs, dev)):.3f}')
    print(f'exact 95% CI for the rate beyond {TOL}: 0 to {100 * (1 - .025 ** (1 / n)):.1f}%  (all accepted: n={len(dev_all)})\n')


JOINT = DESIGNS['table15_joint_removals']


def section_stress():
    print('3. Table 21 stress test on the seven accepted models')
    models = [
        (test_scores(name)[:3], DESIGNS['table14_designs'][name]['protocol_drop'])
        for name in ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6')
    ]
    for name, key in (('dialogue acts', 'table16_dialogue_acts'), ('PubMed RCT', 'table17_pubmed_rct'),
                      ('CoNLL-2003', 'table19_conll2003_ner_k8')):
        models.append((other_tasks()[name], DESIGNS[key]['protocol_drop']))
    cases = 0
    wrong = [0] * 4
    for (rel, _, eta), design in models:
        probe = max(rel, key=rel.get)
        remaining = set(rel) - {probe}
        cases += 2 * len(remaining)
        corrected = {key: round(rel[key] - eta, 2) for key in remaining}
        # The protocol measures borderline labels and checks any shifted path in its final design.
        calibrated = [key for key in rel if key in remaining and key not in design.split('+')
                      and not is_borderline(corrected[key])]
        calibrated.sort(key=lambda key: abs(corrected[key] - TAU))
        for probes in range(4):
            wrong[probes] += sum(
                keep(corrected[key]) != keep(corrected[key] + shift)
                for key in calibrated[probes:] for shift in (-0.15, 0.15)
            )
    published = DESIGNS['table5_additional_probes']
    for probes, errors in enumerate(wrong):
        runs = published['runs_by_extra_probes'].get(str(probes))
        print(f'{probes} extra probes: {errors} of {cases} wrong labels' + (f', {runs} reported runs' if runs else ''))
    print(f"full retraining: {published['full_retraining_runs']} reported runs")
    print()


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
    print('4. Validation-locked cost up to the final design')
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
    print(f'5. Variance in {len(core)} settings x 3 removals: setting, removal, rest (%)')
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
    print('6. Mean absolute errors with 95% CIs over settings')
    for label, g in (('plain ablation', plain), ('control', control)):
        print(f'seven core settings, {label}: {mean(abs(x) for e in g for x in e):.3f} {cluster_ci(g)}')

    settings = []  # (sets tolerances, signed errors beyond the probe)
    for c in CHECKS:
        rel, rec, eta = c.get('Rel_singles', {}), c['Rec_singles'], c['Rec_all']
        probe = c.get('probe_key') or max(rel, key=rel.get)
        if c['keeps_param_count'] and c['shared_upstream_source'] and abs(rec[probe] - eta) <= TOL + EPS:
            settings.append((c['group'] == 'Bias, K=2', [round(rec[k] - eta, 2) for k in rec if k != probe]))
    for name, (rel, nec, eta) in other_tasks().items():
        if name != 'dialogue acts':  # already among the checks
            probe = max(rel, key=rel.get)
            settings.append((False, [round(rel[k] - nec[k] - eta, 2) for k in rel if k != probe]))
    signed = [x for _, e in settings for x in e]
    n = len(signed)
    # Two-sided normal tolerance factor for 95% of the pathways with 95% confidence (Howe).
    chi2 = (n - 1) * (1 - 2 / (9 * (n - 1)) - 1.644854 * (2 / (9 * (n - 1))) ** .5) ** 3
    k = 1.959964 * ((n - 1) * (1 + 1 / n) / chi2) ** .5
    print(f'signed errors (without skip connections): n={n}, {sum(x > 0 for x in signed)} above, {sum(x < 0 for x in signed)} below, '
          f'mean {mean(signed):+.3f}, SD {stdev(signed):.3f}, tolerance limits +-{k * stdev(signed):.3f}')
    # Skip connections are recorded by their mean and maximum absolute error over three pathways.
    skip = next(v['skip_connections'] for v in DESIGNS['table19_other_metrics_components_reported'].values()
                if 'skip_connections' in v)
    settings.append((False, [skip['control_mean']] * 3))
    for label, group in (('all accepted', settings), ('not used for the tolerances', [s for s in settings if not s[0]])):
        errs = [e for _, e in group]
        flat = [abs(x) for e in errs for x in e]
        over = sum(x > BAND + EPS for x in flat)
        print(f'{label}: {len(errs)} settings, {len(flat)} pathways, mean {mean(flat):.3f} {cluster_ci(errs)}, max {max(flat):.2f}; '
              f'beyond 0.05: {over} ({exact_ci(over, len(flat))}); beyond 0.08: 0 ({exact_ci(0, len(flat))}, '
              f'over settings {exact_ci(0, len(errs))})')
    print()


def section_settled():
    models = {n: test_scores(n)[:3] for n in ('MELD-F_K4', 'S5_K4', 'M3ED_K4', 'MELD-F_K6')} | other_tasks()
    total = right = plain = 0
    for rel, nec, eta in models.values():
        probe = max(rel, key=rel.get)
        for k in rel:
            if k != probe and not is_borderline(rel[k] - eta):
                total += 1
                right += keep(rel[k] - eta) == keep(nec[k])
                plain += keep(rel[k]) == keep(nec[k])
    print(f'7. Decisions without retraining on test scores, {len(models)} accepted models: {right} of {total} correct '
          f'(error rate {exact_ci(total - right, total)}), plain ablation {plain}\n')


def section_additive():
    print('8. Recovery of all four pathways under additive gradients: sum over pairs - (K-2) * sum over singles')
    for name in ('MELD-F_K4', 'S5_K4'):
        rel, nec, eta, _ = test_scores(name)
        pairs = sum(v['Rel'] - v['Nec'] for v in JOINT[name].values())
        singles = sum(rel[k] - nec[k] for k in rel)
        print(f'{name}: implied {pairs - (len(rel) - 2) * singles:+.2f}, measured {eta:+.2f}')


if __name__ == '__main__':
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
