from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
from sklearn.metrics import f1_score


def wf1_from_counts(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(f1_score(labels, preds, average='weighted', zero_division=0) * 100.0)


def macro_f1_from_counts(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(f1_score(labels, preds, average='macro', zero_division=0) * 100.0)


def _flatten_dialogues(dialogue_records, idx=None):
    if idx is None:
        idx = range(len(dialogue_records))
    y, p = [], []
    for i in idx:
        rec = dialogue_records[i]
        y.extend(rec['labels'])
        p.extend(rec['preds'])
    return np.asarray(y, dtype=np.int64), np.asarray(p, dtype=np.int64)


def _precompute_dialogue_stats(seed_records, n_classes):
    n_dlg = len(seed_records)
    tp = np.zeros((n_dlg, n_classes), dtype=np.float64)
    fp = np.zeros((n_dlg, n_classes), dtype=np.float64)
    fn = np.zeros((n_dlg, n_classes), dtype=np.float64)
    sup = np.zeros((n_dlg, n_classes), dtype=np.float64)
    for d, rec in enumerate(seed_records):
        y = np.asarray(rec['labels'], dtype=np.int64)
        p = np.asarray(rec['preds'], dtype=np.int64)
        for c in range(n_classes):
            yc = y == c
            pc = p == c
            tp[d, c] = np.sum(yc & pc)
            fp[d, c] = np.sum(~yc & pc)
            fn[d, c] = np.sum(yc & ~pc)
            sup[d, c] = np.sum(yc)
    return tp, fp, fn, sup


def _wf1_from_stats(stats, weights):
    tp, fp, fn, sup = stats
    tp_s = weights @ tp
    fp_s = weights @ fp
    fn_s = weights @ fn
    sup_s = weights @ sup
    denom = 2.0 * tp_s + fp_s + fn_s
    f1 = np.where(denom > 0, 2.0 * tp_s / np.maximum(denom, 1e-12), 0.0)
    return float(100.0 * np.sum(sup_s * f1) / max(sup_s.sum(), 1e-12))


def _infer_n_classes(records_by_arm):
    max_cls = 0
    for arm_seeds in records_by_arm.values():
        for seed_records in arm_seeds:
            y, p = _flatten_dialogues(seed_records)
            if y.size > 0:
                max_cls = max(max_cls, int(y.max()))
            if p.size > 0:
                max_cls = max(max_cls, int(p.max()))
    return max_cls + 1


def paired_contrast_bootstrap_ci(records_by_arm, weights, n_draws=10000, alpha=0.05, seed=42):
    arms = list(weights.keys())
    rng = np.random.RandomState(seed)
    n_seeds = len(records_by_arm[arms[0]])
    n_dlg = len(records_by_arm[arms[0]][0])
    for a in arms:
        assert len(records_by_arm[a]) == n_seeds
        assert len(records_by_arm[a][0]) == n_dlg

    n_classes = _infer_n_classes({a: records_by_arm[a] for a in arms})
    stats = {a: [_precompute_dialogue_stats(s, n_classes) for s in records_by_arm[a]] for a in arms}

    def _eval(dlg_w, seed_indices):
        total = 0.0
        for s in seed_indices:
            val = 0.0
            for a, w in weights.items():
                val += w * _wf1_from_stats(stats[a][s], dlg_w)
            total += val
        return total / float(len(seed_indices))

    ones = np.ones(n_dlg, dtype=np.float64)
    point = _eval(ones, range(n_seeds))
    diffs = np.empty(n_draws, dtype=np.float64)
    all_seeds = list(range(n_seeds))
    for k in range(n_draws):
        draws = rng.randint(0, n_dlg, size=n_dlg)
        counts = np.bincount(draws, minlength=n_dlg).astype(np.float64)
        diffs[k] = _eval(counts, all_seeds)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {'mean': float(point), 'ci_low': float(lo), 'ci_high': float(hi)}


def crossed_contrast_bootstrap_ci(records_by_arm, weights, n_draws=10000, alpha=0.05, seed=42):
    arms = list(weights.keys())
    rng = np.random.RandomState(seed)
    n_seeds = len(records_by_arm[arms[0]])
    n_dlg = len(records_by_arm[arms[0]][0])
    for a in arms:
        assert len(records_by_arm[a]) == n_seeds
        assert len(records_by_arm[a][0]) == n_dlg

    n_classes = _infer_n_classes({a: records_by_arm[a] for a in arms})
    stats = {a: [_precompute_dialogue_stats(s, n_classes) for s in records_by_arm[a]] for a in arms}

    def _eval(dlg_w, seed_indices):
        total = 0.0
        for s in seed_indices:
            val = 0.0
            for a, w in weights.items():
                val += w * _wf1_from_stats(stats[a][s], dlg_w)
            total += val
        return total / float(len(seed_indices))

    ones = np.ones(n_dlg, dtype=np.float64)
    point = _eval(ones, range(n_seeds))
    diffs = np.empty(n_draws, dtype=np.float64)
    for k in range(n_draws):
        seed_idx = rng.randint(0, n_seeds, size=n_seeds)
        dlg_draws = rng.randint(0, n_dlg, size=n_dlg)
        counts = np.bincount(dlg_draws, minlength=n_dlg).astype(np.float64)
        diffs[k] = _eval(counts, seed_idx)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {'mean': float(point), 'ci_low': float(lo), 'ci_high': float(hi)}


def paired_dialogue_bootstrap_ci(records_a, records_b, n_draws=10000, alpha=0.05, seed=42):
    return paired_contrast_bootstrap_ci(
        {'a': records_a, 'b': records_b}, {'a': 1.0, 'b': -1.0},
        n_draws=n_draws, alpha=alpha, seed=seed,
    )


def crossed_bootstrap_ci(records_a, records_b, n_draws=10000, alpha=0.05, seed=42):
    return crossed_contrast_bootstrap_ci(
        {'a': records_a, 'b': records_b}, {'a': 1.0, 'b': -1.0},
        n_draws=n_draws, alpha=alpha, seed=seed,
    )


def bonferroni_alpha(alpha=0.05, m=4):
    return alpha / float(m)


def non_inferiority_test(ci, margin=0.15):
    return {
        'margin': float(margin),
        'upper_95': float(ci['ci_high']),
        'pass': bool(ci['ci_high'] < margin),
    }


def tost_equivalence_test(ci_90, margin=0.10):
    return {
        'margin': float(margin),
        'ci_low_90': float(ci_90['ci_low']),
        'ci_high_90': float(ci_90['ci_high']),
        'pass': bool((ci_90['ci_low'] > -margin) and (ci_90['ci_high'] < margin)),
    }


def inverse_variance_pool(estimates, z=1.959963984540054):
    weights, vals = [], []
    for e in estimates:
        se = (e['ci_high'] - e['ci_low']) / (2.0 * z)
        w = 1.0 / max(se * se, 1e-12)
        weights.append(w)
        vals.append(e['mean'])
    w_sum = sum(weights)
    pooled_mean = sum(w * v for w, v in zip(weights, vals)) / w_sum
    pooled_se = 1.0 / np.sqrt(w_sum)
    return {
        'mean': float(pooled_mean),
        'ci_low': float(pooled_mean - z * pooled_se),
        'ci_high': float(pooled_mean + z * pooled_se),
    }


def compute_placement_estimands(i_off, i_on, j_off, j_on, g_off, g_on):
    g_i = i_on - i_off
    g_j = j_on - j_off
    g_g = g_on - g_off
    r_step = g_j - g_i
    e_step = g_g - g_j
    return {
        'G_I': g_i,
        'G_J': g_j,
        'G_GATE': g_g,
        'R': r_step,
        'E': e_step,
        'D_R_minus_E': r_step - e_step,
        'Delta_int': g_g - g_i,
        'Delta_0_J_I': j_off - i_off,
        'Delta_Phi_J_I': j_on - i_on,
        'Delta_Phi_G_J': g_on - j_on,
        'Delta_Phi_G_I': g_on - i_on,
    }


def compute_reliance_necessity_estimands(f_11, f_01, f_10, f_00, t_01, t_10, t_00):
    rel_a = f_11 - f_01
    rel_b = f_11 - f_10
    rel_ab = f_11 - f_00
    nec_a = f_11 - t_01
    nec_b = f_11 - t_10
    nec_ab = f_11 - t_00
    rec_a = t_01 - f_01
    rec_b = t_10 - f_10
    rec_ab = t_00 - f_00
    alone_a = t_10 - t_00
    alone_b = t_01 - t_00
    overlap_t = t_01 + t_10 - t_00 - f_11
    overlap_f = f_01 + f_10 - f_00 - f_11
    omega = rec_a + rec_b - rec_ab
    denom_gamma = rec_a + rec_b
    gamma = (rec_ab / denom_gamma) if abs(denom_gamma) > 1e-12 else float('nan')
    rec_ab_minus_mean_single = rec_ab - 0.5 * (rec_a + rec_b)

    eta_hat = rec_ab
    nec_hat_a = rel_a - eta_hat
    nec_hat_b = rel_b - eta_hat
    overlap_hat = overlap_f + eta_hat

    return {
        'Rel_a': rel_a, 'Rel_b': rel_b, 'Rel_ab': rel_ab,
        'Nec_a': nec_a, 'Nec_b': nec_b, 'Nec_ab': nec_ab,
        'Rec_a': rec_a, 'Rec_b': rec_b, 'Rec_ab': rec_ab,
        'Alone_a': alone_a, 'Alone_b': alone_b,
        'O': overlap_t, 'O_F': overlap_f,
        'Omega': omega,
        'gamma': gamma,
        'rec_ab_minus_mean_single': rec_ab_minus_mean_single,
        'eta_hat': eta_hat,
        'Nec_hat_a': nec_hat_a, 'Nec_hat_b': nec_hat_b,
        'O_hat': overlap_hat,
        'calib_err_a': nec_hat_a - nec_a,
        'calib_err_b': nec_hat_b - nec_b,
        'calib_err_O': overlap_hat - overlap_t,
    }


def calibrate_four_accounts(f_11, f_01, f_10, f_00, t_01, t_10, t_00, threshold=0.15):
    est = compute_reliance_necessity_estimands(f_11, f_01, f_10, f_00, t_01, t_10, t_00)
    eta = est['Rec_ab']
    rel_a, rel_b, rel_ab = est['Rel_a'], est['Rel_b'], est['Rel_ab']
    nec_a, nec_b, nec_ab = est['Nec_a'], est['Nec_b'], est['Nec_ab']
    o_t, o_f = est['O'], est['O_F']
    ratio = (nec_ab / rel_ab) if abs(rel_ab) > 1e-12 else 1.0
    rho_hat = (eta / rel_ab) if abs(rel_ab) > 1e-12 else 0.0

    preds = {
        'none': (rel_a, rel_b, o_f),
        'takeover': (rel_a, rel_b, o_f),
        'additive': (rel_a - 0.5 * eta, rel_b - 0.5 * eta, o_f),
        'proportional': (rel_a * ratio, rel_b * ratio, o_f * ratio),
        'shared': (rel_a - eta, rel_b - eta, o_f + eta),
    }
    omega_pred = {
        'none': 0.0,
        'takeover': est['Rec_a'] + est['Rec_b'],
        'additive': 0.0,
        'proportional': -rho_hat * o_f,
        'shared': eta,
    }
    out = {'estimands': est, 'accounts': {}}
    for acc, (ha, hb, ho) in preds.items():
        out['accounts'][acc] = {
            'Nec_hat_a': ha,
            'Nec_hat_b': hb,
            'O_hat': ho,
            'abs_err_a': abs(ha - nec_a),
            'abs_err_b': abs(hb - nec_b),
            'abs_err_O': abs(ho - o_t),
            'correct_a': bool((ha >= threshold) == (nec_a >= threshold)),
            'correct_b': bool((hb >= threshold) == (nec_b >= threshold)),
            'Omega_pred': omega_pred[acc],
        }
    return out


def fit_power_law_exponent(settings_estimands, include_both=True):
    log_rel_c, log_rec_c = [], []
    for est in settings_estimands:
        pairs = [(est['Rel_a'], est['Rec_a']), (est['Rel_b'], est['Rec_b'])]
        if include_both:
            pairs.append((est['Rel_ab'], est['Rec_ab']))
        pos = [(r, c) for r, c in pairs if r > 0 and c > 0]
        if len(pos) < 2:
            continue
        lr = np.log([p[0] for p in pos])
        lc = np.log([p[1] for p in pos])
        log_rel_c.extend((lr - lr.mean()).tolist())
        log_rec_c.extend((lc - lc.mean()).tolist())
    x = np.asarray(log_rel_c, dtype=np.float64)
    y = np.asarray(log_rec_c, dtype=np.float64)
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return {'alpha': float('nan'), 'n_points': int(x.size)}
    return {'alpha': float(np.dot(x, y) / denom), 'n_points': int(x.size)}


def evaluate_recovery_suite(settings, threshold=0.15, sweep_thresholds=None):
    if sweep_thresholds is None:
        sweep_thresholds = [round(0.12 + 0.01 * i, 2) for i in range(9)]

    per_setting = {}
    for name, cfg in settings.items():
        per_setting[name] = {
            'group': cfg.get('group', 'other_five'),
            'corpus': cfg.get('corpus', name),
            **calibrate_four_accounts(
                cfg['F_11'], cfg['F_01'], cfg['F_10'], cfg['F_00'],
                cfg['T_01'], cfg['T_10'], cfg['T_00'],
                threshold=threshold,
            ),
        }

    def _summarize(names):
        if not names:
            return {}
        summary = {}
        for acc in ('none', 'takeover', 'additive', 'proportional', 'shared'):
            errs, correct, total = [], 0, 0
            for n in names:
                ad = per_setting[n]['accounts'][acc]
                errs.extend([ad['abs_err_a'], ad['abs_err_b']])
                correct += int(ad['correct_a']) + int(ad['correct_b'])
                total += 2
            summary[acc] = {
                'mae': float(np.mean(errs)),
                'max_err': float(np.max(errs)),
                'correct': correct,
                'total': total,
            }
        return summary

    first_two = [n for n, v in per_setting.items() if v['group'] in ('first_two', 'law_found')]
    other_five = [n for n, v in per_setting.items() if v['group'] in ('other_five', 'law_checked')]
    bias_names = first_two + other_five
    whole_names = [n for n, v in per_setting.items() if v['group'] == 'whole']

    dmg_all, rec_all, dmg_s, rec_s = [], [], [], []
    for n in bias_names:
        est = per_setting[n]['estimands']
        dmg_all.extend([est['Rel_a'], est['Rel_b'], est['Rel_ab']])
        rec_all.extend([est['Rec_a'], est['Rec_b'], est['Rec_ab']])
        dmg_s.extend([est['Rel_a'], est['Rel_b']])
        rec_s.extend([est['Rec_a'], est['Rec_b']])
    r_all = float(np.corrcoef(dmg_all, rec_all)[0, 1]) if len(dmg_all) >= 2 else float('nan')
    r_single = float(np.corrcoef(dmg_s, rec_s)[0, 1]) if len(dmg_s) >= 2 else float('nan')

    bias_ests = [per_setting[n]['estimands'] for n in bias_names]
    alpha_all = fit_power_law_exponent(bias_ests, include_both=True)
    alpha_single = fit_power_law_exponent(bias_ests, include_both=False)

    sweep = {}
    for th in sweep_thresholds:
        hits, tot = 0, 0
        for n in bias_names:
            est = per_setting[n]['estimands']
            ha = est['Rel_a'] - est['Rec_ab']
            hb = est['Rel_b'] - est['Rec_ab']
            hits += int((ha >= th) == (est['Nec_a'] >= th))
            hits += int((hb >= th) == (est['Nec_b'] >= th))
            tot += 2
        sweep[f'{th:.2f}'] = {'correct': hits, 'total': tot}

    borrowed_errs, borrowed_hits, borrowed_tot = [], 0, 0
    for target in bias_names:
        t_corpus = per_setting[target]['corpus']
        donors = [per_setting[o]['estimands']['Rec_ab'] for o in bias_names if per_setting[o]['corpus'] != t_corpus]
        if not donors:
            continue
        eta_b = float(np.mean(donors))
        est = per_setting[target]['estimands']
        ha, hb = est['Rel_a'] - eta_b, est['Rel_b'] - eta_b
        borrowed_errs.extend([abs(ha - est['Nec_a']), abs(hb - est['Nec_b'])])
        borrowed_hits += int((ha >= threshold) == (est['Nec_a'] >= threshold))
        borrowed_hits += int((hb >= threshold) == (est['Nec_b'] >= threshold))
        borrowed_tot += 2

    borrowed_bias_to_whole = None
    if bias_names and whole_names:
        mean_bias_eta = float(np.mean([per_setting[n]['estimands']['Rec_ab'] for n in bias_names]))
        w_errs = []
        for n in whole_names:
            est = per_setting[n]['estimands']
            w_errs.extend([
                abs((est['Rel_a'] - mean_bias_eta) - est['Nec_a']),
                abs((est['Rel_b'] - mean_bias_eta) - est['Nec_b']),
            ])
        borrowed_bias_to_whole = {'mean_bias_eta': mean_bias_eta, 'mae_on_whole': float(np.mean(w_errs))}

    return {
        'per_setting': per_setting,
        'summaries': {
            'first_two': _summarize(first_two),
            'other_five': _summarize(other_five),
            'all_bias': _summarize(bias_names),
            'whole': _summarize(whole_names),
        },
        'damage_recovery_corr_r_all': r_all,
        'damage_recovery_corr_r_single': r_single,
        'power_law_all': alpha_all,
        'power_law_single': alpha_single,
        'shared_threshold_sweep': sweep,
        'borrowed_cross_corpus': {
            'mae': float(np.mean(borrowed_errs)) if borrowed_errs else float('nan'),
            'max_err': float(np.max(borrowed_errs)) if borrowed_errs else float('nan'),
            'correct': borrowed_hits,
            'total': borrowed_tot,
        },
        'borrowed_bias_to_whole': borrowed_bias_to_whole,
    }


def evaluate_single_seed_calibration(per_seed_settings):
    multi_errs, single_errs = [], []
    for _, cells in per_seed_settings.items():
        f_11 = np.asarray(cells['F_11'], dtype=np.float64)
        f_01 = np.asarray(cells['F_01'], dtype=np.float64)
        f_10 = np.asarray(cells['F_10'], dtype=np.float64)
        f_00 = np.asarray(cells['F_00'], dtype=np.float64)
        t_01 = np.asarray(cells['T_01'], dtype=np.float64)
        t_10 = np.asarray(cells['T_10'], dtype=np.float64)
        t_00 = np.asarray(cells['T_00'], dtype=np.float64)

        rel_a = float(np.mean(f_11 - f_01))
        rel_b = float(np.mean(f_11 - f_10))
        nec_a = float(np.mean(f_11 - t_01))
        nec_b = float(np.mean(f_11 - t_10))
        rec_ab_seeds = t_00 - f_00
        eta_mean = float(np.mean(rec_ab_seeds))

        multi_errs.extend([abs((rel_a - eta_mean) - nec_a), abs((rel_b - eta_mean) - nec_b)])
        for eta_s in rec_ab_seeds:
            single_errs.extend([abs((rel_a - float(eta_s)) - nec_a), abs((rel_b - float(eta_s)) - nec_b)])

    return {
        'multi_seed_mae': float(np.mean(multi_errs)),
        'multi_seed_max': float(np.max(multi_errs)),
        'single_seed_mae': float(np.mean(single_errs)),
        'single_seed_max': float(np.max(single_errs)),
    }


def evaluate_kpath_calibration(j_score, f_singles, t_singles, f_all, t_all, shared_keys=None):
    names = list(f_singles.keys())
    rel_all = j_score - f_all
    nec_all = j_score - t_all
    rec_all = t_all - f_all
    ratio = (nec_all / rel_all) if abs(rel_all) > 1e-12 else 1.0

    rows = {}
    errs_plain, errs_prop, errs_shared = [], [], []
    for k in names:
        rel_k = j_score - f_singles[k]
        nec_k = j_score - t_singles[k]
        rec_k = t_singles[k] - f_singles[k]
        hat_shared = rel_k - rec_all
        hat_prop = rel_k * ratio
        e_plain = abs(rel_k - nec_k)
        e_prop = abs(hat_prop - nec_k)
        e_shared = abs(hat_shared - nec_k)
        errs_plain.append(e_plain)
        errs_prop.append(e_prop)
        errs_shared.append(e_shared)
        rows[k] = {
            'damage': float(rel_k),
            'retrained_cost': float(nec_k),
            'recovery': float(rec_k),
            'corrected_cost_shared': float(hat_shared),
            'corrected_cost_prop': float(hat_prop),
            'abs_err_plain': float(e_plain),
            'abs_err_prop': float(e_prop),
            'abs_err_shared': float(e_shared),
        }

    new_vs_shared_gap = None
    if shared_keys is not None:
        shared_set = set(shared_keys)
        sh_recs = [rows[k]['recovery'] for k in names if k in shared_set]
        nw_recs = [rows[k]['recovery'] for k in names if k not in shared_set]
        if sh_recs and nw_recs:
            new_vs_shared_gap = float(np.mean(nw_recs) - np.mean(sh_recs))

    return {
        'K': len(names),
        'control': {'damage': float(rel_all), 'retrained_cost': float(nec_all), 'recovery': float(rec_all)},
        'pathways': rows,
        'mae_plain': float(np.mean(errs_plain)),
        'mae_prop': float(np.mean(errs_prop)),
        'mae_shared': float(np.mean(errs_shared)),
        'max_err_shared': float(np.max(errs_shared)),
        'mae_prop_minus_shared': float(np.mean(errs_prop) - np.mean(errs_shared)),
        'new_minus_shared_recovery': new_vs_shared_gap,
    }


def ablation_error_rule(c_j, eta):
    return -c_j * eta


def proposition1_bounds(c_j, c_s, delta, all_key=None):
    raw_bound = float(delta * sum(abs(v) for v in c_s.values()))
    cal_bound = None
    if all_key is not None:
        cal_bound = float(delta * sum(abs(v + (c_j if k == all_key else 0.0)) for k, v in c_s.items()))
    return {'raw_bias_coeff': -float(c_j), 'raw_abs_bound': raw_bound, 'calibrated_abs_bound': cal_bound}


def local_quadratic_recovery(g_a, g_b, hessian):
    ga = np.asarray(g_a, dtype=np.float64)
    gb = np.asarray(g_b, dtype=np.float64)
    h_mat = np.asarray(hessian, dtype=np.float64)
    inv_ga = np.linalg.solve(h_mat, ga)
    inv_gb = np.linalg.solve(h_mat, gb)
    r_a = 0.5 * float(np.dot(ga, inv_ga))
    r_b = 0.5 * float(np.dot(gb, inv_gb))
    cross = float(np.dot(ga, inv_gb))
    return {'R_a': r_a, 'R_b': r_b, 'cross': cross, 'R_ab_additive_grad': r_a + r_b + cross}


def carryover_and_margin(dialogue_records):
    total_e = 0
    carryover = 0
    margins = []
    for rec in dialogue_records:
        y = rec['labels']
        p = rec['preds']
        probs = rec['probs']
        spk = rec['speakers']
        for i in range(1, len(y)):
            if spk[i] != spk[i - 1] and y[i] != y[i - 1]:
                total_e += 1
                if p[i] == y[i - 1]:
                    carryover += 1
                margins.append(probs[i][y[i - 1]] - probs[i][y[i]])
    return {
        'count_E': total_e,
        'carryover_rate': float(carryover / max(total_e, 1)),
        'mean_margin': float(np.mean(margins)) if margins else 0.0,
    }


def find_matched_older_key(attn_row, speakers, query_idx):
    if query_idx < 2:
        return None
    target_mass = float(attn_row[query_idx - 1])
    q_spk = speakers[query_idx]
    best_j, best_diff = None, None
    for j in range(query_idx - 1):
        if speakers[j] != q_spk:
            diff = abs(float(attn_row[j]) - target_mass)
            if best_diff is None or diff < best_diff:
                best_diff = diff
                best_j = j
    return best_j


def mask_key_delta_h(h_i, v_j, attn_ij):
    a = float(attn_ij)
    if a >= 1.0 - 1e-12:
        return np.zeros_like(h_i, dtype=np.float64)
    return (a / (1.0 - a)) * (np.asarray(h_i, dtype=np.float64) - np.asarray(v_j, dtype=np.float64))


def older_key_contrast(c_input_older, c_input_prev, c_gate_older, c_gate_prev):
    return (c_input_older - c_input_prev) - (c_gate_older - c_gate_prev)


def bias_switch_repair_rates(records_zero, records_phi):
    assert len(records_zero) == len(records_phi)
    total = 0
    corrected = 0
    broken = 0
    for r0, r1 in zip(records_zero, records_phi):
        for yt, pred0, pred1 in zip(r0['labels'], r0['preds'], r1['preds']):
            total += 1
            c0 = pred0 == yt
            c1 = pred1 == yt
            if (not c0) and c1:
                corrected += 1
            elif c0 and (not c1):
                broken += 1
    denom = max(total, 1)
    return {
        'total_turns': total,
        'corrected_pct': float(100.0 * corrected / denom),
        'broken_pct': float(100.0 * broken / denom),
        'net_gain_pct': float(100.0 * (corrected - broken) / denom),
    }


def branch_stability_bound(candidates, w_g, delta_h):
    candidates = np.asarray(candidates, dtype=np.float64)
    w_g = np.asarray(w_g, dtype=np.float64)
    delta_h = np.asarray(delta_h, dtype=np.float64)
    n_exp = candidates.shape[0]
    d_x = 0.0
    for k in range(n_exp):
        for l in range(k + 1, n_exp):
            d_x = max(d_x, float(np.linalg.norm(candidates[k] - candidates[l])))
    d_logits = delta_h @ w_g
    varrho = float(np.max(d_logits) - np.min(d_logits))
    return float(d_x * np.tanh(varrho / 4.0))


def feasibility_certificate_exact(logit_margins, pi=None, lam=None):
    n_exp = len(logit_margins)
    n_rivals = len(logit_margins[0])
    gamma = [[Fraction(str(float(logit_margins[i][j]))) for j in range(n_rivals)] for i in range(n_exp)]
    result = {'primal_certified_positive': False, 'dual_certified_nonpositive': False}
    if pi is not None:
        pi_q = [Fraction(str(max(0.0, float(v)))) for v in pi]
        s_pi = sum(pi_q)
        if s_pi > 0:
            pi_q = [v / s_pi for v in pi_q]
            primal_min = min(sum(pi_q[i] * gamma[i][j] for i in range(n_exp)) for j in range(n_rivals))
            result['primal_exact_lower'] = float(primal_min)
            result['primal_certified_positive'] = bool(primal_min > 0)
    if lam is not None:
        lam_q = [Fraction(str(max(0.0, float(v)))) for v in lam]
        s_lam = sum(lam_q)
        if s_lam > 0:
            lam_q = [v / s_lam for v in lam_q]
            dual_max = max(sum(gamma[i][j] * lam_q[j] for j in range(n_rivals)) for i in range(n_exp))
            result['dual_exact_upper'] = float(dual_max)
            result['dual_certified_nonpositive'] = bool(dual_max <= 0)
    return result


def feasibility_certificate(logit_margins, verify_exact=True):
    gamma = np.asarray(logit_margins, dtype=np.float64)
    n_exp, n_rivals = gamma.shape
    c_obj = np.zeros(n_exp + 1, dtype=np.float64)
    c_obj[-1] = -1.0
    a_ub = np.hstack([-gamma.T, np.ones((n_rivals, 1), dtype=np.float64)])
    b_ub = np.zeros(n_rivals, dtype=np.float64)
    a_eq = np.zeros((1, n_exp + 1), dtype=np.float64)
    a_eq[0, :n_exp] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, 1.0)] * n_exp + [(None, None)]
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method='highs')
    if not res.success:
        return {'rho_star': float('nan'), 'feasible': False, 'pi': None, 'status': res.message}
    pi = res.x[:n_exp]
    rho = float(res.x[-1])
    lam = None
    if getattr(res, 'ineqlin', None) is not None and res.ineqlin.marginals is not None:
        m = np.maximum(-np.asarray(res.ineqlin.marginals, dtype=np.float64), 0.0)
        if m.sum() > 0:
            lam = (m / m.sum()).tolist()
    out = {
        'rho_star': rho,
        'feasible': bool(rho > 1e-9),
        'pi': pi.tolist(),
        'lambda': lam,
        'status': res.message,
    }
    if verify_exact:
        out['exact_certificate'] = feasibility_certificate_exact(gamma, pi=pi, lam=lam)
        if out['exact_certificate']['primal_certified_positive']:
            out['feasible'] = True
        elif out['exact_certificate']['dual_certified_nonpositive']:
            out['feasible'] = False
    return out


def _standardize_cm_wf1(cm, target_shares):
    row_sums = cm.sum(axis=1, keepdims=True)
    norm_cm = np.where(row_sums > 0, cm / np.maximum(row_sums, 1e-12), 0.0)
    scaled = norm_cm * target_shares[:, None]
    tp = np.diag(scaled)
    fp = scaled.sum(axis=0) - tp
    fn = scaled.sum(axis=1) - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)
    return float(100.0 * np.sum(target_shares * f1))


def bayesian_bootstrap_standardized_ci(cm_a_by_seed, cm_b_by_seed, target_shares, n_draws=10000, alpha=0.05, seed=42):
    rng = np.random.RandomState(seed)
    n_seeds, n_dlg, _, _ = cm_a_by_seed.shape
    target_shares = np.asarray(target_shares, dtype=np.float64)
    ones = np.ones(n_dlg, dtype=np.float64)
    point = float(np.mean([
        _standardize_cm_wf1(np.tensordot(ones, cm_a_by_seed[s], axes=(0, 0)), target_shares)
        - _standardize_cm_wf1(np.tensordot(ones, cm_b_by_seed[s], axes=(0, 0)), target_shares)
        for s in range(n_seeds)
    ]))
    diffs = np.empty(n_draws, dtype=np.float64)
    for k in range(n_draws):
        w = rng.exponential(scale=1.0, size=n_dlg)
        w = w / w.sum()
        diffs[k] = np.mean([
            _standardize_cm_wf1(np.tensordot(w, cm_a_by_seed[s], axes=(0, 0)), target_shares)
            - _standardize_cm_wf1(np.tensordot(w, cm_b_by_seed[s], axes=(0, 0)), target_shares)
            for s in range(n_seeds)
        ])
    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {'mean': point, 'ci_low': float(lo), 'ci_high': float(hi)}
