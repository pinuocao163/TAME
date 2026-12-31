import json
import pickle
import numpy as np
from sklearn.metrics import f1_score


def wf1_from_counts(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(f1_score(labels, preds, average='weighted', zero_division=0) * 100.0)


def macro_f1_from_counts(labels, preds):
    if len(labels) == 0:
        return 0.0
    return float(f1_score(labels, preds, average='macro', zero_division=0) * 100.0)


def _extract_bio_spans(tag_seq):
    found = set()
    start, active = 0, ''
    for pos, label in enumerate([*tag_seq, 'O']):
        prefix, _, entity = label.partition('-')
        if prefix == 'I' and entity == active:
            continue
        if active:
            found.add((start, pos, active))
        start, active = pos, entity
    return found


def _group_entity_sentences(records):
    """Join windowed NER records into whole-sentence records ordered by sentence ID."""
    sentences = {}
    for idx, record in enumerate(records):
        rec_id = record.get('id', idx)
        if isinstance(rec_id, (tuple, list)) and len(rec_id) == 2:
            sentence, start = rec_id[0], rec_id[1]
        else:
            sentence, start = rec_id, 0
        key = str(sentence)
        win_map = sentences.setdefault(key, {})
        if start in win_map:
            raise ValueError(f'Duplicate window offset {start!r} for sentence {key!r}')
        win_map[start] = record
    grouped = []
    for key in sorted(sentences):
        gold, pred = [], []
        for _, record in sorted(sentences[key].items()):
            gold.extend(record['labels'])
            pred.extend(record['preds'])
        grouped.append({'id': key, 'labels': gold, 'preds': pred})
    return grouped


def entity_f1_from_windows(records, label_names):
    """Micro F1 of exact BIO spans, joining the windows of each original sentence."""
    tp = gold_n = pred_n = 0
    for rec in _group_entity_sentences(records):
        gold = _extract_bio_spans([label_names[i] for i in rec['labels']])
        pred = _extract_bio_spans([label_names[i] for i in rec['preds']])
        tp += len(gold & pred)
        gold_n += len(gold)
        pred_n += len(pred)
    return 200.0 * tp / (gold_n + pred_n) if gold_n + pred_n else 0.0


def _precompute_entity_stats(seed_records, label_names):
    """Extract per-sentence exact BIO span (tp, gold_n, pred_n) arrays."""
    n_sent = len(seed_records)
    tp = np.zeros(n_sent, dtype=np.float64)
    gold_n = np.zeros(n_sent, dtype=np.float64)
    pred_n = np.zeros(n_sent, dtype=np.float64)
    for d, rec in enumerate(seed_records):
        if 'labels' not in rec or 'preds' not in rec:
            raise ValueError('Entity-level F1 requires token-level labels and preds (not confusion matrices)')
        gold = _extract_bio_spans([label_names[i] for i in rec['labels']])
        pred = _extract_bio_spans([label_names[i] for i in rec['preds']])
        tp[d] = len(gold & pred)
        gold_n[d] = len(gold)
        pred_n[d] = len(pred)
    return tp, gold_n, pred_n


def _entity_f1_from_stats(stats, weights):
    tp, gold_n, pred_n = stats
    tp_s = float(weights @ tp)
    denom = float(weights @ gold_n + weights @ pred_n)
    return (200.0 * tp_s / denom) if denom > 0.0 else 0.0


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
    """Extract per-dialogue (tp, fp, fn, sup) arrays from either raw dialogue records or confusion matrices."""
    if isinstance(seed_records, dict) and 'confusion_matrices' in seed_records:
        dlg_map = seed_records['confusion_matrices']
        dlg_ids = sorted(dlg_map.keys())
        n_dlg = len(dlg_ids)
        tp = np.zeros((n_dlg, n_classes), dtype=np.float64)
        fp = np.zeros((n_dlg, n_classes), dtype=np.float64)
        fn = np.zeros((n_dlg, n_classes), dtype=np.float64)
        sup = np.zeros((n_dlg, n_classes), dtype=np.float64)
        for d, did in enumerate(dlg_ids):
            cm = np.asarray(dlg_map[did], dtype=np.float64)
            diag = np.diag(cm)
            tp[d] = diag
            fp[d] = cm.sum(axis=0) - diag
            fn[d] = cm.sum(axis=1) - diag
            sup[d] = cm.sum(axis=1)
        return tp, fp, fn, sup

    n_dlg = len(seed_records)
    tp = np.zeros((n_dlg, n_classes), dtype=np.float64)
    fp = np.zeros((n_dlg, n_classes), dtype=np.float64)
    fn = np.zeros((n_dlg, n_classes), dtype=np.float64)
    sup = np.zeros((n_dlg, n_classes), dtype=np.float64)
    for d, rec in enumerate(seed_records):
        if 'cm' in rec:
            cm = np.asarray(rec['cm'], dtype=np.float64)
            diag = np.diag(cm)
            tp[d] = diag
            fp[d] = cm.sum(axis=0) - diag
            fn[d] = cm.sum(axis=1) - diag
            sup[d] = cm.sum(axis=1)
            continue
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


def _exported_dialogue_records(entry):
    subsets = entry.get('subset_confusion_matrices', {})
    return [
        {'id': key, 'cm': cm, 'subset_cms': subsets.get(key, {})}
        for key, cm in sorted(entry['confusion_matrices'].items())
    ]


def load_arm_records(paths):
    """Load per-seed dialogue records from either `*_dialogues.pk` files or an exported `confusion_matrices.json`."""
    if isinstance(paths, (str, bytes)):
        paths = [paths]
    out = []
    for p in paths:
        if str(p).lower().endswith('.json'):
            with open(p, 'r', encoding='utf-8') as f:
                payload = json.load(f)
            if 'confusion_matrices' in payload:
                out.append(_exported_dialogue_records(payload))
            elif 'seeds' in payload:
                for s_key in sorted(payload['seeds'].keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
                    out.append(_exported_dialogue_records(payload['seeds'][s_key]))
            else:
                out.append(payload)
        else:
            with open(p, 'rb') as f:
                out.append(pickle.load(f))
    return out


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
            if isinstance(seed_records, dict) and 'confusion_matrices' in seed_records:
                first_cm = next(iter(seed_records['confusion_matrices'].values()))
                max_cls = max(max_cls, len(first_cm) - 1)
                continue
            if seed_records and isinstance(seed_records[0], dict) and 'cm' in seed_records[0]:
                max_cls = max(max_cls, len(seed_records[0]['cm']) - 1)
                continue
            y, p = _flatten_dialogues(seed_records)
            if y.size > 0:
                max_cls = max(max_cls, int(y.max()))
            if p.size > 0:
                max_cls = max(max_cls, int(p.max()))
    return max_cls + 1


def _num_dialogues(seed_records):
    if isinstance(seed_records, dict) and 'confusion_matrices' in seed_records:
        return len(seed_records['confusion_matrices'])
    return len(seed_records)


def align_dialogue_records(records_by_arm):
    """Align every arm in matching dialogue order for each seed before paired resampling.

    Within each seed, every arm must contain the exact same dialogue IDs (paired across arms).
    Across seeds, dialogue IDs may either be identical (fixed test/validation splits) or differ
    per seed (e.g., IEMOCAP 108/12 and MELD-P 1,037/115 per-seed validation splits; Appendix B.1).
    """
    first_arm = next(iter(records_by_arm.values()))
    if not first_arm:
        raise ValueError('Paired comparisons require at least one seed and one dialogue')
    n_seeds = len(first_arm)
    for arm, seeds in records_by_arm.items():
        if len(seeds) != n_seeds:
            raise ValueError(f'Arm {arm!r} has a different seed count')
    aligned = {arm: [] for arm in records_by_arm}
    uses_ids = None
    positional_n_dialogues = None
    for s in range(n_seeds):
        expected_ids_s = None
        expected_len_s = None
        for arm, seeds in records_by_arm.items():
            records = seeds[s]
            if isinstance(records, dict) and 'confusion_matrices' in records:
                records = [{'id': key, 'cm': cm} for key, cm in records['confusion_matrices'].items()]
            n_cur = len(records)
            if n_cur == 0:
                raise ValueError('Paired comparisons require at least one seed and one dialogue')
            if expected_len_s is None:
                expected_len_s = n_cur
            elif n_cur != expected_len_s:
                raise ValueError(f'Arm {arm!r} has a different dialogue count on seed index {s}')
            ids = [str(record['id']) for record in records if 'id' in record]
            if uses_ids is None:
                uses_ids = bool(ids)
            if uses_ids:
                if len(ids) != n_cur:
                    raise ValueError(f'Arm {arm!r} has missing dialogue IDs on seed index {s}')
                by_id = dict(zip(ids, records))
                if len(by_id) != n_cur:
                    raise ValueError(f'Arm {arm!r} has duplicate dialogue IDs on seed index {s}')
                if expected_ids_s is None:
                    expected_ids_s = sorted(by_id)
                elif set(by_id) != set(expected_ids_s):
                    raise ValueError(f'Arm {arm!r} has different dialogue IDs on seed index {s}')
                records = [by_id[key] for key in expected_ids_s]
            else:
                if ids:
                    raise ValueError('Provide dialogue IDs in every arm or supply identical positional ordering')
                if positional_n_dialogues is None:
                    positional_n_dialogues = n_cur
                elif n_cur != positional_n_dialogues:
                    raise ValueError('Positional alignment without dialogue IDs requires identical dialogue counts across seeds')
            aligned[arm].append(records)
    return aligned


def _build_dialogue_union_index(aligned_arms):
    """Return (n_union, seed_union_indices, shared_across_seeds) for whole-unit bootstrap resampling.

    When every seed shares the exact same dialogue IDs, returns (n_dlg, None, True) so bootstrap
    draws use one shared count vector across all arms and seeds. When validation splits vary per
    seed (e.g., IEMOCAP 108/12 per seed), returns the sorted union of unique dialogue IDs across
    seeds and per-seed index arrays into that union so every shared dialogue still receives the
    exact same bootstrap multiplicity across all arms and seeds.
    """
    first_arm = next(iter(aligned_arms.values()))
    n_seeds = len(first_arm)
    seed_ids = [
        [str(rec['id']) for rec in recs] if (recs and 'id' in recs[0]) else None
        for recs in first_arm
    ]
    if all(ids is None for ids in seed_ids):
        return len(first_arm[0]), None, True
    if any(ids is None for ids in seed_ids):
        raise ValueError('Provide dialogue IDs in every seed or omit them everywhere')
    if all(ids == seed_ids[0] for ids in seed_ids[1:]):
        return len(seed_ids[0]), None, True
    union_ids = sorted({uid for ids in seed_ids for uid in ids})
    id_to_pos = {uid: idx for idx, uid in enumerate(union_ids)}
    seed_union_indices = [
        np.asarray([id_to_pos[uid] for uid in ids], dtype=np.int64)
        for ids in seed_ids
    ]
    return len(union_ids), seed_union_indices, False


def _draw_union_counts(rng, n_union, seed_union_indices, active_seeds):
    """Sample whole-unit multiplicities over the dialogue union, ensuring every active seed is non-empty."""
    unique_active = set(active_seeds)
    for _ in range(128):
        draws = rng.randint(0, n_union, size=n_union)
        counts = np.bincount(draws, minlength=n_union).astype(np.float64)
        if all(counts[seed_union_indices[s]].sum() > 0.0 for s in unique_active):
            return counts
    # Fallback only for degenerate cases (e.g., 1-dialogue seed in a huge union): ensure positive mass per seed.
    draws = rng.randint(0, n_union, size=n_union)
    counts = np.bincount(draws, minlength=n_union).astype(np.float64)
    for s in unique_active:
        idx = seed_union_indices[s]
        if counts[idx].sum() == 0.0:
            counts[idx[rng.randint(0, len(idx))]] = 1.0
    return counts


def _prepare_metric_records_and_stats(records_by_arm, metric='wf1', label_names=None):
    """Align arms and precompute per-unit sufficient statistics for W-F1 or sentence-level entity F1."""
    if metric not in ('wf1', 'entity_f1'):
        raise ValueError(f'Unsupported bootstrap metric: {metric!r}')
    if metric == 'entity_f1':
        if not label_names:
            raise ValueError('metric="entity_f1" requires label_names (BIO tag strings ordered by label ID)')
        grouped = {
            arm: [_group_entity_sentences(seed_recs) for seed_recs in seeds]
            for arm, seeds in records_by_arm.items()
        }
        aligned = align_dialogue_records(grouped)
        stats = {
            arm: [_precompute_entity_stats(seed_recs, label_names) for seed_recs in seeds]
            for arm, seeds in aligned.items()
        }
        score_fn = _entity_f1_from_stats
    else:
        aligned = align_dialogue_records(records_by_arm)
        n_classes = _infer_n_classes(aligned)
        stats = {
            arm: [_precompute_dialogue_stats(seed_recs, n_classes) for seed_recs in seeds]
            for arm, seeds in aligned.items()
        }
        score_fn = _wf1_from_stats
    return aligned, stats, score_fn


def paired_contrast_bootstrap_ci(
    records_by_arm, weights, n_draws=10000, alpha=0.05, seed=42, metric='wf1', label_names=None
):
    """Paired whole-dialogue (or whole-sentence for entity_f1) bootstrap CI (10,000 draws, Appendix B.2)."""
    arms = list(weights.keys())
    aligned, stats, score_fn = _prepare_metric_records_and_stats(
        {a: records_by_arm[a] for a in arms}, metric=metric, label_names=label_names
    )
    rng = np.random.RandomState(seed)
    n_seeds = len(aligned[arms[0]])
    n_union, seed_union_indices, shared_across_seeds = _build_dialogue_union_index(aligned)

    def _eval(u_weights, seed_indices):
        total = 0.0
        for s in seed_indices:
            w_s = u_weights if shared_across_seeds else u_weights[seed_union_indices[s]]
            val = 0.0
            for a, w in weights.items():
                val += w * score_fn(stats[a][s], w_s)
            total += val
        return total / float(len(seed_indices))

    ones = np.ones(n_union, dtype=np.float64)
    all_seeds = list(range(n_seeds))
    point = _eval(ones, all_seeds)
    diffs = np.empty(n_draws, dtype=np.float64)
    for k in range(n_draws):
        if shared_across_seeds:
            draws = rng.randint(0, n_union, size=n_union)
            counts = np.bincount(draws, minlength=n_union).astype(np.float64)
        else:
            counts = _draw_union_counts(rng, n_union, seed_union_indices, all_seeds)
        diffs[k] = _eval(counts, all_seeds)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    se = float(np.std(diffs, ddof=1)) if n_draws > 1 else 0.0
    return {'mean': float(point), 'ci_low': float(lo), 'ci_high': float(hi), 'se': se}


def crossed_contrast_bootstrap_ci(
    records_by_arm, weights, n_draws=10000, alpha=0.05, seed=42, metric='wf1', label_names=None
):
    """Crossed bootstrap CI resampling both dialogues/sentences and seed indices independently (Appendix B.2)."""
    arms = list(weights.keys())
    aligned, stats, score_fn = _prepare_metric_records_and_stats(
        {a: records_by_arm[a] for a in arms}, metric=metric, label_names=label_names
    )
    rng = np.random.RandomState(seed)
    n_seeds = len(aligned[arms[0]])
    n_union, seed_union_indices, shared_across_seeds = _build_dialogue_union_index(aligned)

    def _eval(u_weights, seed_indices):
        total = 0.0
        for s in seed_indices:
            w_s = u_weights if shared_across_seeds else u_weights[seed_union_indices[s]]
            val = 0.0
            for a, w in weights.items():
                val += w * score_fn(stats[a][s], w_s)
            total += val
        return total / float(len(seed_indices))

    ones = np.ones(n_union, dtype=np.float64)
    point = _eval(ones, range(n_seeds))
    diffs = np.empty(n_draws, dtype=np.float64)
    for k in range(n_draws):
        seed_idx = rng.randint(0, n_seeds, size=n_seeds)
        if shared_across_seeds:
            dlg_draws = rng.randint(0, n_union, size=n_union)
            counts = np.bincount(dlg_draws, minlength=n_union).astype(np.float64)
        else:
            counts = _draw_union_counts(rng, n_union, seed_union_indices, seed_idx)
        diffs[k] = _eval(counts, seed_idx)

    lo, hi = np.percentile(diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    se = float(np.std(diffs, ddof=1)) if n_draws > 1 else 0.0
    return {'mean': float(point), 'ci_low': float(lo), 'ci_high': float(hi), 'se': se}


def paired_dialogue_bootstrap_ci(
    records_a, records_b, n_draws=10000, alpha=0.05, seed=42, metric='wf1', label_names=None
):
    return paired_contrast_bootstrap_ci(
        {'a': records_a, 'b': records_b}, {'a': 1.0, 'b': -1.0},
        n_draws=n_draws, alpha=alpha, seed=seed, metric=metric, label_names=label_names,
    )


def crossed_bootstrap_ci(
    records_a, records_b, n_draws=10000, alpha=0.05, seed=42, metric='wf1', label_names=None
):
    return crossed_contrast_bootstrap_ci(
        {'a': records_a, 'b': records_b}, {'a': 1.0, 'b': -1.0},
        n_draws=n_draws, alpha=alpha, seed=seed, metric=metric, label_names=label_names,
    )


def bonferroni_alpha(alpha=0.05, m=4):
    return alpha / float(m)


def non_inferiority_test(ci, margin=0.15):
    """Non-inferiority test: upper limit of 95% CI < margin (default 0.15, Section 5.1 & Appendix C.1)."""
    return {
        'margin': float(margin),
        'upper_95': float(ci['ci_high']),
        'pass': bool(ci['ci_high'] < margin),
    }


def tost_equivalence_test(ci_90, margin=0.10):
    """Two one-sided equivalence test: 90% CI strictly within [-margin, +margin] (Table 11b & Table 16)."""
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
    """Placement bias gains and step contrasts R and E (Eq. 16 & Appendix C.1)."""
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
        'Delta_0': g_off - i_off,
        'Delta_Phi': g_on - i_on,
        'Delta_int': g_g - g_i,
        'Delta_0_J_I': j_off - i_off,
        'Delta_Phi_J_I': j_on - i_on,
        'Delta_Phi_G_J': g_on - j_on,
        'Delta_Phi_G_I': g_on - i_on,
        'Nec_experts_whole': j_on - g_on,
    }


def compute_reliance_necessity_estimands(f_11, f_01, f_10, f_00, t_01, t_10, t_00):
    """Reliance, necessity, recovery, redundancy O (control, probe, and pooled estimates), Omega, and gamma."""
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
    overlap_t = nec_ab - nec_a - nec_b
    overlap_f = rel_ab - rel_a - rel_b
    omega = rec_a + rec_b - rec_ab
    denom_gamma = rec_a + rec_b
    gamma = (rec_ab / denom_gamma) if abs(denom_gamma) > 1e-12 else float('nan')
    rec_ab_minus_mean_single = rec_ab - 0.5 * (rec_a + rec_b)

    probe_key = 'a' if rel_a >= rel_b else 'b'
    rec_probe = rec_a if probe_key == 'a' else rec_b
    eta_hat = rec_ab
    eta_pool = 0.5 * (rec_ab + rec_probe)
    nec_hat_a = rel_a - eta_hat
    nec_hat_b = rel_b - eta_hat
    nec_pool_a = rel_a - eta_pool
    nec_pool_b = rel_b - eta_pool

    overlap_hat_all = overlap_f + eta_hat
    overlap_hat_probe = overlap_f + rec_probe
    overlap_hat_pool = overlap_f + eta_pool

    return {
        'Rel_a': rel_a, 'Rel_b': rel_b, 'Rel_ab': rel_ab,
        'Nec_a': nec_a, 'Nec_b': nec_b, 'Nec_ab': nec_ab,
        'Rec_a': rec_a, 'Rec_b': rec_b, 'Rec_ab': rec_ab,
        'Alone_a': alone_a, 'Alone_b': alone_b,
        'O': overlap_t, 'O_F': overlap_f,
        'Omega': omega,
        'gamma': gamma,
        'rec_ab_minus_mean_single': rec_ab_minus_mean_single,
        'probe_key': probe_key,
        'rec_probe': rec_probe,
        'probe_gap': abs(rec_probe - rec_ab),
        'eta_hat': eta_hat,
        'eta_pool': eta_pool,
        'Nec_hat_a': nec_hat_a, 'Nec_hat_b': nec_hat_b,
        'Nec_pool_a': nec_pool_a, 'Nec_pool_b': nec_pool_b,
        'O_hat': overlap_hat_all,
        'O_hat_all': overlap_hat_all,
        'O_hat_probe': overlap_hat_probe,
        'O_hat_pool': overlap_hat_pool,
        'calib_err_a': nec_hat_a - nec_a,
        'calib_err_b': nec_hat_b - nec_b,
        'calib_err_O': overlap_hat_all - overlap_t,
        'calib_err_O_all': overlap_hat_all - overlap_t,
        'calib_err_O_probe': overlap_hat_probe - overlap_t,
        'calib_err_O_pool': overlap_hat_pool - overlap_t,
    }


def calibrate_four_accounts(
    f_11, f_01, f_10, f_00, t_01, t_10, t_00, threshold=0.15, fixed_offset=0.20
):
    """Compare the recovery accounts, calibration errors, and redundancy estimators."""
    est = compute_reliance_necessity_estimands(f_11, f_01, f_10, f_00, t_01, t_10, t_00)
    eta = est['Rec_ab']
    rec_probe = est['rec_probe']
    eta_pool = est['eta_pool']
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
        'fixed_offset': (rel_a - fixed_offset, rel_b - fixed_offset, o_f + fixed_offset),
        'probe': (rel_a - rec_probe, rel_b - rec_probe, o_f + rec_probe),
        'shared': (rel_a - eta, rel_b - eta, o_f + eta),
        'pooled': (rel_a - eta_pool, rel_b - eta_pool, o_f + eta_pool),
    }
    omega_pred = {
        'none': 0.0,
        'takeover': est['Rec_a'] + est['Rec_b'],
        'additive': 0.0,
        'proportional': -rho_hat * o_f,
        'fixed_offset': float(fixed_offset),
        'probe': rec_probe,
        'shared': eta,
        'pooled': eta_pool,
    }
    out = {'estimands': est, 'accounts': {}}
    for acc, (ha, hb, ho) in preds.items():
        sa = ha - nec_a
        sb = hb - nec_b
        out['accounts'][acc] = {
            'Nec_hat_a': ha,
            'Nec_hat_b': hb,
            'O_hat': ho,
            'signed_err_a': sa,
            'signed_err_b': sb,
            'abs_err_a': abs(sa),
            'abs_err_b': abs(sb),
            'abs_err_O': abs(ho - o_t),
            'correct_a': bool((ha >= threshold) == (nec_a >= threshold)),
            'correct_b': bool((hb >= threshold) == (nec_b >= threshold)),
            'Omega_pred': omega_pred[acc],
        }
    return out


def fit_power_law_exponent(settings_estimands, include_both=False):
    """Fit Rec(S) = kappa * Rel(S)^chi via within-setting log-log least squares (Appendix D.2)."""
    log_rel_c, log_rec_c = [], []
    for est in settings_estimands:
        pairs = [(est['Rel_a'], est['Rec_a']), (est['Rel_b'], est['Rec_b'])]
        if include_both:
            pairs.append((est['Rel_ab'], est['Rec_ab']))
        pos = [(r, c) for r, c in pairs if r is not None and c is not None and r > 0 and c > 0]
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
        return {'chi': float('nan'), 'alpha': float('nan'), 'n_points': int(x.size)}
    chi = float(np.dot(x, y) / denom)
    return {'chi': chi, 'alpha': chi, 'n_points': int(x.size)}


def check_calibration_protocol(
    rel_singles,
    rec_all=None,
    rec_singles=None,
    rec_probe=None,
    keeps_param_count=True,
    shared_upstream_source=True,
    probe_threshold=0.08,
    borderline_band=(0.10, 0.20),
    n_seeds=5,
    probe_key=None,
    reference_offset=None,
    use_prior_as_offset=False,
    pathway_se=None,
):
    """Two-part calibration check and failure-inclusive run-budget protocol (Section 4.4, Algorithm 1, Tables 12 and 15).

    Supports fixed borderline bands (default [0.10, 0.20], half-width 0.05) and Algorithm 1's
    noise-aware adaptive band w_k = max(0.05, s_hat_k) when per-pathway paired bootstrap
    standard errors `pathway_se` are supplied.

    Run-budget accounting (excluding the shared intact model, probe-first default):
      - Structural check fails: reject before training probe/control -> K models.
      - Structural check passes and validation prior reference_offset is given, with
        |Rec(k*) - reference_offset| > probe_threshold: reject immediately at the probe,
        skipping the all-off control -> K models.
      - Structural check passes, probe proceeds to all-off control, and |Rec(k*) - Rec(S_all)| > probe_threshold:
        control + probe were trained; reusing the probe and retraining the remaining K - 1 pathways -> K + 1 models.
      - Both checks pass: all-off control + probe + borderline non-probe pathways -> 2 + n_borderline models.
    """
    if len(rel_singles) < 2:
        raise ValueError('Calibration requires at least two pathways')
    if use_prior_as_offset and reference_offset is None:
        raise ValueError('Prior-as-offset calibration requires a corpus prior')

    reasons = []
    if not keeps_param_count:
        reasons.append('parameters')
    if not shared_upstream_source:
        reasons.append('source')
    structural_pass = len(reasons) == 0
    structural_status = 'pass' if structural_pass else '+'.join(reasons)

    known_reliance = {key: float(value) for key, value in rel_singles.items() if value is not None}
    if probe_key is None:
        if len(known_reliance) != len(rel_singles):
            raise ValueError('Incomplete reliance summaries require the reported probe key')
        probe_key = max(known_reliance, key=known_reliance.get)
    elif probe_key not in rel_singles:
        raise ValueError(f'Unknown probe pathway {probe_key!r}')
    if rec_probe is None and rec_singles is not None:
        rec_probe = rec_singles.get(probe_key)
    has_probe_data = rec_all is not None and rec_probe is not None
    reference_gap = (abs(float(rec_probe) - float(reference_offset))
                     if rec_probe is not None and reference_offset is not None else None)
    early_reject = bool(structural_pass and reference_gap is not None
                        and reference_gap > float(probe_threshold) + 1e-12)
    if structural_pass and (rec_probe is None or not (has_probe_data or early_reject or use_prior_as_offset)):
        needed = 'recovery' if use_prior_as_offset else 'rec_all and recovery'
        raise ValueError(f'Provide {needed} for probe {probe_key!r}')
    rec_probe = float(rec_probe) if rec_probe is not None else None
    rec_all = float(rec_all) if rec_all is not None else None

    probe_gap = abs(rec_probe - rec_all) if has_probe_data else None
    if use_prior_as_offset:
        probe_pass = reference_gap <= float(probe_threshold) + 1e-12 if reference_gap is not None else None
    else:
        probe_pass = probe_gap <= float(probe_threshold) + 1e-12 if has_probe_data else None
    accepted = bool(structural_pass and probe_pass and not early_reject)

    eta_control = rec_all
    offset_used = reference_offset if use_prior_as_offset else eta_control
    eta_pool = 0.5 * (rec_all + rec_probe) if has_probe_data else None
    cal_control = {k: v - eta_control for k, v in known_reliance.items()} if rec_all is not None else {}
    cal_pooled = {k: v - eta_pool for k, v in known_reliance.items()} if has_probe_data else {}
    calibrated = {k: v - offset_used for k, v in known_reliance.items()} if offset_used is not None else {}

    lo, hi = float(borderline_band[0]), float(borderline_band[1])
    band_center, band_half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    half_widths = {
        k: max(band_half, float(pathway_se.get(k, 0.0))) if pathway_se else band_half
        for k in calibrated
    }
    borderline = (
        [k for k, v in calibrated.items() if k != probe_key and abs(v - band_center) <= half_widths[k] + 1e-9]
        if accepted
        else []
    )

    k_count = len(rel_singles)
    all_retrain_models = k_count
    all_retrain_runs = k_count * int(n_seeds)
    if not structural_pass or early_reject:
        # Neither rejection needs the all-off control.
        protocol_models = k_count
        retrain_individually = list(rel_singles.keys())
        control_trained = False
    elif not probe_pass:
        # Structural check passed, so control + probe were trained; probe fails -> fall back to all K pathways
        # (reusing the probe), so total trained models = 1 (control) + K (single pathways) = K + 1.
        protocol_models = k_count + 1
        retrain_individually = list(rel_singles.keys())
        control_trained = True
    elif set(rel_singles).difference(calibrated, {probe_key}):
        # Published recoveries can establish acceptance without identifying borderline costs.
        borderline = protocol_models = retrain_individually = None
        control_trained = not use_prior_as_offset
    else:
        control_trained = not use_prior_as_offset
        protocol_models = 1 + int(control_trained) + len(borderline)
        retrain_individually = [probe_key] + list(borderline)
    protocol_runs = protocol_models * int(n_seeds) if protocol_models is not None else None

    return {
        'K': k_count,
        'structural_check': structural_status,
        'structural_pass': structural_pass,
        'keeps_param_count': bool(keeps_param_count),
        'shared_upstream_source': bool(shared_upstream_source),
        'probe_key': probe_key,
        'probe_damage': known_reliance.get(probe_key),
        'rec_probe': rec_probe,
        'rec_all': rec_all,
        'probe_gap': probe_gap,
        'probe_threshold': float(probe_threshold),
        'probe_pass': probe_pass,
        'reference_probe_gap': reference_gap,
        'reference_offset': reference_offset,
        'control_skipped_after_probe': early_reject,
        'accepted': accepted,
        'control_trained': control_trained,
        'eta_control': eta_control,
        'eta_pool': eta_pool,
        'offset_used': offset_used if accepted else None,
        'offset_source': ('corpus_prior' if use_prior_as_offset else 'control') if accepted else None,
        'calibrated_control': cal_control,
        'calibrated_pooled': cal_pooled,
        'borderline_band': [lo, hi],
        'borderline_half_widths': half_widths if pathway_se else None,
        'borderline_pathways': borderline,
        'n_borderline': len(borderline) if borderline is not None else None,
        'retrain_individually': retrain_individually,
        'all_retrain_models': all_retrain_models,
        'protocol_models': protocol_models,
        'all_retrain_runs': all_retrain_runs,
        'protocol_runs': protocol_runs,
    }


def evaluate_gray_zone_decision(probe_gap, reference_gap=None, low=0.05, high=0.11, threshold=0.08):
    """Step 4 two-stage gray-zone 5->15-seed check (Table 5 & Appendix D.5).

    Returns:
      - 'accept_5s' if max(probe_gap, reference_gap) <= 0.05
      - 'reject_5s' if max(probe_gap, reference_gap) > 0.11
      - 'upgrade_15s' if it falls in (0.05, 0.11], signaling that only intact/probe/control
        should be upgraded to 15 seeds and re-checked against `threshold` (0.08).
    """
    gaps = [float(probe_gap)]
    if reference_gap is not None:
        gaps.append(float(reference_gap))
    score = max(gaps)
    if score <= float(low) + 1e-12:
        action = 'accept_5s'
    elif score > float(high) + 1e-12:
        action = 'reject_5s'
    else:
        action = 'upgrade_15s'
    return {
        'score': score,
        'low': float(low),
        'high': float(high),
        'threshold': float(threshold),
        'action': action,
    }


def additive_gradient_implied_all(rec_singles, rec_pairs):
    """Implied all-off recovery under additive gradients (Appendix A.4):
    R(S_all) = sum_{i<j} R(ij) - (K - 2) * sum_i R(i).
    Works identically for W-F1 recoveries and training cross-entropy recoveries (nats)."""
    singles = list(rec_singles.values()) if isinstance(rec_singles, dict) else list(rec_singles)
    pairs = list(rec_pairs.values()) if isinstance(rec_pairs, dict) else list(rec_pairs)
    k = len(singles)
    if k < 3:
        raise ValueError('Additive-gradient K-pathway identity requires K >= 3')
    expected_pairs = k * (k - 1) // 2
    if len(pairs) != expected_pairs:
        raise ValueError(f'Expected {expected_pairs} pairwise recoveries for K={k}, got {len(pairs)}')
    single_sum = float(sum(float(v) for v in singles))
    pair_sum = float(sum(float(v) for v in pairs))
    return {
        'K': k,
        'single_sum': single_sum,
        'pair_sum': pair_sum,
        'implied_all': pair_sum - (k - 2) * single_sum,
    }


def select_removal_set(single_costs, joint_cost, threshold=0.15, skip_by_single_sum=False):
    """Follow Algorithm 1 in order of single costs and stop at the first failed candidate."""
    selected, steps = [], []
    for pathway in sorted(single_costs, key=single_costs.get):
        cost = single_costs[pathway]
        candidate = frozenset((*selected, pathway))
        if selected and skip_by_single_sum and sum(single_costs[key] for key in candidate) >= threshold - 1e-12:
            steps.append({'candidate': [*selected, pathway], 'necessity_estimate': None,
                          'drop': False, 'reason': 'sum_of_single_costs'})
            break
        cost = joint_cost(candidate) if selected else cost
        keep_removal = cost < threshold - 1e-12
        steps.append({'candidate': [*selected, pathway], 'necessity_estimate': cost, 'drop': keep_removal})
        if not keep_removal:
            break
        selected.append(pathway)
    return selected, steps


def search_ranked_design(reliance, retrained_cost, threshold=0.15):
    """Train only the successively larger prefixes of the ablation ranking."""
    selected, steps = [], []
    for pathway in sorted(reliance, key=reliance.get):
        candidate = [*selected, pathway]
        cost = retrained_cost(frozenset(candidate))
        drop = cost < threshold - 1e-12
        steps.append({'candidate': candidate, 'necessity_estimate': cost, 'drop': drop})
        if not drop:
            break
        selected = candidate
    return selected, steps


def _pathway_decision_rules(reliance, necessity, recovery_all, protocol, fixed_offset, ablation_borderline=False, is_frozen=None):
    keys = set(reliance)
    probe = protocol['probe_key']
    low, high = protocol['borderline_band']
    fixed = {key: loss - fixed_offset for key, loss in reliance.items()}
    control = {key: loss - recovery_all for key, loss in reliance.items()}
    recovery_probe = protocol['rec_probe']

    def borderline(costs):
        center, half = 0.5 * (low + high), 0.5 * (high - low)
        return {k for k, cost in costs.items() if abs(cost - center) <= half + 1e-9}

    probe_keeps_offset = (protocol['structural_pass']
                          and recovery_probe is not None
                          and abs(recovery_probe - fixed_offset) <= protocol['probe_threshold'] + 1e-12)
    probe_est = {key: loss - recovery_probe for key, loss in reliance.items()} if recovery_probe is not None else {}
    rules = {
        'retrain_all': (necessity, keys, 0),
        'ablation': (reliance, set(), 0),
        'drop_lowest_ranked': (None, set(), 0),
        'fixed': (fixed, borderline(fixed), 0),
        'fixed_with_probe': (fixed, borderline(fixed) | {probe} if probe_keeps_offset else keys, 0),
        'control_without_check': (control, borderline(control), 1),
        'probe_as_offset_no_prior': (probe_est, borderline(probe_est) | {probe} if probe_est else keys, 0),
        'full_protocol': (control, set(protocol['retrain_individually']), int(protocol['control_trained'])),
    }
    if is_frozen is not None:
        rules['control_only_if_frozen'] = (control, borderline(control), 1) if is_frozen else (necessity, keys, 0)
    if ablation_borderline:
        rules['ablation_with_borderline_retraining'] = (reliance, borderline(reliance), 0)
    prior = protocol['reference_offset']
    if prior is not None:
        prior_est = {key: loss - prior for key, loss in reliance.items()}
        rules['corpus_prior_without_check'] = (prior_est, borderline(prior_est), 0)
        rejected = protocol['control_skipped_after_probe'] or not protocol['structural_pass'] or not probe_est
        rules['probe_as_offset_with_prior'] = (probe_est, keys if rejected else borderline(probe_est) | {probe}, 0)
        rules['prior_as_offset_with_probe_check'] = (prior_est, keys if rejected else borderline(prior_est) | {probe}, 0)
    return rules


def _pathway_keeps(reliance, necessity, estimates, trained, threshold):
    if estimates is None:
        lowest_ranked = min(reliance, key=reliance.get)
        return {key: key != lowest_ranked for key in reliance}
    return {key: (necessity[key] if key in trained else estimates[key]) >= threshold - 1e-12 for key in reliance}


def compare_pathway_decisions(reliance, necessity, recovery_all, protocol, *, fixed_offset=0.20,
                              threshold=0.15, n_seeds=5, ablation_borderline=False, is_frozen=None):
    """Decision and training costs for the strategies in Tables 3 and 17."""
    keys = set(reliance)
    specs = _pathway_decision_rules(
        reliance, necessity, recovery_all, protocol, fixed_offset, ablation_borderline, is_frozen=is_frozen
    )
    rows = {}
    for name, (estimates, trained, controls) in specs.items():
        errors = [abs(estimates[k] - necessity[k]) for k in keys - trained] if estimates is not None else []
        kept = _pathway_keeps(reliance, necessity, estimates, trained, threshold)
        rows[name] = {
            'training_runs': (len(trained) + controls) * n_seeds,
            'wrong': sum(value != (necessity[k] >= threshold - 1e-12) for k, value in kept.items()),
            'pathways': len(keys),
            'calibrated_pathways': len(errors),
            'max_error': max(errors, default=None),
        }
    return rows


def summarize_protocol_budget(per_setting_rows, min_k=3):
    """Aggregate all-retrain vs failure-inclusive protocol run budget over multi-pathway settings (K >= min_k)."""
    subset = [r for r in per_setting_rows if r['protocol']['K'] >= int(min_k)]
    def run_total(rows):
        values = [r['protocol']['protocol_runs'] for r in rows]
        return sum(values) if None not in values else None

    all_runs = sum(r['protocol']['all_retrain_runs'] for r in subset)
    proto_runs = run_total(subset)
    acc_rows = [r for r in subset if r['protocol']['accepted']]
    probe_fail_rows = [
        r for r in subset if r['protocol']['structural_pass'] and not r['protocol']['accepted']
    ]
    struct_fail_rows = [r for r in subset if not r['protocol']['structural_pass']]

    return {
        'min_k': int(min_k),
        'n_settings': len(subset),
        'all_retrain_runs': int(all_runs),
        'protocol_runs': proto_runs,
        'runs_saved': all_runs - proto_runs if proto_runs is not None else None,
        'savings_pct': (100.0 * (all_runs - proto_runs) / all_runs if all_runs else 0.0)
        if proto_runs is not None else None,
        'accepted': {
            'n_settings': len(acc_rows),
            'all_retrain_runs': int(sum(r['protocol']['all_retrain_runs'] for r in acc_rows)),
            'protocol_runs': run_total(acc_rows),
        },
        'probe_rejected': {
            'n_settings': len(probe_fail_rows),
            'all_retrain_runs': int(sum(r['protocol']['all_retrain_runs'] for r in probe_fail_rows)),
            'protocol_runs': run_total(probe_fail_rows),
        },
        'structural_rejected': {
            'n_settings': len(struct_fail_rows),
            'all_retrain_runs': int(sum(r['protocol']['all_retrain_runs'] for r in struct_fail_rows)),
            'protocol_runs': run_total(struct_fail_rows),
        },
    }


def _protocol_from_summary(item, probe_threshold, borderline_band, use_priors=False):
    if item.get('summary_only'):
        keeps_param = bool(item.get('keeps_param_count', True))
        shared_src = bool(item.get('shared_upstream_source', True))
        reasons = []
        if not keeps_param:
            reasons.append('parameters')
        if not shared_src:
            reasons.append('source')
        structural_pass = len(reasons) == 0
        probe_gap = float(item['probe_gap'])
        probe_pass = probe_gap <= float(probe_threshold) + 1e-12
        k_count = int(item['K'])
        n_seeds = int(item.get('n_seeds', 5))
        return {
            'K': k_count,
            'structural_check': 'pass' if structural_pass else '+'.join(reasons),
            'structural_pass': structural_pass,
            'keeps_param_count': keeps_param,
            'shared_upstream_source': shared_src,
            'probe_key': item.get('probe_key', 'probe'),
            'probe_damage': None,
            'rec_probe': None,
            'rec_all': None,
            'probe_gap': probe_gap,
            'probe_threshold': float(probe_threshold),
            'probe_pass': probe_pass,
            'reference_probe_gap': None,
            'reference_offset': None,
            'control_skipped_after_probe': False,
            'accepted': bool(structural_pass and probe_pass),
            'control_trained': structural_pass,
            'eta_control': None,
            'eta_pool': None,
            'offset_used': None,
            'offset_source': None,
            'calibrated_control': {},
            'calibrated_pooled': {},
            'borderline_band': [float(borderline_band[0]), float(borderline_band[1])],
            'borderline_half_widths': None,
            'borderline_pathways': None,
            'n_borderline': None,
            'retrain_individually': None,
            'all_retrain_models': k_count,
            'protocol_models': None,
            'all_retrain_runs': k_count * n_seeds,
            'protocol_runs': None,
        }
    recovery = item['Rec_singles']
    rel = item.get('Rel_singles', {})
    return check_calibration_protocol(
        {key: rel.get(key) for key in recovery}, item['Rec_all'], rec_singles=recovery,
        keeps_param_count=item.get('keeps_param_count', True),
        shared_upstream_source=item.get('shared_upstream_source', True),
        probe_threshold=probe_threshold, borderline_band=borderline_band,
        n_seeds=item.get('n_seeds', 5), probe_key=item.get('probe_key'),
        reference_offset=item.get('reference_offset') if use_priors else None,
    )


def evaluate_check_suite(
    settings_list,
    probe_thresholds=(0.06, 0.07, 0.08, 0.10),
    default_threshold=0.08,
    borderline_band=(0.10, 0.20),
    large_other_cutoff=0.09,
    decision_threshold=0.15,
    use_priors=False,
):
    """Evaluate the two-part check across all settings (Table 15a & Appendix D.3)."""
    per_setting = []
    for item in settings_list:
        res = _protocol_from_summary(item, default_threshold, borderline_band, use_priors=use_priors)
        if item.get('summary_only'):
            other_max = float(item['other_pathways_max_error'])
            largest_err = max(float(res['probe_gap']), other_max)
            per_setting.append({
                'name': item['name'],
                'group': item.get('group', 'default'),
                'K': res['K'],
                'probe_key': res['probe_key'],
                'probe_gap': res['probe_gap'],
                'other_pathways_errors': {},
                'other_pathways_max_error': other_max,
                'other_pathways_mean_error': float(item['other_pathways_mean_error']) if 'other_pathways_mean_error' in item else None,
                'other_pathways_threshold_crossings': None,
                'other_pathways_ablation_wrong_decisions': None,
                'largest_error': largest_err,
                'errors': {},
                'summary_only': True,
                'protocol': res,
            })
            continue

        rel_s = item.get('Rel_singles', {})
        rec_s = item['Rec_singles']
        rec_all = float(item['Rec_all'])
        probe_key = res['probe_key']
        errors = {k: abs(float(rec) - rec_all) for k, rec in rec_s.items()}
        other_errors = {k: v for k, v in errors.items() if k != probe_key}
        other_max = float(max(other_errors.values())) if other_errors else 0.0
        largest_err = float(max(errors.values()))

        # Threshold-crossing check on non-probe pathways (using true Nec = Rel - Rec vs calibrated Nec_hat = Rel - Rec_all)
        other_crossings = []
        ablation_wrong = 0
        for k in other_errors:
            if rel_s.get(k) is None:
                continue
            nec_true = float(rel_s[k]) - float(rec_s[k])
            nec_hat = float(rel_s[k]) - rec_all
            ablation_wrong += (float(rel_s[k]) >= decision_threshold) != (nec_true >= decision_threshold)
            if (nec_hat >= decision_threshold) != (nec_true >= decision_threshold):
                other_crossings.append({
                    'pathway': k,
                    'Nec_true': nec_true,
                    'Nec_hat': nec_hat,
                    'in_borderline': abs(nec_hat - 0.5 * (borderline_band[0] + borderline_band[1])) <= 0.5 * (borderline_band[1] - borderline_band[0]) + 1e-9,
                })

        decisions_available = all(rel_s.get(key) is not None for key in other_errors)
        per_setting.append({
            'name': item['name'],
            'group': item.get('group', 'default'),
            'K': res['K'],
            'probe_key': probe_key,
            'probe_gap': res['probe_gap'],
            'other_pathways_errors': other_errors,
            'other_pathways_max_error': other_max,
            'other_pathways_threshold_crossings': other_crossings if decisions_available else None,
            'other_pathways_ablation_wrong_decisions': ablation_wrong if decisions_available else None,
            'largest_error': largest_err,
            'errors': errors,
            'protocol': res,
        })

    acc_other_all = [
        err
        for row in per_setting
        if row['protocol']['accepted']
        for err in row['other_pathways_errors'].values()
    ]
    acc_kge4_rows = [row for row in per_setting if row['protocol']['accepted'] and row['K'] >= 4 and not row.get('summary_only')]
    acc_kge4_other = [err for row in acc_kge4_rows for err in row['other_pathways_errors'].values()]
    acc_kge4_crossings = [
        {'setting': row['name'], **c}
        for row in acc_kge4_rows
        for c in (row['other_pathways_threshold_crossings'] or [])
    ]
    acc_kge4_crossings_after_borderline = [c for c in acc_kge4_crossings if not c['in_borderline']]

    threshold_sweep = {}
    for th in probe_thresholds:
        struct_rej = 0
        probe_rej = 0
        probe_rej_large_other = 0
        combined_rej = 0
        combined_acc = 0
        acc_max_err = 0.0
        acc_other_max = 0.0
        rej_min_err = float('inf')
        rej_large_other_min = float('inf')
        for row in per_setting:
            p = row['protocol']
            s_pass = p['structural_pass']
            p_pass = p['probe_gap'] <= float(th) + 1e-12
            if use_priors and p['reference_probe_gap'] is not None:
                p_pass = p_pass and p['reference_probe_gap'] <= float(th) + 1e-12
            has_large_other = row['other_pathways_max_error'] >= float(large_other_cutoff) - 1e-12
            if not s_pass:
                struct_rej += 1
            if not p_pass:
                probe_rej += 1
                if has_large_other:
                    probe_rej_large_other += 1
            if s_pass and p_pass:
                combined_acc += 1
                acc_max_err = max(acc_max_err, row['largest_error'])
                acc_other_max = max(acc_other_max, row['other_pathways_max_error'])
            else:
                combined_rej += 1
                rej_min_err = min(rej_min_err, row['largest_error'])
                if has_large_other:
                    rej_large_other_min = min(rej_large_other_min, row['other_pathways_max_error'])
        threshold_sweep[f'{float(th):.2f}'] = {
            'n_settings': len(per_setting),
            'structural_rejected': struct_rej,
            'probe_rejected': probe_rej,
            'probe_rejected_large_other': probe_rej_large_other,
            'combined_accepted': combined_acc,
            'combined_rejected': combined_rej,
            'accepted_largest_error': acc_max_err if combined_acc > 0 else None,
            'accepted_other_max_error': acc_other_max if combined_acc > 0 else None,
            'rejected_smallest_error': rej_min_err if combined_rej > 0 else None,
            'rejected_large_other_min_error': (
                rej_large_other_min if rej_large_other_min < float('inf') else None
            ),
        }

    return {
        'n_settings': len(per_setting),
        'default_threshold': float(default_threshold),
        'accepted_n_settings': sum(1 for r in per_setting if r['protocol']['accepted']),
        'rejected_n_settings': sum(1 for r in per_setting if not r['protocol']['accepted']),
        'accepted_n_other_pathways': len(acc_other_all),
        'accepted_other_pathways_mae': float(np.mean(acc_other_all)) if acc_other_all else None,
        'accepted_other_pathways_max': float(np.max(acc_other_all)) if acc_other_all else None,
        'accepted_k_ge_4_summary': {
            'n_settings': len(acc_kge4_rows),
            'n_other_pathways': len(acc_kge4_other),
            'mae': float(np.mean(acc_kge4_other)) if acc_kge4_other else None,
            'max_err': float(np.max(acc_kge4_other)) if acc_kge4_other else None,
            'ablation_wrong_decisions': sum(r['other_pathways_ablation_wrong_decisions'] for r in acc_kge4_rows)
            if all(r['other_pathways_ablation_wrong_decisions'] is not None for r in acc_kge4_rows) else None,
            'threshold_crossings_before_borderline': len(acc_kge4_crossings),
            'threshold_crossings_after_borderline': len(acc_kge4_crossings_after_borderline),
            'crossing_details': acc_kge4_crossings,
        },
        'protocol_budget_k_ge_3': summarize_protocol_budget(per_setting, min_k=3),
        'per_setting': per_setting,
        'threshold_sweep': threshold_sweep,
    }


def evaluate_offset_sources(
    settings_list,
    fixed_offset=0.20,
    probe_threshold=0.08,
    borderline_band=(0.10, 0.20),
):
    """Compare offset sources on pathways other than the probe on ERC and dialogue acts (Table 15b)."""
    buckets = {
        'k_ge_4_accepted': [],
        'k_eq_2_accepted': [],
        'k_eq_2_rejected': [],
        'k_ge_4_rejected': [],
        'k_eq_2_all': [],
    }
    sources = ('none', 'fixed_offset', 'corpus_prior', 'probe', 'control', 'pooled')

    for item in settings_list:
        if item.get('summary_only') or item.get('in_table15b') is False:
            continue
        rec_s = item['Rec_singles']
        rec_all = float(item['Rec_all'])
        res = _protocol_from_summary(item, probe_threshold, borderline_band, use_priors=False)
        probe_key = res['probe_key']
        rec_probe = res['rec_probe']
        eta_pool = res['eta_pool']
        k_count = res['K']
        accepted = res['accepted']
        ref_offset = item.get('reference_offset')

        target_keys = []
        if k_count >= 4:
            target_keys.append('k_ge_4_accepted' if accepted else 'k_ge_4_rejected')
        elif k_count == 2:
            target_keys.append('k_eq_2_accepted' if accepted else 'k_eq_2_rejected')
            target_keys.append('k_eq_2_all')

        for k in rec_s:
            if k == probe_key:
                continue
            rec_k = float(rec_s[k])
            errs = {
                'none': abs(rec_k),
                'fixed_offset': abs(rec_k - float(fixed_offset)),
                'corpus_prior': abs(rec_k - float(ref_offset)) if ref_offset is not None else None,
                'probe': abs(rec_k - rec_probe),
                'control': abs(rec_k - rec_all),
                'pooled': abs(rec_k - eta_pool),
            }
            for bk in target_keys:
                buckets[bk].append(errs)

    summary = {}
    for bk, rows in buckets.items():
        if not rows:
            continue
        offsets = {}
        for src in sources:
            vals = [r[src] for r in rows if r[src] is not None]
            if not vals:
                continue
            entry = {
                'mae': float(np.mean(vals)),
                'max_err': float(np.max(vals)),
            }
            if len(vals) != len(rows):
                entry['n_pathways'] = len(vals)
            offsets[src] = entry
        summary[bk] = {
            'n_other_pathways': len(rows),
            'offsets': offsets,
        }
    return {'fixed_offset': float(fixed_offset), 'buckets': summary}


def extract_kpath_differences(cfg):
    """Return (rel_singles, nec_singles, rec_singles, rel_all, nec_all, rec_all) from either
    direct relative-difference summaries (Table 12: Rel_singles/Nec_singles/Rel_all/Nec_all)
    or absolute arm scores from training runs (J/F_singles/T_singles/F_all/T_all)."""
    if 'Rel_singles' in cfg and 'Nec_singles' in cfg:
        rel_singles = {k: float(v) for k, v in cfg['Rel_singles'].items()}
        nec_singles = {k: float(cfg['Nec_singles'][k]) for k in rel_singles}
        rec_singles = {k: float(rel_singles[k] - nec_singles[k]) for k in rel_singles}
        rel_all = float(cfg['Rel_all'])
        nec_all = float(cfg['Nec_all'])
        rec_all = float(rel_all - nec_all)
        return rel_singles, nec_singles, rec_singles, rel_all, nec_all, rec_all
    j_score = float(cfg['J'])
    f_s = cfg['F_singles']
    t_s = cfg['T_singles']
    names = list(f_s.keys())
    rel_singles = {k: float(j_score - float(f_s[k])) for k in names}
    nec_singles = {k: float(j_score - float(t_s[k])) for k in names}
    rec_singles = {k: float(float(t_s[k]) - float(f_s[k])) for k in names}
    rel_all = float(j_score - float(cfg['F_all']))
    nec_all = float(j_score - float(cfg['T_all']))
    rec_all = float(float(cfg['T_all']) - float(cfg['F_all']))
    return rel_singles, nec_singles, rec_singles, rel_all, nec_all, rec_all


def evaluate_band_sensitivity(
    kpath_settings,
    bands=(0.00, 0.02, 0.03, 0.05),
    thresholds=None,
    fixed_offset=0.20,
    probe_threshold=0.08,
):
    """Evaluate Appendix D.3 threshold/band sensitivity across borderline half-widths on accepted frozen models."""
    if thresholds is None:
        thresholds = [cent / 100.0 for cent in range(5, 26)]
    accepted_frozen = {}
    for name, cfg in kpath_settings.items():
        encoder = cfg.get('encoder', 'unfrozen' if 'unfrozen' in name.lower() else 'frozen')
        if encoder != 'frozen':
            continue
        rel, nec, rec, _, _, eta = extract_kpath_differences(cfg)
        plan = check_calibration_protocol(
            rel,
            eta,
            rec_singles=rec,
            keeps_param_count=cfg.get('keeps_param_count', True),
            shared_upstream_source=cfg.get('shared_upstream_source', True),
            probe_threshold=probe_threshold,
            n_seeds=cfg.get('n_seeds', 5),
            reference_offset=cfg.get('reference_offset'),
        )
        if plan['accepted']:
            accepted_frozen[name] = (rel, nec, eta)
    rows = {}
    ablation_correct = 0
    total_decisions = 0
    for idx, band in enumerate(bands):
        ctrl_ok = ctrl_not_retrained = fix_ok = tot = 0
        for rel, nec, eta in accepted_frozen.values():
            probe_key = max(rel, key=rel.get)
            for tau in thresholds:
                for key, rel_k in rel.items():
                    if key == probe_key:
                        continue
                    tot += 1
                    true_keep = nec[key] >= tau - 1e-12
                    if idx == 0:
                        ablation_correct += int((rel_k >= tau - 1e-12) == true_keep)
                    c_hat = rel_k - eta
                    if band > 0.0 and abs(c_hat - tau) <= band + 1e-9:
                        c_keep = true_keep
                    else:
                        ctrl_not_retrained += 1
                        c_keep = c_hat >= tau - 1e-12
                    ctrl_ok += int(c_keep == true_keep)
                    f_hat = rel_k - float(fixed_offset)
                    if band > 0.0 and abs(f_hat - tau) <= band + 1e-9:
                        f_keep = true_keep
                    else:
                        f_keep = f_hat >= tau - 1e-12
                    fix_ok += int(f_keep == true_keep)
        total_decisions = tot
        rows[f'{band:.2f}'] = {
            'control_correct': ctrl_ok,
            'control_correct_pct': round(100.0 * ctrl_ok / max(tot, 1), 1),
            'control_not_retrained_pct': round(100.0 * ctrl_not_retrained / max(tot, 1), 1),
            'fixed_correct': fix_ok,
            'fixed_correct_pct': round(100.0 * fix_ok / max(tot, 1), 1),
            'total_decisions': tot,
        }
    return {
        'n_models': len(accepted_frozen),
        'n_thresholds': len(thresholds),
        'total_decisions': total_decisions,
        'plain_ablation_correct': ablation_correct,
        'plain_ablation_correct_pct': round(100.0 * ablation_correct / max(total_decisions, 1), 1),
        'bands': rows,
    }


def evaluate_validation_frozen_protocol(
    val_rel_singles,
    val_rec_all,
    val_rec_singles,
    test_rel_singles,
    test_nec_singles,
    test_rec_all,
    keeps_param_count=True,
    shared_upstream_source=True,
    probe_threshold=0.08,
    borderline_band=(0.10, 0.20),
    decision_threshold=0.15,
    n_seeds=5,
    reference_offset=None,
    is_frozen=None,
):
    """Freeze the entire pathway decision on validation and assess it against test retraining."""
    val_proto = check_calibration_protocol(
        val_rel_singles,
        val_rec_all,
        rec_singles=val_rec_singles,
        keeps_param_count=keeps_param_count,
        shared_upstream_source=shared_upstream_source,
        probe_threshold=probe_threshold,
        borderline_band=borderline_band,
        n_seeds=n_seeds,
        reference_offset=reference_offset,
    )
    probe_key = val_proto['probe_key']
    accepted = val_proto['accepted']
    retrained_set = set(val_proto['retrain_individually'])
    if set(val_rel_singles) != set(test_rel_singles) or set(val_rel_singles) != set(test_nec_singles):
        raise ValueError('Validation and test scores must describe the same pathways')

    val_rows = {}
    for k, reliance in val_rel_singles.items():
        if k in retrained_set:
            if k not in val_rec_singles:
                raise ValueError(f'Provide validation recovery for retrained pathway {k!r}')
            cost = float(reliance) - float(val_rec_singles[k])
            source = 'retrained'
        else:
            cost = val_proto['calibrated_control'][k]
            source = 'calibrated_control'
        val_rows[k] = {'necessity_estimate': cost, 'source': source, 'keep': cost >= decision_threshold - 1e-12}

    test_rows = {}
    non_retrained_errs = []
    final_wrong = 0
    for k in test_rel_singles:
        rel_k = float(test_rel_singles[k])
        nec_k = float(test_nec_singles[k])
        if k in retrained_set:
            est_k = nec_k
            source = 'retrained'
        else:
            est_k = rel_k - float(test_rec_all)
            source = 'calibrated_control'
            non_retrained_errs.append(abs(est_k - nec_k))
        test_keep = nec_k >= decision_threshold - 1e-12
        wrong = val_rows[k]['keep'] != test_keep
        final_wrong += int(wrong)
        test_rows[k] = {
            'source': source,
            'test_Rel': rel_k,
            'test_Nec': nec_k,
            'final_estimate': float(est_k),
            'abs_err': float(abs(est_k - nec_k)),
            'validation_keep': val_rows[k]['keep'],
            'test_retraining_keep': test_keep,
            'wrong_decision': bool(wrong),
        }

    comparisons = {}
    if val_rec_all is not None and set(val_rec_singles) == set(val_rel_singles):
        val_nec = {k: rel - val_rec_singles[k] for k, rel in val_rel_singles.items()}
        val_retrain_keep = {k: val_nec[k] >= decision_threshold - 1e-12 for k in val_nec}
        rules = _pathway_decision_rules(val_rel_singles, val_nec, val_rec_all, val_proto, 0.20, is_frozen=is_frozen)
        calibrated_keys = set(val_rel_singles) - retrained_set
        for policy, (estimates, trained, controls) in rules.items():
            kept = _pathway_keeps(val_rel_singles, val_nec, estimates, trained, decision_threshold)
            correct_vs_test = {k: value == test_rows[k]['test_retraining_keep'] for k, value in kept.items()}
            agree_vs_val = {k: value == val_retrain_keep[k] for k, value in kept.items()}
            entry = {
                'keep': kept,
                'decision_split': 'valid',
                'correct': sum(correct_vs_test.values()),
                'agree_with_test_full_retrain': sum(correct_vs_test.values()),
                'agree_with_val_full_retrain': sum(agree_vs_val.values()),
                'pathways': len(kept),
                'training_runs': (len(trained) + controls) * n_seeds,
                'correct_on_full_protocol_calibrated_pathways': sum(correct_vs_test[k] for k in calibrated_keys),
                'full_protocol_calibrated_pathways': len(calibrated_keys),
            }
            if policy == 'retrain_all':
                entry['test_oracle_agree'] = len(kept)
            comparisons[policy] = entry

    return {
        'validation_protocol': val_proto,
        'accepted_on_validation': accepted,
        'selected_probe_on_validation': probe_key,
        'validation_pathways': val_rows,
        'test_pathways': test_rows,
        'test_calibrated_only_mae': float(np.mean(non_retrained_errs)) if non_retrained_errs else 0.0,
        'test_calibrated_only_max': float(np.max(non_retrained_errs)) if non_retrained_errs else 0.0,
        'test_final_wrong_decisions': int(final_wrong),
        'test_final_wrong_rate': float(final_wrong / max(len(test_rows), 1)),
        'validation_calibrated_only_max': max(
            (abs(val_rows[k]['necessity_estimate'] - (val_rel_singles[k] - val_rec_singles[k]))
             for k in val_rel_singles.keys() - retrained_set if k in val_rec_singles),
            default=None,
        ),
        'table12_validation_decision_comparison': comparisons,
    }


def evaluate_ranking_pairs(kpath_settings):
    """Count pathway pairs ordered identically by ablation and retraining (Section 5.4 & Appendix A.3)."""
    total_pairs = 0
    matched_pairs = 0
    reversals = []
    for name, cfg in kpath_settings.items():
        rel, nec, *_ = extract_kpath_differences(cfg)
        keys = list(rel.keys())
        for idx_i in range(len(keys)):
            for idx_j in range(idx_i + 1, len(keys)):
                ka, kb = keys[idx_i], keys[idx_j]
                rel_a, rel_b = rel[ka], rel[kb]
                nec_a, nec_b = nec[ka], nec[kb]
                total_pairs += 1
                diff_rel = rel_a - rel_b
                diff_nec = nec_a - nec_b
                if (diff_rel * diff_nec > 0) or (abs(diff_rel) <= 1e-12 and abs(diff_nec) <= 1e-12):
                    matched_pairs += 1
                else:
                    reversals.append({
                        'setting': name,
                        'pair': [ka, kb],
                        'Rel': [rel_a, rel_b],
                        'Nec': [nec_a, nec_b],
                        'damage_gap': abs(diff_rel),
                        'cost_gap': abs(diff_nec),
                    })
    return {
        'matched_pairs': matched_pairs,
        'total_pairs': total_pairs,
        'reversals': reversals,
    }


def _recovery_only_entry(cfg, fixed_offset):
    rec_a = float(cfg['Rec_a'])
    rec_b = float(cfg['Rec_b'])
    rec_ab = float(cfg['Rec_ab'])
    return {
        'group': cfg.get('group', 'other_five'),
        'corpus': cfg.get('corpus', 'unknown'),
        'recovery_only': True,
        'estimands': {
            'Rel_a': None, 'Rel_b': None, 'Rel_ab': None,
            'Nec_a': None, 'Nec_b': None, 'Nec_ab': None,
            'Rec_a': rec_a, 'Rec_b': rec_b, 'Rec_ab': rec_ab,
            'O': None, 'O_F': None, 'Omega': rec_a + rec_b - rec_ab,
            'gamma': rec_ab / (rec_a + rec_b) if abs(rec_a + rec_b) > 1e-12 else float('nan'),
        },
        'accounts': {
            'none': {'abs_err_a': abs(rec_a), 'abs_err_b': abs(rec_b), 'signed_err_a': rec_a, 'signed_err_b': rec_b},
            'fixed_offset': {
                'abs_err_a': abs(rec_a - fixed_offset),
                'abs_err_b': abs(rec_b - fixed_offset),
                'signed_err_a': rec_a - fixed_offset,
                'signed_err_b': rec_b - fixed_offset,
            },
            'shared': {
                'abs_err_a': abs(rec_a - rec_ab),
                'abs_err_b': abs(rec_b - rec_ab),
                'signed_err_a': rec_a - rec_ab,
                'signed_err_b': rec_b - rec_ab,
            },
        },
    }


def evaluate_recovery_suite(settings, threshold=0.15, fixed_offset=None, sweep_thresholds=None, kpath_settings=None):
    """Evaluate recovery accounts, fixed-offset transfer, redundancy, and Tables 10, 11a & Figure 6."""
    if sweep_thresholds is None:
        sweep_thresholds = [round(0.12 + 0.01 * i, 2) for i in range(9)]

    first_two_raw = [
        name for name, cfg in settings.items()
        if cfg.get('group', 'other_five') in ('first_two', 'law_found')
    ]
    if fixed_offset is None:
        if first_two_raw:
            vals = []
            for n in first_two_raw:
                c = settings[n]
                vals.append(float(c['Rec_ab']) if 'Rec_ab' in c else float(c['T_00'] - c['F_00']))
            fixed_offset = float(np.mean(vals))
        else:
            fixed_offset = 0.20

    per_setting = {}
    for name, cfg in settings.items():
        if cfg.get('group') in ('pooled', 'placebo_scale'):
            continue
        if 'Rel' in cfg and 'Nec' in cfg:
            rel, nec = cfg['Rel'], cfg['Nec']
            per_setting[name] = {
                'group': cfg['group'], 'corpus': cfg['corpus'], 'recovery_only': False,
                **calibrate_four_accounts(
                    0.0, -rel['a'], -rel['b'], -rel['ab'], -nec['a'], -nec['b'], -nec['ab'],
                    threshold=threshold, fixed_offset=fixed_offset,
                ),
            }
        elif 'F_11' not in cfg and 'Rec_a' in cfg:
            per_setting[name] = _recovery_only_entry(cfg, fixed_offset)
        else:
            per_setting[name] = {
                'group': cfg.get('group', 'other_five'),
                'corpus': cfg.get('corpus', name),
                'recovery_only': False,
                **calibrate_four_accounts(
                    cfg['F_11'], cfg['F_01'], cfg['F_10'], cfg['F_00'],
                    cfg['T_01'], cfg['T_10'], cfg['T_00'],
                    threshold=threshold,
                    fixed_offset=fixed_offset,
                ),
            }

    if first_two_raw:
        donors = [per_setting[name]['estimands'] for name in first_two_raw]
        fixed_by_path = {p: float(np.mean([r[f'Rec_{p}'] for r in donors])) for p in ('a', 'b')}
        deviations = {p: float(np.mean([r[f'Rec_{p}'] - r['Rec_ab'] for r in donors])) for p in ('a', 'b')}
        for setting in per_setting.values():
            est = setting['estimands']
            for name, offsets in (
                ('per_pathway', fixed_by_path),
                ('control_plus_pathway', {p: est['Rec_ab'] + deviations[p] for p in deviations}),
            ):
                errors = {p: est[f'Rec_{p}'] - value for p, value in offsets.items()}
                setting['accounts'][name] = {
                    **{f'abs_err_{p}': abs(error) for p, error in errors.items()},
                    **{f'signed_err_{p}': error for p, error in errors.items()},
                }

    all_accounts = ('none', 'takeover', 'additive', 'proportional', 'fixed_offset', 'probe', 'shared', 'pooled',
                    'per_pathway', 'control_plus_pathway')

    def _summarize(names):
        if not names:
            return {}
        summary = {}
        for acc in all_accounts:
            if not all(acc in per_setting[n]['accounts'] for n in names):
                continue
            abs_errs, signed_errs, n_pos, correct, total = [], [], 0, 0, 0
            has_decisions = all('correct_a' in per_setting[n]['accounts'][acc] for n in names)
            for n in names:
                ad = per_setting[n]['accounts'][acc]
                abs_errs.extend([ad['abs_err_a'], ad['abs_err_b']])
                signed_errs.extend([ad['signed_err_a'], ad['signed_err_b']])
                n_pos += int(ad['signed_err_a'] > 1e-12) + int(ad['signed_err_b'] > 1e-12)
                if has_decisions:
                    correct += int(ad['correct_a']) + int(ad['correct_b'])
                total += 2
            entry = {
                'n_costs': total,
                'mae': float(np.mean(abs_errs)),
                'max_err': float(np.max(abs_errs)),
                'signed_mean': float(np.mean(signed_errs)),
                'n_positive': n_pos,
                'total': total,
            }
            if has_decisions:
                entry['correct'] = correct
            summary[acc] = entry
        return summary

    def _summarize_redundancy(names):
        full_names = [n for n in names if not per_setting[n].get('recovery_only', False)]
        if not full_names:
            return None
        out_r = {'n_settings': len(full_names), 'per_setting': {}}
        errs = {'plain': [], 'control': [], 'probe': [], 'pooled': []}
        for n in full_names:
            est = per_setting[n]['estimands']
            e_plain = abs(est['O_F'] - est['O'])
            e_ctrl = abs(est['O_hat_all'] - est['O'])
            e_probe = abs(est['O_hat_probe'] - est['O'])
            e_pool = abs(est['O_hat_pool'] - est['O'])
            errs['plain'].append(e_plain)
            errs['control'].append(e_ctrl)
            errs['probe'].append(e_probe)
            errs['pooled'].append(e_pool)
            out_r['per_setting'][n] = {
                'O_F': float(est['O_F']),
                'O': float(est['O']),
                'O_hat_all': float(est['O_hat_all']),
                'O_hat_probe': float(est['O_hat_probe']),
                'O_hat_pool': float(est['O_hat_pool']),
                'abs_err_plain': float(e_plain),
                'abs_err_control': float(e_ctrl),
                'abs_err_probe': float(e_probe),
                'abs_err_pooled': float(e_pool),
            }
        for k, vals in errs.items():
            out_r[f'mae_{k}'] = float(np.mean(vals))
            out_r[f'max_err_{k}'] = float(np.max(vals))
        return out_r

    first_two = [n for n, v in per_setting.items() if v['group'] in ('first_two', 'law_found')]
    other_five = [n for n, v in per_setting.items() if v['group'] in ('other_five', 'law_checked')]
    bias_names = first_two + other_five
    frozen_names = [n for n, v in per_setting.items() if v['group'] == 'frozen_attn']
    separate_names = [n for n, v in per_setting.items() if v['group'] == 'separate_attn']
    whole_dyn_names = [n for n, v in per_setting.items() if v['group'] in ('whole', 'whole_dynamic')]
    whole_add_names = [n for n, v in per_setting.items() if v['group'] == 'whole_additive']
    new_names = [n for n, v in per_setting.items() if v['group'] in ('new', 'new_corpora')]

    dmg_all, rec_all, dmg_s, rec_s = [], [], [], []
    for n in bias_names:
        est = per_setting[n]['estimands']
        if est['Rel_a'] is None:
            continue
        dmg_all.extend([est['Rel_a'], est['Rel_b'], est['Rel_ab']])
        rec_all.extend([est['Rec_a'], est['Rec_b'], est['Rec_ab']])
        dmg_s.extend([est['Rel_a'], est['Rel_b']])
        rec_s.extend([est['Rec_a'], est['Rec_b']])
    r_all = float(np.corrcoef(dmg_all, rec_all)[0, 1]) if len(dmg_all) >= 2 else float('nan')
    r_single = float(np.corrcoef(dmg_s, rec_s)[0, 1]) if len(dmg_s) >= 2 else float('nan')

    bias_ests = [per_setting[n]['estimands'] for n in bias_names]
    chi_all = fit_power_law_exponent(bias_ests, include_both=True)
    chi_single = fit_power_law_exponent(bias_ests, include_both=False)

    sweep = {}
    for th in sweep_thresholds:
        hits, tot = 0, 0
        for n in bias_names:
            est = per_setting[n]['estimands']
            if est['Rel_a'] is None:
                continue
            ha = est['Rel_a'] - est['Rec_ab']
            hb = est['Rel_b'] - est['Rec_ab']
            hits += int((ha >= th) == (est['Nec_a'] >= th))
            hits += int((hb >= th) == (est['Nec_b'] >= th))
            tot += 2
        sweep[f'{th:.2f}'] = {'correct': hits, 'total': tot}

    borrowed_errs, borrowed_hits, borrowed_tot = [], 0, 0
    for target in bias_names:
        if per_setting[target].get('recovery_only', False):
            continue
        t_corpus = per_setting[target]['corpus']
        donors = [
            per_setting[o]['estimands']['Rec_ab']
            for o in bias_names
            if per_setting[o]['corpus'] != t_corpus
        ]
        if not donors:
            continue
        eta_b = float(np.mean(donors))
        est = per_setting[target]['estimands']
        ha, hb = est['Rel_a'] - eta_b, est['Rel_b'] - eta_b
        borrowed_errs.extend([abs(ha - est['Nec_a']), abs(hb - est['Nec_b'])])
        borrowed_hits += int((ha >= threshold) == (est['Nec_a'] >= threshold))
        borrowed_hits += int((hb >= threshold) == (est['Nec_b'] >= threshold))
        borrowed_tot += 2

    def _table9_row(names):
        s = _summarize(names)
        if not s or 'none' not in s:
            return None
        return {
            'n': s['none']['n_costs'],
            'ablation_mae': s['none']['mae'],
            'ablation_max': s['none']['max_err'],
            'fixed_mae': s['fixed_offset']['mae'],
            'fixed_max': s['fixed_offset']['max_err'],
            'control_mae': s['shared']['mae'],
            'control_max': s['shared']['max_err'],
            'per_pathway_mae': s.get('per_pathway', {}).get('mae'),
            'control_plus_pathway_mae': s.get('control_plus_pathway', {}).get('mae'),
        }

    four_path_row = None
    if kpath_settings:
        # Figure 6 (offsets heatmap) includes the three accepted K=4 settings with a frozen encoder (n=12).
        e_plain, e_fix, e_ctrl = [], [], []
        for k_name, cfg in kpath_settings.items():
            encoder = cfg.get('encoder', 'unfrozen' if 'unfrozen' in k_name.lower() else 'frozen')
            rel_s, nec_s, _, rel_all, nec_all, _ = extract_kpath_differences(cfg)
            if len(rel_s) == 4 and encoder == 'frozen':
                res_k = evaluate_kpath_calibration(
                    rel_singles=rel_s, nec_singles=nec_s, rel_all=rel_all, nec_all=nec_all,
                    fixed_offset=fixed_offset,
                    keeps_param_count=cfg.get('keeps_param_count', True),
                    shared_upstream_source=cfg.get('shared_upstream_source', True),
                    reference_offset=cfg.get('reference_offset'),
                    is_frozen=True,
                )
                if not res_k['protocol']['accepted']:
                    continue
                for row in res_k['pathways'].values():
                    e_plain.append(row['abs_err_plain'])
                    e_fix.append(row['abs_err_fixed'])
                    e_ctrl.append(row['abs_err_control'])
        if e_plain:
            four_path_row = {
                'n': len(e_plain),
                'ablation_mae': float(np.mean(e_plain)),
                'ablation_max': float(np.max(e_plain)),
                'fixed_mae': float(np.mean(e_fix)),
                'fixed_max': float(np.max(e_fix)),
                'control_mae': float(np.mean(e_ctrl)),
                'control_max': float(np.max(e_ctrl)),
                'per_pathway_mae': None,
                'control_plus_pathway_mae': None,
            }

    table9 = {
        'bias_first_two': _table9_row(first_two),
        'bias_other_five': _table9_row(other_five),
        'bias_frozen_attn': _table9_row(frozen_names),
        'bias_separate_attn': _table9_row(separate_names),
        'bias_four_pathways': four_path_row,
        'whole_dynamic': _table9_row(whole_dyn_names),
        'whole_additive': _table9_row(whole_add_names),
        'new_set_in_advance': _table9_row(new_names),
    }

    return {
        'fixed_offset': float(fixed_offset),
        'per_setting': per_setting,
        'summaries': {
            'first_two': _summarize(first_two),
            'other_five': _summarize(other_five),
            'all_bias': _summarize(bias_names),
            'frozen_attn': _summarize(frozen_names),
            'separate_attn': _summarize(separate_names),
            'whole_dynamic': _summarize(whole_dyn_names),
            'whole_additive': _summarize(whole_add_names),
            'new_corpora': _summarize(new_names),
        },
        'redundancy_comparison': {
            'all_bias': _summarize_redundancy(bias_names),
            'whole_dynamic': _summarize_redundancy(whole_dyn_names),
        },
        'table9': {k: v for k, v in table9.items() if v is not None},
        'damage_recovery_corr_r_all': r_all,
        'damage_recovery_corr_r_single': r_single,
        'power_law_all': chi_all,
        'power_law_single': chi_single,
        'shared_threshold_sweep': sweep,
        'borrowed_cross_corpus': {
            'mae': float(np.mean(borrowed_errs)) if borrowed_errs else float('nan'),
            'max_err': float(np.max(borrowed_errs)) if borrowed_errs else float('nan'),
            'correct': borrowed_hits,
            'total': borrowed_tot,
        },
    }


def _is_dialogue_record_settings(settings_dict):
    for cells in settings_dict.values():
        arm = cells.get('F_11')
        if isinstance(arm, list) and arm and isinstance(arm[0], list) and arm[0] and isinstance(arm[0][0], dict):
            return True
    return False


def _bootstrap_arm_scores(cells, n_draws, seed, crossed=True, chunk_size=1000, arm_keys=None,
                          dialogue_seed=None, resample_dialogues=True, seed_draw_width=None,
                          metric='wf1', label_names=None):
    if arm_keys is None:
        arm_keys = ('F_11', 'F_01', 'F_10', 'F_00', 'T_01', 'T_10', 'T_00')
    aligned, arm_stats, score_fn = _prepare_metric_records_and_stats(
        {key: cells[key] for key in arm_keys}, metric=metric, label_names=label_names
    )
    rng = np.random.RandomState(seed)
    dialogue_rng = rng if dialogue_seed is None else np.random.RandomState(dialogue_seed)
    n_seeds = len(aligned[arm_keys[0]])
    n_union, seed_union_indices, shared_across_seeds = _build_dialogue_union_index(aligned)

    point_scores = {}
    arm_tensors = {}
    for ak in arm_keys:
        if shared_across_seeds:
            ones = np.ones(n_union, dtype=np.float64)
            point_scores[ak] = float(np.mean([score_fn(arm_stats[ak][s], ones) for s in range(n_seeds)]))
            if metric == 'entity_f1':
                arm_tensors[ak] = (
                    np.stack([arm_stats[ak][s][0] for s in range(n_seeds)], axis=0),
                    np.stack([arm_stats[ak][s][1] + arm_stats[ak][s][2] for s in range(n_seeds)], axis=0),
                )
            else:
                arm_tensors[ak] = tuple(
                    np.stack([arm_stats[ak][s][i] for s in range(n_seeds)], axis=0) for i in range(4)
                )
        else:
            point_scores[ak] = float(np.mean([
                score_fn(arm_stats[ak][s], np.ones(len(seed_union_indices[s]), dtype=np.float64))
                for s in range(n_seeds)
            ]))

    arm_boot = {ak: np.empty(n_draws, dtype=np.float64) for ak in arm_keys}
    done = 0
    while done < n_draws:
        bs = min(chunk_size, n_draws - done)
        if seed_draw_width is not None:
            uniforms = rng.random_sample((bs, seed_draw_width))
            seed_idx = (uniforms[:, :n_seeds] * n_seeds).astype(int)
        elif crossed:
            seed_idx = rng.randint(0, n_seeds, size=(bs, n_seeds))
        else:
            seed_idx = np.broadcast_to(np.arange(n_seeds)[None, :], (bs, n_seeds))
        if resample_dialogues:
            dlg_draws = dialogue_rng.randint(0, n_union, size=(bs, n_union))
            dlg_w = np.zeros((bs, n_union), dtype=np.float64)
            row_ids = np.repeat(np.arange(bs), n_union)
            np.add.at(dlg_w, (row_ids, dlg_draws.ravel()), 1.0)
            if not shared_across_seeds:
                for b in range(bs):
                    active = set(int(x) for x in seed_idx[b])
                    if any(dlg_w[b, seed_union_indices[s]].sum() == 0.0 for s in active):
                        dlg_w[b] = _draw_union_counts(dialogue_rng, n_union, seed_union_indices, active)
        else:
            dlg_w = np.ones((bs, n_union), dtype=np.float64)

        rows_bs = np.arange(bs)[:, None]
        for ak in arm_keys:
            if shared_across_seeds:
                if metric == 'entity_f1':
                    tp_t, denom_t = arm_tensors[ak]
                    tp_s = np.einsum('bd,sd->bs', dlg_w, tp_t)
                    denom_s = np.einsum('bd,sd->bs', dlg_w, denom_t)
                    score_bs = np.where(denom_s > 0.0, 200.0 * tp_s / np.maximum(denom_s, 1e-12), 0.0)
                else:
                    tp_t, fp_t, fn_t, sup_t = arm_tensors[ak]
                    tp_s = np.einsum('bd,sdc->bsc', dlg_w, tp_t)
                    fp_s = np.einsum('bd,sdc->bsc', dlg_w, fp_t)
                    fn_s = np.einsum('bd,sdc->bsc', dlg_w, fn_t)
                    sup_s = np.einsum('bd,sdc->bsc', dlg_w, sup_t)
                    denom = 2.0 * tp_s + fp_s + fn_s
                    f1 = np.where(denom > 0.0, 2.0 * tp_s / np.maximum(denom, 1e-12), 0.0)
                    score_bs = 100.0 * np.sum(sup_s * f1, axis=-1) / np.maximum(np.sum(sup_s, axis=-1), 1e-12)
            else:
                score_bs = np.empty((bs, n_seeds), dtype=np.float64)
                for s in range(n_seeds):
                    w_s = dlg_w[:, seed_union_indices[s]]
                    if metric == 'entity_f1':
                        tp_a, gn_a, pn_a = arm_stats[ak][s]
                        tp_s = w_s @ tp_a
                        denom_s = w_s @ (gn_a + pn_a)
                        score_bs[:, s] = np.where(denom_s > 0.0, 200.0 * tp_s / np.maximum(denom_s, 1e-12), 0.0)
                    else:
                        tp_a, fp_a, fn_a, sup_a = arm_stats[ak][s]
                        tp_s = w_s @ tp_a
                        fp_s = w_s @ fp_a
                        fn_s = w_s @ fn_a
                        sup_s = w_s @ sup_a
                        denom = 2.0 * tp_s + fp_s + fn_s
                        f1 = np.where(denom > 0.0, 2.0 * tp_s / np.maximum(denom, 1e-12), 0.0)
                        score_bs[:, s] = 100.0 * np.sum(sup_s * f1, axis=-1) / np.maximum(np.sum(sup_s, axis=-1), 1e-12)
            arm_boot[ak][done:done + bs] = score_bs[rows_bs, seed_idx].mean(axis=1)
        done += bs
    return point_scores, arm_boot


def evaluate_protocol_uncertainty(settings, n_draws=10000, seed=42, threshold=0.15,
                                  probe_threshold=0.08, borderline_band=(0.10, 0.20), reference_offset=None,
                                  extended=False, resample_dialogues=True, metric='wf1', label_names=None):
    """Replay Table 5 and Appendix D.5 on paired seed draws, with optional crossed dialogue resampling."""
    if not settings or n_draws < 2:
        raise ValueError('Protocol resampling requires settings and at least two draws')
    strategies = ['point_5s_default', 'strict_90ci_5s', 'ci_band_borderline_5s']
    if extended:
        strategies.extend(('gray_zone_5to15s_ci_band', 'uniform_15s_ipc'))
    groups = {strategy: {} for strategy in strategies}
    reference_diff = ablation_full_diff = ablation_draw_diff = total = 0
    for index, setting in enumerate(settings.values()):
        names = tuple(setting['F_singles'])
        cells = {'J': setting['J'], 'F_all': setting['F_all'], 'T_all': setting['T_all']}
        for k in names:
            cells[f'F:{k}'] = setting['F_singles'][k]
            cells[f'T:{k}'] = setting['T_singles'][k]
        setting_seed = seed + index
        dialogue_seed = setting_seed ^ 0x9E3779B9
        setting_metric = setting.get('metric', metric)
        setting_labels = setting.get('label_names', label_names)
        if extended:
            extra = setting['extended']
            if len(cells['J']) != 5 or len(extra['J']) != 15:
                raise ValueError('Mixed resampling requires five common seeds and fifteen extended seeds')
            extended_probe = extra['probe']
            if extended_probe not in names or extra['F_singles'].keys() != setting['F_singles'].keys():
                raise ValueError('Supply an extended fixed-weight removal for each pathway and a known probe')
            extra_cells = {key: extra[key] for key in ('J', 'F_all', 'T_all')}
            extra_cells.update({f'F:{key}': records for key, records in extra['F_singles'].items()})
            extra_cells[f'T:{extended_probe}'] = extra['T_probe']
            align_dialogue_records({
                **{key: records for key, records in cells.items()},
                **{f'extended/{key}': records[:5] for key, records in extra_cells.items()},
            })
            _, extra_draws = _bootstrap_arm_scores(extra_cells, n_draws, setting_seed, arm_keys=tuple(extra_cells),
                                                  dialogue_seed=dialogue_seed, seed_draw_width=15,
                                                  resample_dialogues=resample_dialogues,
                                                  metric=setting_metric, label_names=setting_labels)
        pt, draws = _bootstrap_arm_scores(cells, n_draws, setting_seed, arm_keys=tuple(cells),
                                         dialogue_seed=dialogue_seed, seed_draw_width=15,
                                         resample_dialogues=resample_dialogues,
                                         metric=setting_metric, label_names=setting_labels)
        prior = setting.get('reference_offset', reference_offset)
        structural = setting.get('keeps_param_count', True) and setting.get('shared_upstream_source', True)
        encoder = setting.get('encoder', 'frozen')
        full_keep = np.array([pt['J'] - pt[f'T:{k}'] >= threshold - 1e-12 for k in names])
        nec = np.column_stack([draws['J'] - draws[f'T:{k}'] for k in names])
        common_rec = np.column_stack([draws[f'T:{k}'] - draws[f'F:{k}'] for k in names])
        draw_keep = nec >= threshold - 1e-12

        def arm_data(scores, recoveries):
            n = np.column_stack([scores['J'] - scores[f'F:{k}'] for k in names])
            off = scores['T_all'] - scores['F_all']
            corrected = n - off[:, None]
            return n, off, corrected, recoveries, corrected.std(axis=0, ddof=1)

        base = arm_data(draws, common_rec)
        if extended:
            extended_index = names.index(extended_probe)
            extra_rec = common_rec.copy()
            extra_rec[:, extended_index] = extra_draws[f'T:{extended_probe}'] - extra_draws[f'F:{extended_probe}']
            upgrade = arm_data(extra_draws, extra_rec)
            extended_nec = extra_draws['J'] - extra_draws[f'T:{extended_probe}']
        gap_draws = common_rec - base[1][:, None]
        gap_ci = np.percentile(gap_draws - gap_draws.mean(axis=0), [5, 95], axis=0)
        ablation_keep = base[0] >= threshold - 1e-12
        reference_diff += int(np.count_nonzero(draw_keep != full_keep))
        ablation_full_diff += int(np.count_nonzero(ablation_keep != full_keep))
        ablation_draw_diff += int(np.count_nonzero(ablation_keep != draw_keep))
        total += n_draws * len(names)
        base_seed_count = len(cells['J'])
        for strategy in strategies:
            group = groups[strategy].setdefault(encoder, dict(
                accepted=0, setting_draws=0, decisions=0, wrong=0, wrongly_dropped=0,
                diff_full=0, diff_same_draw=0, decision_runs=0,
            ))
            group['setting_draws'] += n_draws
            group['decisions'] += n_draws * len(names)

        for d in range(n_draws):
            common_probe = int(base[0][d].argmax())
            common_gap = abs(gap_draws[d, common_probe])
            if prior is not None:
                common_gap = max(common_gap, abs(common_rec[d, common_probe] - prior))
            for strategy in strategies:
                gray = strategy == 'gray_zone_5to15s_ci_band'
                use_extra = strategy == 'uniform_15s_ipc' or (gray and 0.05 < common_gap <= 0.11 and structural)
                rel, offset, corrected, recovery, se = upgrade if use_extra else base
                probe = int(rel[d].argmax())
                recovery_probe = recovery[d, probe]
                early = prior is not None and abs(recovery_probe - prior) > probe_threshold + 1e-12
                control_used = structural and (not early or (gray and use_extra))
                gap = recovery_probe - offset[d]
                accepted = control_used and not early and abs(gap) <= probe_threshold + 1e-12
                if gray and not use_extra:
                    control_used = structural
                    accepted = structural and common_gap <= 0.05 + 1e-12
                if strategy == 'strict_90ci_5s':
                    accepted = accepted and np.max(np.abs(gap + gap_ci[:, probe])) <= probe_threshold + 1e-12
                if accepted:
                    if gray or strategy == 'ci_band_borderline_5s':
                        retrained = np.abs(corrected[d] - threshold) <= np.maximum(0.05, se) + 1e-9
                    else:
                        lo, hi = borderline_band
                        retrained = (corrected[d] >= lo - 1e-9) & (corrected[d] <= hi + 1e-9)
                    retrained[probe] = True
                else:
                    retrained = np.ones(len(names), dtype=bool)

                est_keep = corrected[d] >= threshold - 1e-12
                calibration_only = np.where(retrained, full_keep, est_keep)
                all_costs = np.where(retrained, draw_keep[d], est_keep)
                extra_probe = use_extra and probe == extended_index
                if extra_probe:
                    all_costs[probe] = extended_nec[d] >= threshold - 1e-12
                group = groups[strategy][encoder]
                group['accepted'] += int(accepted)
                group['wrong'] += int(np.count_nonzero(calibration_only != full_keep))
                group['wrongly_dropped'] += int(np.count_nonzero(full_keep & ~calibration_only))
                group['diff_full'] += int(np.count_nonzero(all_costs != full_keep))
                group['diff_same_draw'] += int(np.count_nonzero(all_costs != draw_keep[d]))
                group['decision_runs'] += base_seed_count * (int(retrained.sum()) + int(control_used))
                if use_extra:
                    group['decision_runs'] += 10 * (1 + int(extra_probe) + int(control_used))

    def summarize(by_encoder):
        for group in by_encoder.values():
            group['acceptance_rate'] = group['accepted'] / group['setting_draws']
        return {
            'by_encoder': by_encoder,
            'accepted_frozen_pct': round(100.0 * by_encoder['frozen']['acceptance_rate'], 1) if 'frozen' in by_encoder else None,
            'accepted_unfrozen_pct': round(100.0 * by_encoder['unfrozen']['acceptance_rate'], 1) if 'unfrozen' in by_encoder else None,
            'wrong_rate': sum(group['wrong'] for group in by_encoder.values()) / total,
            'wrongly_dropped_rate': sum(group['wrongly_dropped'] for group in by_encoder.values()) / total,
            'diff_full_rate': sum(group['diff_full'] for group in by_encoder.values()) / total,
            'diff_same_draw_rate': sum(group['diff_same_draw'] for group in by_encoder.values()) / total,
            'mean_decision_runs': sum(group['decision_runs'] for group in by_encoder.values()) / n_draws,
        }

    summary = {strategy: summarize(groups[strategy]) for strategy in strategies}
    result = {
        **summary['point_5s_default'], 'n_draws': int(n_draws), 'strategies': summary,
        'full_retraining_diff_full_rate': reference_diff / total,
        'ablation_diff_full_rate': ablation_full_diff / total,
        'ablation_diff_same_draw_rate': ablation_draw_diff / total,
    }
    if extended:
        result['mixed_15_seeds'] = summary['uniform_15s_ipc']
    return result


def compare_redundancy_estimators_bootstrap(dialogue_settings, n_draws=10000, alpha=0.05, seed=42):
    """Compare O_hat_all = O_F + Rec(ab) vs O_hat_probe = O_F + Rec(k*) vs O_hat_pool with paired & crossed CIs."""
    def _run_scheme(crossed):
        per_setting = {}
        err_all_draws = []
        err_probe_draws = []
        err_pool_draws = []
        err_plain_draws = []
        pt_plain, pt_all, pt_probe, pt_pool = [], [], [], []
        for idx, (name, cells) in enumerate(dialogue_settings.items()):
            pt, boot = _bootstrap_arm_scores(cells, n_draws=n_draws, seed=seed + idx, crossed=crossed)
            est_pt = compute_reliance_necessity_estimands(
                pt['F_11'], pt['F_01'], pt['F_10'], pt['F_00'], pt['T_01'], pt['T_10'], pt['T_00'],
            )
            e_pl_pt = abs(est_pt['O_F'] - est_pt['O'])
            e_al_pt = abs(est_pt['O_hat_all'] - est_pt['O'])
            e_pr_pt = abs(est_pt['O_hat_probe'] - est_pt['O'])
            e_po_pt = abs(est_pt['O_hat_pool'] - est_pt['O'])
            pt_plain.append(e_pl_pt)
            pt_all.append(e_al_pt)
            pt_probe.append(e_pr_pt)
            pt_pool.append(e_po_pt)

            rel_a = boot['F_11'] - boot['F_01']
            rel_b = boot['F_11'] - boot['F_10']
            rel_ab = boot['F_11'] - boot['F_00']
            nec_a = boot['F_11'] - boot['T_01']
            nec_b = boot['F_11'] - boot['T_10']
            nec_ab = boot['F_11'] - boot['T_00']
            rec_a = boot['T_01'] - boot['F_01']
            rec_b = boot['T_10'] - boot['F_10']
            rec_ab = boot['T_00'] - boot['F_00']
            rec_probe = np.where(rel_a >= rel_b, rec_a, rec_b)
            eta_pool = 0.5 * (rec_ab + rec_probe)

            o_true = nec_ab - nec_a - nec_b
            o_f = rel_ab - rel_a - rel_b
            e_pl = np.abs(o_f - o_true)
            e_al = np.abs((o_f + rec_ab) - o_true)
            e_pr = np.abs((o_f + rec_probe) - o_true)
            e_po = np.abs((o_f + eta_pool) - o_true)
            diff_al_minus_pr = e_al - e_pr

            lo_d, hi_d = np.percentile(diff_al_minus_pr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
            per_setting[name] = {
                'O_F': float(est_pt['O_F']),
                'O': float(est_pt['O']),
                'O_hat_all': float(est_pt['O_hat_all']),
                'O_hat_probe': float(est_pt['O_hat_probe']),
                'O_hat_pool': float(est_pt['O_hat_pool']),
                'abs_err_plain': float(e_pl_pt),
                'abs_err_all': float(e_al_pt),
                'abs_err_probe': float(e_pr_pt),
                'abs_err_pool': float(e_po_pt),
                'err_all_minus_probe': {
                    'mean': float(e_al_pt - e_pr_pt),
                    'ci_low': float(lo_d),
                    'ci_high': float(hi_d),
                },
            }
            err_plain_draws.append(e_pl)
            err_all_draws.append(e_al)
            err_probe_draws.append(e_pr)
            err_pool_draws.append(e_po)

        def _ci(arr, pt_val):
            lo, hi = np.percentile(arr, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
            return {'mean': float(pt_val), 'ci_low': float(lo), 'ci_high': float(hi)}

        mean_pl = np.mean(err_plain_draws, axis=0)
        mean_al = np.mean(err_all_draws, axis=0)
        mean_pr = np.mean(err_probe_draws, axis=0)
        mean_po = np.mean(err_pool_draws, axis=0)
        return {
            'per_setting': per_setting,
            'mae_plain': _ci(mean_pl, float(np.mean(pt_plain))),
            'mae_all': _ci(mean_al, float(np.mean(pt_all))),
            'mae_probe': _ci(mean_pr, float(np.mean(pt_probe))),
            'mae_pool': _ci(mean_po, float(np.mean(pt_pool))),
            'mae_all_minus_probe': _ci(mean_al - mean_pr, float(np.mean(pt_all) - np.mean(pt_probe))),
        }

    return {
        'n_draws': int(n_draws),
        'alpha': float(alpha),
        'paired': _run_scheme(crossed=False),
        'crossed': _run_scheme(crossed=True),
    }


def _accumulate_reliability_metrics(
    name,
    est_pt,
    nec_a_true,
    nec_b_true,
    nec_a_draw,
    nec_b_draw,
    hats,
    threshold,
    n_draws,
    state,
):
    keep_a_true = nec_a_true >= threshold
    keep_b_true = nec_b_true >= threshold
    keep_a_draw = nec_a_draw >= threshold
    keep_b_draw = nec_b_draw >= threshold

    key_map = {
        'none': 'none',
        'additive': 'additive',
        'proportional': 'proportional',
        'fixed_offset': 'fixed_offset',
        'control': 'shared',
        'control_and_probe': 'pooled',
    }
    for m, (ha, hb) in hats.items():
        ad = est_pt['accounts'][key_map[m]]
        state['abs'][m].extend([ad['abs_err_a'], ad['abs_err_b']])
        state['signed'][m].extend([ad['signed_err_a'], ad['signed_err_b']])

        # 1. Fixed full-sample reference (comparing resampled estimates against fixed full-sample Nec)
        ea_fix = np.abs(ha - nec_a_true)
        eb_fix = np.abs(hb - nec_b_true)
        state['pr_fix'][m][name] = float(np.mean(np.maximum(ea_fix, eb_fix) > threshold))
        wa_fix = (ha >= threshold) != keep_a_true
        wb_fix = (hb >= threshold) != keep_b_true
        state['wrong_fix'][m].append(float(0.5 * (np.mean(wa_fix) + np.mean(wb_fix))))
        for h_arr, k_true in ((ha, keep_a_true), (hb, keep_b_true)):
            if k_true:
                state['fd_fix_n'][m] += int(np.sum(h_arr < threshold))
                state['fd_fix_d'][m] += n_draws
            else:
                state['fk_fix_n'][m] += int(np.sum(h_arr >= threshold))
                state['fk_fix_d'][m] += n_draws

        # 2. Paired per-draw reference (comparing resampled estimates against same-draw retrained Nec)
        ea_pair = np.abs(ha - nec_a_draw)
        eb_pair = np.abs(hb - nec_b_draw)
        state['pr_pair'][m][name] = float(np.mean(np.maximum(ea_pair, eb_pair) > threshold))
        wa_pair = (ha >= threshold) != keep_a_draw
        wb_pair = (hb >= threshold) != keep_b_draw
        state['wrong_pair'][m].append(float(0.5 * (np.mean(wa_pair) + np.mean(wb_pair))))
        for h_arr, k_draw in ((ha, keep_a_draw), (hb, keep_b_draw)):
            n_keep = int(np.sum(k_draw))
            n_drop = int(n_draws - n_keep)
            state['fd_pair_n'][m] += int(np.sum(k_draw & (h_arr < threshold)))
            state['fd_pair_d'][m] += n_keep
            state['fk_pair_n'][m] += int(np.sum((~k_draw) & (h_arr >= threshold)))
            state['fk_pair_d'][m] += n_drop


def _init_reliability_state(methods):
    return {
        'abs': {m: [] for m in methods},
        'signed': {m: [] for m in methods},
        'pr_fix': {m: {} for m in methods},
        'wrong_fix': {m: [] for m in methods},
        'fk_fix_n': {m: 0 for m in methods},
        'fk_fix_d': {m: 0 for m in methods},
        'fd_fix_n': {m: 0 for m in methods},
        'fd_fix_d': {m: 0 for m in methods},
        'pr_pair': {m: {} for m in methods},
        'wrong_pair': {m: [] for m in methods},
        'fk_pair_n': {m: 0 for m in methods},
        'fk_pair_d': {m: 0 for m in methods},
        'fd_pair_n': {m: 0 for m in methods},
        'fd_pair_d': {m: 0 for m in methods},
    }


def _finalize_reliability_state(methods, state, scheme, n_draws, threshold, fixed_offset):
    out = {}
    for m in methods:
        signed = state['signed'][m]
        out[m] = {
            'mean_abs_error': float(np.mean(state['abs'][m])) if state['abs'][m] else 0.0,
            'signed_mean_error': float(np.mean(signed)) if signed else 0.0,
            'n_positive': int(sum(1 for v in signed if v > 1e-12)),
            'n_costs': len(signed),
            # Fixed full-sample reference
            'pr_largest_error_gt_tau': state['pr_fix'][m],
            'wrong_decision_rate': float(np.mean(state['wrong_fix'][m])) if state['wrong_fix'][m] else 0.0,
            'false_keep_rate': (
                float(state['fk_fix_n'][m] / state['fk_fix_d'][m]) if state['fk_fix_d'][m] > 0 else 0.0
            ),
            'false_drop_rate': (
                float(state['fd_fix_n'][m] / state['fd_fix_d'][m]) if state['fd_fix_d'][m] > 0 else 0.0
            ),
            # Paired same-draw retrained reference
            'paired_pr_largest_error_gt_tau': state['pr_pair'][m],
            'paired_wrong_decision_rate': float(np.mean(state['wrong_pair'][m])) if state['wrong_pair'][m] else 0.0,
            'paired_false_keep_rate': (
                float(state['fk_pair_n'][m] / state['fk_pair_d'][m]) if state['fk_pair_d'][m] > 0 else 0.0
            ),
            'paired_false_drop_rate': (
                float(state['fd_pair_n'][m] / state['fd_pair_d'][m]) if state['fd_pair_d'][m] > 0 else 0.0
            ),
        }
    return {
        'bootstrap_scheme': scheme,
        'n_draws': int(n_draws),
        'threshold': float(threshold),
        'fixed_offset': float(fixed_offset),
        'methods': out,
    }


def evaluate_calibration_reliability_crossed(
    dialogue_settings,
    threshold=0.15,
    fixed_offset=0.20,
    n_draws=10000,
    seed=42,
    chunk_size=1000,
):
    """Reliability and keep/drop decision error via 10,000 crossed bootstrap draws resampling both test dialogues and seeds independently (Table 11a & Appendix D.2).

    Reports both fixed full-sample reference rates and paired per-draw retrained reference rates.
    """
    methods = ('none', 'additive', 'proportional', 'fixed_offset', 'control', 'control_and_probe')
    state = _init_reliability_state(methods)

    for idx, (name, cells) in enumerate(dialogue_settings.items()):
        pt, boot = _bootstrap_arm_scores(
            cells, n_draws=n_draws, seed=seed + idx, crossed=True, chunk_size=chunk_size
        )
        nec_a_true = pt['F_11'] - pt['T_01']
        nec_b_true = pt['F_11'] - pt['T_10']
        est_pt = calibrate_four_accounts(
            pt['F_11'], pt['F_01'], pt['F_10'], pt['F_00'], pt['T_01'], pt['T_10'], pt['T_00'],
            threshold=threshold, fixed_offset=fixed_offset,
        )

        rel_a = boot['F_11'] - boot['F_01']
        rel_b = boot['F_11'] - boot['F_10']
        rel_ab = boot['F_11'] - boot['F_00']
        nec_a_draw = boot['F_11'] - boot['T_01']
        nec_b_draw = boot['F_11'] - boot['T_10']
        nec_ab = boot['F_11'] - boot['T_00']
        rec_a = boot['T_01'] - boot['F_01']
        rec_b = boot['T_10'] - boot['F_10']
        rec_ab = boot['T_00'] - boot['F_00']
        rec_probe = np.where(rel_a >= rel_b, rec_a, rec_b)
        eta_pool = 0.5 * (rec_ab + rec_probe)
        ratio = np.where(np.abs(rel_ab) > 1e-12, nec_ab / np.where(np.abs(rel_ab) > 1e-12, rel_ab, 1.0), 1.0)

        hats = {
            'none': (rel_a, rel_b),
            'additive': (rel_a - 0.5 * rec_ab, rel_b - 0.5 * rec_ab),
            'proportional': (rel_a * ratio, rel_b * ratio),
            'fixed_offset': (rel_a - fixed_offset, rel_b - fixed_offset),
            'control': (rel_a - rec_ab, rel_b - rec_ab),
            'control_and_probe': (rel_a - eta_pool, rel_b - eta_pool),
        }
        _accumulate_reliability_metrics(
            name, est_pt, nec_a_true, nec_b_true, nec_a_draw, nec_b_draw, hats, threshold, n_draws, state
        )

    return _finalize_reliability_state(
        methods, state, 'crossed_dialogues_and_seeds', n_draws, threshold, fixed_offset
    )


def evaluate_calibration_reliability(
    per_seed_settings,
    threshold=0.15,
    fixed_offset=0.20,
    n_draws=10000,
    seed=42,
):
    """Reliability and keep/drop decision error (Table 11a).

    Uses 10,000 crossed bootstrap draws resampling both test dialogues and seeds independently when
    per-dialogue records or confusion matrices are provided, or falls back to seed-only resampling
    for scalar per-seed score arrays. Reports both fixed-reference and paired-per-draw decision rates.
    """
    if _is_dialogue_record_settings(per_seed_settings):
        return evaluate_calibration_reliability_crossed(
            per_seed_settings,
            threshold=threshold,
            fixed_offset=fixed_offset,
            n_draws=n_draws,
            seed=seed,
        )

    rng = np.random.RandomState(seed)
    methods = ('none', 'additive', 'proportional', 'fixed_offset', 'control', 'control_and_probe')
    state = _init_reliability_state(methods)

    for name, cells in per_seed_settings.items():
        f_11 = np.asarray(cells['F_11'], dtype=np.float64)
        f_01 = np.asarray(cells['F_01'], dtype=np.float64)
        f_10 = np.asarray(cells['F_10'], dtype=np.float64)
        f_00 = np.asarray(cells['F_00'], dtype=np.float64)
        t_01 = np.asarray(cells['T_01'], dtype=np.float64)
        t_10 = np.asarray(cells['T_10'], dtype=np.float64)
        t_00 = np.asarray(cells['T_00'], dtype=np.float64)

        n_seeds = len(f_11)
        nec_a_true = float(np.mean(f_11 - t_01))
        nec_b_true = float(np.mean(f_11 - t_10))
        est_pt = calibrate_four_accounts(
            float(np.mean(f_11)), float(np.mean(f_01)), float(np.mean(f_10)), float(np.mean(f_00)),
            float(np.mean(t_01)), float(np.mean(t_10)), float(np.mean(t_00)),
            threshold=threshold, fixed_offset=fixed_offset,
        )

        idx = rng.randint(0, n_seeds, size=(n_draws, n_seeds))
        m_f11 = f_11[idx].mean(axis=1)
        m_f01 = f_01[idx].mean(axis=1)
        m_f10 = f_10[idx].mean(axis=1)
        m_f00 = f_00[idx].mean(axis=1)
        m_t01 = t_01[idx].mean(axis=1)
        m_t10 = t_10[idx].mean(axis=1)
        m_t00 = t_00[idx].mean(axis=1)

        rel_a = m_f11 - m_f01
        rel_b = m_f11 - m_f10
        rel_ab = m_f11 - m_f00
        nec_a_draw = m_f11 - m_t01
        nec_b_draw = m_f11 - m_t10
        nec_ab = m_f11 - m_t00
        rec_a = m_t01 - m_f01
        rec_b = m_t10 - m_f10
        rec_ab = m_t00 - m_f00
        rec_probe = np.where(rel_a >= rel_b, rec_a, rec_b)
        eta_pool = 0.5 * (rec_ab + rec_probe)
        ratio = np.where(np.abs(rel_ab) > 1e-12, nec_ab / np.where(np.abs(rel_ab) > 1e-12, rel_ab, 1.0), 1.0)

        hats = {
            'none': (rel_a, rel_b),
            'additive': (rel_a - 0.5 * rec_ab, rel_b - 0.5 * rec_ab),
            'proportional': (rel_a * ratio, rel_b * ratio),
            'fixed_offset': (rel_a - fixed_offset, rel_b - fixed_offset),
            'control': (rel_a - rec_ab, rel_b - rec_ab),
            'control_and_probe': (rel_a - eta_pool, rel_b - eta_pool),
        }
        _accumulate_reliability_metrics(
            name, est_pt, nec_a_true, nec_b_true, nec_a_draw, nec_b_draw, hats, threshold, n_draws, state
        )

    return _finalize_reliability_state(methods, state, 'seeds_only', n_draws, threshold, fixed_offset)


def evaluate_single_seed_calibration(per_seed_settings):
    """Compare 5-seed control vs single-seed control calibration error (Appendix D.2)."""
    multi_errs, single_errs, control_sds = [], [], []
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
        if len(rec_ab_seeds) > 1:
            control_sds.append(float(np.std(rec_ab_seeds, ddof=1)))

        multi_errs.extend([abs((rel_a - eta_mean) - nec_a), abs((rel_b - eta_mean) - nec_b)])
        for eta_s in rec_ab_seeds:
            single_errs.extend([abs((rel_a - float(eta_s)) - nec_a), abs((rel_b - float(eta_s)) - nec_b)])

    return {
        'multi_seed_mae': float(np.mean(multi_errs)),
        'multi_seed_max': float(np.max(multi_errs)),
        'single_seed_mae': float(np.mean(single_errs)),
        'single_seed_max': float(np.max(single_errs)),
        'control_recovery_mean_sd': float(np.mean(control_sds)) if control_sds else 0.0,
    }


def evaluate_kpath_calibration(
    j_score=None,
    f_singles=None,
    t_singles=None,
    f_all=None,
    t_all=None,
    shared_keys=None,
    fixed_offset=0.20,
    keeps_param_count=True,
    shared_upstream_source=True,
    probe_threshold=0.08,
    borderline_band=(0.10, 0.20),
    n_seeds=5,
    decision_threshold=0.15,
    reference_offset=None,
    is_frozen=None,
    *,
    rel_singles=None,
    nec_singles=None,
    rel_all=None,
    nec_all=None,
):
    """Evaluate K-pathway (K=4, K=6, etc.) calibration with control, fixed offset, pooled offset, and protocol (Table 12).

    Accepts either absolute arm scores (j_score, f_singles, t_singles, f_all, t_all) or
    direct relative differences (rel_singles, nec_singles, rel_all, nec_all).
    """
    if rel_singles is not None and nec_singles is not None:
        names = list(rel_singles.keys())
        rel_singles = {k: float(rel_singles[k]) for k in names}
        nec_singles = {k: float(nec_singles[k]) for k in names}
        rec_singles = {k: float(rel_singles[k] - nec_singles[k]) for k in names}
        rel_all = float(rel_all)
        nec_all = float(nec_all)
        rec_all = float(rel_all - nec_all)
    else:
        names = list(f_singles.keys())
        rel_singles = {k: float(j_score - f_singles[k]) for k in names}
        nec_singles = {k: float(j_score - t_singles[k]) for k in names}
        rec_singles = {k: float(t_singles[k] - f_singles[k]) for k in names}
        rel_all = float(j_score - f_all)
        nec_all = float(j_score - t_all)
        rec_all = float(t_all - f_all)
    ratio = (nec_all / rel_all) if abs(rel_all) > 1e-12 else 1.0

    protocol = check_calibration_protocol(
        rel_singles,
        rec_all,
        rec_singles=rec_singles,
        keeps_param_count=keeps_param_count,
        shared_upstream_source=shared_upstream_source,
        probe_threshold=probe_threshold,
        borderline_band=borderline_band,
        n_seeds=n_seeds,
        reference_offset=reference_offset,
    )
    probe_key = protocol['probe_key']
    rec_probe = protocol['rec_probe']
    eta_pool = protocol['eta_pool']

    rows = {}
    errs_plain, errs_prop, errs_fixed, errs_shared, errs_probe, errs_pooled = [], [], [], [], [], []
    non_probe_shared, non_probe_probe, non_probe_pooled = [], [], []
    for k in names:
        rel_k = rel_singles[k]
        nec_k = nec_singles[k]
        rec_k = rec_singles[k]
        hat_shared = rel_k - rec_all
        hat_probe = rel_k - rec_probe
        hat_pooled = rel_k - eta_pool
        hat_fixed = rel_k - float(fixed_offset)
        hat_prop = rel_k * ratio

        e_plain = abs(rel_k - nec_k)
        e_prop = abs(hat_prop - nec_k)
        e_fixed = abs(hat_fixed - nec_k)
        e_shared = abs(hat_shared - nec_k)
        e_probe = abs(hat_probe - nec_k)
        e_pooled = abs(hat_pooled - nec_k)

        errs_plain.append(e_plain)
        errs_prop.append(e_prop)
        errs_fixed.append(e_fixed)
        errs_shared.append(e_shared)
        errs_probe.append(e_probe)
        errs_pooled.append(e_pooled)
        if k != probe_key:
            non_probe_shared.append(e_shared)
            non_probe_probe.append(e_probe)
            non_probe_pooled.append(e_pooled)

        rows[k] = {
            'is_probe': k == probe_key,
            'Rel': rel_k,
            'Nec': nec_k,
            'Rec': rec_k,
            'Nec_hat_control': float(hat_shared),
            'Nec_hat_probe': float(hat_probe),
            'Nec_hat_pooled': float(hat_pooled),
            'Nec_hat_fixed': float(hat_fixed),
            'Nec_hat_prop': float(hat_prop),
            'abs_err_plain': float(e_plain),
            'abs_err_prop': float(e_prop),
            'abs_err_fixed': float(e_fixed),
            'abs_err_control': float(e_shared),
            'abs_err_probe': float(e_probe),
            'abs_err_pooled': float(e_pooled),
        }

    new_vs_shared_gap = None
    if shared_keys is not None:
        shared_set = set(shared_keys)
        sh_recs = [rows[k]['Rec'] for k in names if k in shared_set]
        nw_recs = [rows[k]['Rec'] for k in names if k not in shared_set]
        if sh_recs and nw_recs:
            new_vs_shared_gap = float(np.mean(nw_recs) - np.mean(sh_recs))

    return {
        'K': len(names),
        'control': {'Rel': rel_all, 'Nec': nec_all, 'Rec': rec_all},
        'pathways': rows,
        'protocol': protocol,
        'decision_comparison': compare_pathway_decisions(
            rel_singles, nec_singles, rec_all, protocol, fixed_offset=fixed_offset,
            threshold=decision_threshold, n_seeds=n_seeds, is_frozen=is_frozen,
        ),
        'mae_plain': float(np.mean(errs_plain)),
        'mae_prop': float(np.mean(errs_prop)),
        'mae_fixed': float(np.mean(errs_fixed)),
        'max_err_fixed': float(np.max(errs_fixed)),
        'mae_control': float(np.mean(errs_shared)),
        'max_err_control': float(np.max(errs_shared)),
        'mae_probe': float(np.mean(errs_probe)),
        'max_err_probe': float(np.max(errs_probe)),
        'mae_pooled': float(np.mean(errs_pooled)),
        'max_err_pooled': float(np.max(errs_pooled)),
        'non_probe_mae_control': float(np.mean(non_probe_shared)) if non_probe_shared else None,
        'non_probe_max_control': float(np.max(non_probe_shared)) if non_probe_shared else None,
        'non_probe_mae_probe': float(np.mean(non_probe_probe)) if non_probe_probe else None,
        'non_probe_max_probe': float(np.max(non_probe_probe)) if non_probe_probe else None,
        'non_probe_mae_pooled': float(np.mean(non_probe_pooled)) if non_probe_pooled else None,
        'non_probe_max_pooled': float(np.max(non_probe_pooled)) if non_probe_pooled else None,
        'new_minus_shared_recovery': new_vs_shared_gap,
    }


def ablation_error_rule(c_j, eta):
    """Systematic error -c_J * eta from Proposition 1 (Eq. 9)."""
    return -c_j * eta


def proposition1_bounds(c_j, c_s, delta, all_key=None):
    """Proposition 1 and calibrated error bounds (Section 4.3 & Appendix A.3)."""
    raw_bound = float(delta * sum(abs(v) for v in c_s.values()))
    cal_bound = None
    if all_key is not None:
        cal_bound = float(delta * sum(abs(v + (c_j if k == all_key else 0.0)) for k, v in c_s.items()))
    return {'raw_bias_coeff': -float(c_j), 'raw_abs_bound': raw_bound, 'calibrated_abs_bound': cal_bound}


def local_quadratic_recovery(g_a, g_b, hessian):
    """Local quadratic model of retraining recovery (Eq. 15, Appendix A.4)."""
    ga = np.asarray(g_a, dtype=np.float64)
    gb = np.asarray(g_b, dtype=np.float64)
    h_mat = np.asarray(hessian, dtype=np.float64)
    inv_ga = np.linalg.solve(h_mat, ga)
    inv_gb = np.linalg.solve(h_mat, gb)
    r_a = 0.5 * float(np.dot(ga, inv_ga))
    r_b = 0.5 * float(np.dot(gb, inv_gb))
    cross = float(np.dot(ga, inv_gb))
    return {'R_a': r_a, 'R_b': r_b, 'cross': cross, 'R_ab_additive_grad': r_a + r_b + cross}


def branch_stability_bound(candidates, w_g, delta_h):
    """Fixed-weight GATE output-drift bound from softmax oscillation (Appendix A.2)."""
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


def filter_dialogue_subset(dialogue_records, subset_name):
    """Filter turns i >= 1 in each dialogue into emotion_shift/stable or speaker_switch/same (Appendix C.3)."""
    filtered = []
    for rec in dialogue_records:
        if 'cm' in rec:
            subset_cms = rec.get('subset_cms', {})
            if subset_name not in subset_cms:
                raise ValueError('Subset analysis requires subset confusion matrices or turn-level prediction files')
            filtered.append({'id': rec['id'], 'cm': subset_cms[subset_name]})
            continue
        y = rec['labels']
        p = rec['preds']
        spk = rec['speakers']
        probs = rec.get('probs')
        fy, fp, fs, fprob = [], [], [], []
        for i in range(1, len(y)):
            if subset_name == 'emotion_shift':
                keep = y[i] != y[i - 1]
            elif subset_name == 'emotion_stable':
                keep = y[i] == y[i - 1]
            elif subset_name == 'speaker_switch':
                keep = spk[i] != spk[i - 1]
            elif subset_name == 'speaker_same':
                keep = spk[i] == spk[i - 1]
            else:
                raise ValueError(f'Unknown subset: {subset_name}')
            if keep:
                fy.append(y[i])
                fp.append(p[i])
                fs.append(spk[i])
                if probs is not None:
                    fprob.append(probs[i])
        entry = {'id': rec['id'], 'labels': fy, 'preds': fp, 'speakers': fs}
        if probs is not None:
            entry['probs'] = fprob
        filtered.append(entry)
    return filtered


def _dialogue_confusion_tensor(arm_seeds, n_classes):
    cms_by_seed = []
    for seed_records in arm_seeds:
        cms = np.zeros((len(seed_records), n_classes, n_classes), dtype=np.float64)
        for d, rec in enumerate(seed_records):
            if 'cm' in rec:
                cms[d] = rec['cm']
                continue
            for yt, yp in zip(rec['labels'], rec['preds']):
                if 0 <= yt < n_classes and 0 <= yp < n_classes:
                    cms[d, yt, yp] += 1.0
        cms_by_seed.append(cms)
    return cms_by_seed


def evaluate_subset_contrasts(records_by_arm, weights, n_classes=None, n_draws=10000, alpha=0.05, seed=42):
    """Subset contrasts (emotion shifts vs stable turns; speaker switches vs same) with class-proportion matching (Appendix C.3)."""
    arms = list(weights.keys())
    records_by_arm = align_dialogue_records({a: records_by_arm[a] for a in arms})
    if n_classes is None:
        n_classes = _infer_n_classes({a: records_by_arm[a] for a in arms})
    n_union, seed_union_indices, shared_across_seeds = _build_dialogue_union_index(records_by_arm)

    reference_seeds = records_by_arm[arms[0]]
    overall_counts = np.zeros(n_classes, dtype=np.float64)
    for ref_seed in reference_seeds:
        ref_subsets = [filter_dialogue_subset(ref_seed, subset) for subset in ('emotion_shift', 'emotion_stable')]
        for cm_s in _dialogue_confusion_tensor(ref_subsets, n_classes):
            overall_counts += cm_s.sum(axis=(0, 2))
    target_shares = overall_counts / max(overall_counts.sum(), 1.0)

    def _subset_pair(sub_pos, sub_neg):
        pos_arms = {a: [filter_dialogue_subset(s, sub_pos) for s in records_by_arm[a]] for a in arms}
        neg_arms = {a: [filter_dialogue_subset(s, sub_neg) for s in records_by_arm[a]] for a in arms}

        ci_pos = paired_contrast_bootstrap_ci(pos_arms, weights, n_draws=n_draws, alpha=alpha, seed=seed)
        ci_neg = paired_contrast_bootstrap_ci(neg_arms, weights, n_draws=n_draws, alpha=alpha, seed=seed)

        combined_arms = {}
        combined_weights = {}
        for a, w in weights.items():
            combined_arms[f'{sub_pos}:{a}'] = pos_arms[a]
            combined_weights[f'{sub_pos}:{a}'] = float(w)
            combined_arms[f'{sub_neg}:{a}'] = neg_arms[a]
            combined_weights[f'{sub_neg}:{a}'] = -float(w)
        ci_diff = paired_contrast_bootstrap_ci(
            combined_arms, combined_weights, n_draws=n_draws, alpha=alpha, seed=seed
        )

        pos_cms = {a: _dialogue_confusion_tensor(pos_arms[a], n_classes) for a in arms}
        neg_cms = {a: _dialogue_confusion_tensor(neg_arms[a], n_classes) for a in arms}
        n_seeds = len(records_by_arm[arms[0]])
        all_seeds = list(range(n_seeds))
        rng = np.random.RandomState(seed)

        def _std_eval(cms_dict, u_w):
            vals = []
            for s in all_seeds:
                w_s = u_w if shared_across_seeds else u_w[seed_union_indices[s]]
                val = 0.0
                for a, w in weights.items():
                    cm = np.tensordot(w_s, cms_dict[a][s], axes=(0, 0))
                    val += float(w) * _standardize_cm_wf1(cm, target_shares)
                vals.append(val)
            return float(np.mean(vals))

        ones = np.ones(n_union, dtype=np.float64)
        std_pos_pt = _std_eval(pos_cms, ones)
        std_neg_pt = _std_eval(neg_cms, ones)
        std_diff_pt = std_pos_pt - std_neg_pt
        std_diffs = np.empty(n_draws, dtype=np.float64)
        for k in range(n_draws):
            if shared_across_seeds:
                draws = rng.randint(0, n_union, size=n_union)
                counts = np.bincount(draws, minlength=n_union).astype(np.float64)
            else:
                counts = _draw_union_counts(rng, n_union, seed_union_indices, all_seeds)
            std_diffs[k] = _std_eval(pos_cms, counts) - _std_eval(neg_cms, counts)
        s_lo, s_hi = np.percentile(std_diffs, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])

        return {
            sub_pos: ci_pos,
            sub_neg: ci_neg,
            'difference': ci_diff,
            'class_matched': {
                sub_pos: std_pos_pt,
                sub_neg: std_neg_pt,
                'difference': {'mean': float(std_diff_pt), 'ci_low': float(s_lo), 'ci_high': float(s_hi)},
            },
        }

    return {
        'emotion_shift_vs_stable': _subset_pair('emotion_shift', 'emotion_stable'),
        'speaker_switch_vs_same': _subset_pair('speaker_switch', 'speaker_same'),
    }
