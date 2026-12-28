import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import evaluate_recovery_suite


def plot_relnec(suite, out_path, ni_margin=0.15):
    """Figure 3: Reliance (left, open) and necessity (right, filled) on MELD and IEMOCAP S5."""
    per = suite['per_setting']
    # Find MELD and IEMOCAP bias & whole-dynamic entries if present
    panels = []
    for title, bias_keys, whole_keys in (
        ('(a) MELD', ('MELD-F', 'MELD', 'meld'), ('MELD-F_whole', 'MELD_whole', 'meld_whole')),
        ('(b) IEMOCAP S5', ('S5', 'IEMOCAP', 'iemocap'), ('S5_whole', 'IEMOCAP_whole', 'iemocap_whole')),
    ):
        b_name = next((k for k in bias_keys if k in per), None)
        w_name = next((k for k in whole_keys if k in per), None)
        if b_name or w_name:
            panels.append((title, b_name, w_name))

    if not panels:
        return False

    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    styles = [
        ('Router (whole)', '#1667AF', 'o', True, 'a'),
        ('Experts (whole)', '#AB511C', 'o', True, 'b'),
        ('Router (bias)', '#116D62', 's', False, 'a'),
        ('Experts (bias)', '#B47418', 's', False, 'b'),
    ]
    for ax, (title, b_name, w_name) in zip(axes, panels):
        ax.axhspan(-0.35, ni_margin, color='#EAF4F0', alpha=0.75, zorder=0)
        ax.axhline(0.0, color='#999999', linewidth=0.8, linestyle=':')
        ax.axhline(ni_margin, color='#116D62', linewidth=0.9, linestyle='--')
        for label, color, marker, is_whole, path in styles:
            key = w_name if is_whole else b_name
            if not key or per[key].get('recovery_only', False):
                continue
            est = per[key]['estimands']
            if est[f'Rel_{path}'] is None or est[f'Nec_{path}'] is None:
                continue
            rel = est[f'Rel_{path}']
            nec = est[f'Nec_{path}']
            ax.plot([0, 1], [rel, nec], color=color, linestyle='-' if is_whole else '--', linewidth=1.4)
            ax.scatter([0], [rel], facecolors='white', edgecolors=color, marker=marker, s=48, zorder=4)
            ax.scatter([1], [nec], color=color, marker=marker, s=48, zorder=4, label=label)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Fixed\n(Rel.)', 'Retrained\n(Nec.)'], fontsize=8.5)
        ax.set_xlim(-0.35, 1.35)
        ax.set_title(title, fontsize=9.5)
    axes[0].set_ylabel('W-F1 loss (points)')
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    return True


def plot_recovery_vs_damage(suite, out_path):
    """Figure 4: Recovery against damage for the 21 bias removals (Router, Experts, Both, Additive pred.)."""
    per = suite['per_setting']
    bias_names = [
        n for n, v in per.items()
        if not v.get('recovery_only', False)
        and v['group'] in ('first_two', 'law_found', 'other_five', 'law_checked')
    ]
    if not bias_names:
        bias_names = [
            n for n, v in per.items()
            if not v.get('recovery_only', False)
            and v['group'] not in ('whole', 'whole_dynamic', 'whole_additive')
        ]

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    r_d, r_r = [], []
    e_d, e_r = [], []
    both_d, both_r, add_r = [], [], []
    for name in bias_names:
        est = per[name]['estimands']
        r_d.append(est['Rel_a'])
        r_r.append(est['Rec_a'])
        e_d.append(est['Rel_b'])
        e_r.append(est['Rec_b'])
        both_d.append(est['Rel_ab'])
        both_r.append(est['Rec_ab'])
        add_r.append(est['Rec_a'] + est['Rec_b'])

    all_rec = r_r + e_r + both_r
    if all_rec:
        lo, hi = min(all_rec), max(all_rec)
        ax.axhspan(lo, hi, color='#E7F2FC', alpha=0.8, zorder=0, label=f'All recoveries ({lo:.2f}–{hi:.2f})')

    ax.scatter(r_d, r_r, color='#1B365D', marker='o', s=42, zorder=4, label='Router')
    ax.scatter(e_d, e_r, color='#116D62', marker='s', s=42, zorder=4, label='Experts')
    ax.scatter(both_d, both_r, color='#1B365D', marker='^', s=48, zorder=4, label='Both (measured)')
    ax.scatter(both_d, add_r, facecolors='none', edgecolors='#C0392B', marker='^', s=48, zorder=4, label='Additive pred.')

    single_d = r_d + e_d
    single_r = r_r + e_r
    if single_d:
        slope = float(np.dot(single_d, single_r) / max(np.dot(single_d, single_d), 1e-12))
        xs = np.linspace(0.0, max(both_d + single_d) * 1.05, 100)
        ax.plot(xs, slope * xs, '--', color='#555555', linewidth=1.0, label='Proportional fit')

    ax.set_xlabel('Ablation damage (W-F1 points)')
    ax.set_ylabel('Recovery (points)')
    ax.legend(fontsize=7.8, frameon=False, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_calibration_all(suite, out_path, ni_margin=0.15):
    """Figure 5: Ablation vs calibrated estimates for (a) removal costs, (b) redundancy, (c) repair overlap Omega."""
    per = suite['per_setting']
    names = [
        n for n, v in per.items()
        if not v.get('recovery_only', False)
        and v['group'] in ('first_two', 'law_found', 'other_five', 'law_checked', 'whole', 'whole_dynamic')
    ]
    if not names:
        names = [n for n, v in per.items() if not v.get('recovery_only', False)]

    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.6))

    ax = axes[0]
    lims = [-0.25, 1.05]
    ax.plot(lims, lims, '--', color='gray', linewidth=0.9)
    ax.axvline(ni_margin, color='#999999', linestyle=':', linewidth=0.8)
    ax.axhline(ni_margin, color='#999999', linestyle=':', linewidth=0.8)
    for name in names:
        est = per[name]['estimands']
        is_whole = per[name]['group'] in ('whole', 'whole_dynamic', 'whole_additive')
        color = '#D97706' if is_whole else '#1B365D'
        marker = 'D' if is_whole else 'o'
        ax.scatter(est['Nec_a'], est['Rel_a'], facecolors='none', edgecolors='#C0392B', s=36)
        ax.scatter(est['Nec_b'], est['Rel_b'], facecolors='none', edgecolors='#C0392B', s=36)
        ax.scatter(est['Nec_a'], est['Nec_hat_a'], color=color, marker=marker, s=36)
        ax.scatter(est['Nec_b'], est['Nec_hat_b'], color=color, marker=marker, s=36)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Retrained (pts)')
    ax.set_ylabel('Estimate (pts)')
    ax.set_title('(a) Removal costs')

    ax = axes[1]
    olims = [-0.20, 0.70]
    ax.plot(olims, olims, '--', color='gray', linewidth=0.9)
    for name in names:
        est = per[name]['estimands']
        is_whole = per[name]['group'] in ('whole', 'whole_dynamic', 'whole_additive')
        color = '#D97706' if is_whole else '#1B365D'
        marker = 'D' if is_whole else 'o'
        ax.scatter(est['O'], est['O_F'], facecolors='none', edgecolors='#C0392B', s=36)
        ax.scatter(est['O'], est['O_hat'], color=color, marker=marker, s=36)
    ax.set_xlim(olims)
    ax.set_ylim(olims)
    ax.set_xlabel('Retrained (pts)')
    ax.set_ylabel('Estimate (pts)')
    ax.set_title('(b) Redundancy')

    ax = axes[2]
    x_pos = np.arange(len(names))
    omegas = [per[n]['estimands']['Omega'] for n in names]
    colors = [
        '#D97706' if per[n]['group'] in ('whole', 'whole_dynamic', 'whole_additive') else '#1B365D'
        for n in names
    ]
    bars = ax.bar(x_pos, omegas, color=colors, width=0.62)
    ax.axhline(0.0, color='gray', linestyle='--', linewidth=0.9)
    for bar, val in zip(bars, omegas):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.015, f'{val:.2f}', ha='center', va='bottom', fontsize=7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=7.5)
    ax.set_ylabel('Overlap Omega (pts)')
    ax.set_title('(c) Repair overlap (Omega = 0 if additive)')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_dynseeds(seeds_data, out_path):
    """Figure 6: Per-run W-F1 without/with bias and paired contrasts across seeds 42-46."""
    corpora = list(seeds_data.keys())
    fig, axes = plt.subplots(2, len(corpora), figsize=(4.0 * len(corpora), 5.2), sharex='col')
    if len(corpora) == 1:
        axes = np.asarray([[axes[0]], [axes[1]]])

    for col, corpus in enumerate(corpora):
        d = seeds_data[corpus]
        xs = np.arange(1, len(d['gate_phi']) + 1)
        ax_top = axes[0, col]
        for label, key_phi, key_zero, color, marker in (
            ('GATE', 'gate_phi', 'gate_zero', '#1667AF', 'o'),
            ('JOINT', 'joint_phi', 'joint_zero', '#116D62', 's'),
            ('INPUT', 'input_phi', 'input_zero', '#B14153', '^'),
        ):
            if key_phi in d:
                ax_top.plot(xs, d[key_phi], color=color, marker=marker, linestyle='-', label=f'{label}, Phi')
            if key_zero in d:
                ax_top.plot(xs, d[key_zero], color=color, marker=marker, markerfacecolor='white', linestyle='--', label=f'{label}, r=0')
        ax_top.set_title(corpus, fontsize=9.5)
        if col == 0:
            ax_top.set_ylabel('W-F1 (%)')

        ax_bot = axes[1, col]
        ax_bot.axhline(0.0, color='#999999', linestyle=':', linewidth=0.8)
        for label, key, color, marker in (
            ('R', 'R', '#1667AF', 'o'),
            ('R_sg', 'R_sg', '#116D62', '^'),
            ('Delta_int', 'Delta_int', '#65509D', 's'),
            ('E', 'E', '#B47418', 'd'),
        ):
            if key in d:
                ax_bot.plot(xs, d[key], color=color, marker=marker, label=label)
        ax_bot.set_xticks(xs)
        ax_bot.set_xlabel('Run index (seeds 42–46)')
        if col == 0:
            ax_bot.set_ylabel('Contrast (pts)')

    axes[0, 0].legend(fontsize=7.2, frameon=False, ncol=2)
    axes[1, 0].legend(fontsize=7.5, frameon=False, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_placement_extra(fig7_data, out_path):
    """Figure 7: Cross-corpus consistency of additive Delta_int (a) and other splits / visual features (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    ax = axes[0]
    scatter = fig7_data.get('cross_corpus', [])
    cat_style = {
        'core': ('#1B365D', 'o', 'Core & LN'),
        'ablation': ('#116D62', 's', '9-branch abl.'),
        'single_stream': ('#B47418', 'D', 'Single-stream'),
    }
    xs_all, ys_all = [], []
    plotted_cats = set()
    for item in scatter:
        x = float(item['s5'])
        y = float(item['meld_p'])
        xs_all.append(x)
        ys_all.append(y)
        cat = item.get('category', 'core')
        color, marker, cat_label = cat_style.get(cat, ('#1B365D', 'o', cat))
        ci_incl_0 = bool(item.get('ci_includes_zero', False))
        lbl = None if (cat in plotted_cats or ci_incl_0) else cat_label
        if lbl:
            plotted_cats.add(cat)
        if ci_incl_0:
            ax.scatter([x], [y], facecolors='white', edgecolors=color, marker='D', s=46, zorder=4)
        else:
            ax.scatter([x], [y], color=color, marker=marker, s=44, zorder=4, label=lbl)
        ax.annotate(item['name'], (x, y), xytext=(4, 2), textcoords='offset points', fontsize=6.5)
    if len(xs_all) >= 2:
        r_val = float(np.corrcoef(xs_all, ys_all)[0, 1])
        ax.text(0.05, 0.92, f'Cross-corpus r = {r_val:.2f}', transform=ax.transAxes, fontsize=8)
    ax.set_xlabel('IEMOCAP S5 interaction, Delta_int (pts)')
    ax.set_ylabel('MELD-P Delta_int (pts)')
    ax.set_title('(a) Cross-corpus consistency')
    ax.legend(fontsize=7.2, frameon=False, loc='lower right')

    ax = axes[1]
    stems = fig7_data.get('other_splits', [])
    x_pos = np.arange(len(stems))
    vals = [float(s['delta_int']) for s in stems]
    colors = ['#1667AF' if s.get('feature_group', 'wavlm') == 'wavlm' else '#116D62' for s in stems]
    bars = ax.bar(x_pos, vals, color=colors, width=0.55)
    for bar, s in zip(bars, stems):
        v = float(s['delta_int'])
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.01, f'+{v:.2f}', ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s['name'] for s in stems], rotation=22, ha='right', fontsize=7.5)
    ax.set_ylabel('Delta_int (pts)')
    ax.set_title('(b) Other splits and visual features')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_controls(fig8_data, out_path):
    """Figure 8: GATE lead over six conditioning controls (a) and gains over one-pass F_empty & redundancy O (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    ax = axes[0]
    ctrls = fig8_data.get('conditioning_controls', [])
    x_pos = np.arange(len(ctrls))
    width = 0.36
    s5_vals = [float(c['s5']) for c in ctrls]
    mc_vals = [float(c['meld_c']) for c in ctrls]
    ax.bar(x_pos - width / 2, s5_vals, width=width, color='#1B365D', label='IEMOCAP S5')
    ax.bar(x_pos + width / 2, mc_vals, width=width, color='#116D62', label='MELD-C')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([c['name'] for c in ctrls], rotation=20, ha='right', fontsize=7.5)
    ax.set_ylabel('GATE lead, Delta_int (pts)')
    ax.set_title('(a) GATE lead over six conditioning controls')
    ax.legend(fontsize=7.5, frameon=False)

    ax = axes[1]
    gains = fig8_data.get('onepass_gains', [])
    x_pos = np.arange(len(gains))
    w = 0.22
    ax.bar(x_pos - w, [float(g['gate']) for g in gains], width=w, color='#1667AF', label='GATE')
    ax.bar(x_pos, [float(g['joint']) for g in gains], width=w, color='#116D62', label='JOINT')
    ax.bar(x_pos + w, [float(g['input']) for g in gains], width=w, color='#B14153', label='INPUT')
    o_vals = [float(g['O']) for g in gains]
    ax.scatter(x_pos + 1.65 * w, o_vals, color='#65509D', marker='o', s=42, zorder=5, label='Redundancy O')
    for xp, ov in zip(x_pos + 1.65 * w, o_vals):
        ax.plot([xp, xp], [0.0, ov], color='#65509D', linewidth=1.3, zorder=4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([g['name'] for g in gains], rotation=18, ha='right', fontsize=7.5)
    ax.set_ylabel('Gain over F_0 / O (pts)')
    ax.set_title('(b) Gains over one-pass F_0 and redundancy O')
    ax.legend(fontsize=7.2, frameon=False, ncol=2)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--rq2-json')
    source.add_argument('--published', action='store_true', help='Render the published Figures 3–8 from their plotting sources')
    parser.add_argument('--seeds-json', default=None)
    parser.add_argument('--fig7-json', default=None)
    parser.add_argument('--fig8-json', default=None)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--threshold', type=float, default=0.15)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.published:
        destination = Path(args.out_dir)
        destination.mkdir(parents=True, exist_ok=True)
        names = ('relnec_large', 'recovery_large', 'calibration_all_large', 'dynseeds', 'placement_extra', 'controls')
        for name in names:
            with matplotlib.rc_context():
                source = Path(__file__).with_name('paper_figures') / f'{name}.py'
                runpy.run_path(str(source))['plot'](destination / f'{name}.pdf')
        print(json.dumps({'out_dir': args.out_dir, 'files': [f'{name}.pdf' for name in names]}))
        return
    with open(args.rq2_json, 'r', encoding='utf-8') as f:
        settings = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    suite = evaluate_recovery_suite(settings, threshold=args.threshold)

    files = []
    if plot_relnec(suite, os.path.join(args.out_dir, 'relnec.pdf'), ni_margin=args.threshold):
        files.append('relnec.pdf')
    plot_recovery_vs_damage(suite, os.path.join(args.out_dir, 'recovery.pdf'))
    files.append('recovery.pdf')
    plot_calibration_all(suite, os.path.join(args.out_dir, 'calibration_all.pdf'), ni_margin=args.threshold)
    files.append('calibration_all.pdf')

    if args.seeds_json:
        with open(args.seeds_json, 'r', encoding='utf-8') as f:
            seeds_data = json.load(f)
        plot_dynseeds(seeds_data, os.path.join(args.out_dir, 'dynseeds.pdf'))
        files.append('dynseeds.pdf')

    if args.fig7_json:
        with open(args.fig7_json, 'r', encoding='utf-8') as f:
            fig7_data = json.load(f)
        plot_placement_extra(fig7_data, os.path.join(args.out_dir, 'placement_extra.pdf'))
        files.append('placement_extra.pdf')

    if args.fig8_json:
        with open(args.fig8_json, 'r', encoding='utf-8') as f:
            fig8_data = json.load(f)
        plot_controls(fig8_data, os.path.join(args.out_dir, 'controls.pdf'))
        files.append('controls.pdf')

    print(json.dumps({'out_dir': args.out_dir, 'files': files}))


if __name__ == '__main__':
    main()
