"""Generate paper Figures 3-6 from published plotting scripts or fresh run summaries.

Paper figures in main.pdf:
  - Figure 3 (`relnec_large.pdf`): Cost of removing the summary or its bias from JOINT.
  - Figure 4 (`recovery_large.pdf`): Recovery against ablation damage across the seven bias settings.
  - Figure 5 (`calibration_costs.pdf`): Costs (a) and redundancy (b) by ablation and after calibration.
  - Figure 6 (`offsets_heatmap.pdf`): Mean absolute error of single-pathway costs by removal type.
"""
import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import evaluate_recovery_suite


def plot_relnec(suite, out_path, ni_margin=0.15):
    """Figure 3: Reliance (left, open) and necessity (right, filled) on MELD and IEMOCAP S5."""
    per = suite['per_setting']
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
        ('Router (whole)', '#24436B', 'o', True, 'a'),
        ('Experts (whole)', '#C04A3A', 'o', True, 'b'),
        ('Router (bias)', '#3D7EA6', 's', False, 'a'),
        ('Experts (bias)', '#B8761A', 's', False, 'b'),
    ]
    for ax, (title, b_name, w_name) in zip(axes, panels):
        ax.axhspan(-0.35, ni_margin, color='#E6F4F1', alpha=0.85, zorder=0)
        ax.axhline(0.0, color='#1C2530', linewidth=0.7)
        ax.axhline(ni_margin, color='#1F7A6E', linewidth=0.9, linestyle='--')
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
        ax.set_xticklabels(['Ablated\n(Rel)', 'Retrained\n(Nec)'], fontsize=8.5)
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
    """Figure 4: Recovery against ablation damage for the 21 bias removals."""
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
            and v['group'] not in ('whole', 'whole_dynamic', 'whole_additive', 'placebo')
        ]

    corpus_colors = {'MELD': '#2A5C9A', 'IEMOCAP': '#1F8A70', 'M3ED': '#C77F12'}
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    single_d, single_r, max_d = [], [], 0.0
    for name in bias_names:
        est = per[name]['estimands']
        color = corpus_colors.get(per[name].get('corpus', ''), '#24436B')
        rel_seq = [est['Rel_b'], est['Rel_a'], est['Rel_ab']]
        rec_seq = [est['Rec_b'], est['Rec_a'], est['Rec_ab']]
        ax.plot(rel_seq, rec_seq, color=color, linewidth=1.1, alpha=0.6, zorder=2)
        ax.scatter([est['Rel_b']], [est['Rec_b']], color=color, marker='s', s=40, zorder=4)
        ax.scatter([est['Rel_a']], [est['Rec_a']], color=color, marker='o', s=44, zorder=4)
        ax.scatter([est['Rel_ab']], [est['Rec_ab']], color=color, marker='^', s=50, zorder=4)
        ax.scatter([est['Rel_ab']], [est['Rec_a'] + est['Rec_b']], facecolors='none', edgecolors='#C04A3A', marker='^', s=48, zorder=3)
        single_d.extend([est['Rel_a'], est['Rel_b']])
        single_r.extend([est['Rec_a'], est['Rec_b']])
        max_d = max(max_d, est['Rel_ab'])

    if single_d:
        slope = float(np.dot(single_d, single_r) / max(np.dot(single_d, single_d), 1e-12))
        xs = np.linspace(0.0, max_d * 1.05, 100)
        ax.plot(xs, slope * xs, '--', color='#55606E', linewidth=1.0, label='Proportional fit')

    handles = [
        plt.Line2D([], [], ls='none', marker='s', color='#1C2530', label='Experts'),
        plt.Line2D([], [], ls='none', marker='o', color='#1C2530', label='Router'),
        plt.Line2D([], [], ls='none', marker='^', color='#1C2530', label='Both'),
        plt.Line2D([], [], ls='none', marker='^', mfc='none', mec='#C04A3A', label='Both, if additive'),
    ]
    ax.set_xlabel('Ablation damage (W-F1 points)')
    ax.set_ylabel('Recovery (points)')
    ax.legend(handles=handles, fontsize=7.8, frameon=False, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_calibration_costs(suite, out_path, ni_margin=0.15):
    """Figure 5: Costs (a) and redundancy (b) by ablation and after calibration, against retraining."""
    per = suite['per_setting']
    names = [
        n for n, v in per.items()
        if not v.get('recovery_only', False)
        and v['group'] in ('first_two', 'law_found', 'other_five', 'law_checked', 'whole', 'whole_dynamic')
    ]
    if not names:
        names = [n for n, v in per.items() if not v.get('recovery_only', False) and v['group'] != 'placebo']

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))

    ax = axes[0]
    lims = [-0.25, 0.48]
    ax.fill_between(lims, [x - 0.05 for x in lims], [x + 0.05 for x in lims], color='#DFF0ED', zorder=0, lw=0)
    ax.plot(lims, lims, color='#1F7A6E', linewidth=1.0, zorder=1)
    ax.fill_between([-0.25, ni_margin], ni_margin, 1.0, color='#FBF0EE', zorder=0, lw=0)
    ax.axvline(ni_margin, color='#1F7A6E', linestyle='--', linewidth=0.8)
    ax.axhline(ni_margin, color='#1F7A6E', linestyle='--', linewidth=0.8)
    for name in names:
        est = per[name]['estimands']
        is_whole = per[name]['group'] in ('whole', 'whole_dynamic', 'whole_additive')
        color = '#B8761A' if is_whole else '#24436B'
        for path, mk in (('a', 'o'), ('b', 's')):
            ax.scatter(est[f'Nec_{path}'], est[f'Rel_{path}'], facecolors='white', edgecolors='#C04A3A', marker=mk, s=36, zorder=3)
            ax.scatter(est[f'Nec_{path}'], est[f'Nec_hat_{path}'], color=color, marker='D' if is_whole else mk, s=36, zorder=4)
    ax.set_xlim(lims)
    ax.set_ylim(-0.10, 1.00)
    ax.set_xlabel('Retrained (points)')
    ax.set_ylabel('Estimate (points)')
    ax.set_title('(a) Removal costs')

    ax = axes[1]
    olims = [0.13, 0.63]
    ax.fill_between(olims, [x - 0.05 for x in olims], [x + 0.05 for x in olims], color='#DFF0ED', zorder=0, lw=0)
    ax.plot(olims, olims, color='#1F7A6E', linewidth=1.0, zorder=1)
    ax.axhline(0.0, color='#1C2530', linewidth=0.7)
    for name in names:
        est = per[name]['estimands']
        is_whole = per[name]['group'] in ('whole', 'whole_dynamic', 'whole_additive')
        color = '#B8761A' if is_whole else '#24436B'
        ax.scatter(est['O'], est['O_F'], facecolors='white', edgecolors='#C04A3A', marker='o', s=36, zorder=3)
        ax.scatter(est['O'], est['O_hat'], color=color, marker='D' if is_whole else 'o', s=36, zorder=4)
    ax.set_xlim(olims)
    ax.set_ylim(-0.27, 0.65)
    ax.set_xlabel('Retrained (points)')
    ax.set_title('(b) Redundancy')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_offsets_heatmap(suite, out_path):
    """Figure 6: Mean absolute error of n single-pathway costs by removal type and offset source."""
    row_specs = [
        ('bias_first_two', 'Bias, first two', False),
        ('bias_other_five', 'Bias, other five', False),
        ('bias_frozen_attn', 'Bias, frozen attn.', False),
        ('bias_separate_attn', 'Bias, separate attn.*', True),
        ('bias_four_pathways', 'Bias, four paths', False),
        ('whole_dynamic', 'Whole, dynamic*', True),
        ('whole_additive', 'Whole, additive', False),
        ('new_set_in_advance', 'New, set in advance', False),
    ]
    rows = []
    t9 = suite.get('table9', {})
    for key, label, excl in row_specs:
        if key not in t9:
            continue
        r = t9[key]
        vals = [r.get('ablation_mae'), r.get('fixed_mae'), r.get('per_pathway_mae'),
                r.get('control_mae'), r.get('control_plus_pathway_mae')]
        rows.append((label, r['n'], vals, excl))
    if not rows:
        return False

    cmap = LinearSegmentedColormap.from_list(
        'err_map',
        [(0.0, '#E3F2EF'), (0.14, '#F5F7FA'), (0.32, '#FCE5CF'), (0.65, '#EA9A7F'), (1.0, '#C85645')],
    )
    cols = ['Abl.', 'Fixed\n0.20', 'Per\npath', 'Con-\ntrol', '+\npath']
    fig, ax = plt.subplots(figsize=(5.4, 0.45 * len(rows) + 1.2))
    ax.set(xlim=(0, 100), ylim=(len(rows) + 2.2, 0))
    ax.set_axis_off()
    xs = [48.0, 59.0, 70.0, 82.0, 93.0]
    ax.text(0.5, 1.0, 'Removal (n)', ha='left', va='center', fontsize=8.5, fontweight='bold')
    for x, col in zip(xs, cols):
        ax.text(x, 1.0, col, ha='center', va='center', fontsize=8.0, fontweight='bold')
    for r_idx, (label, n_val, vals, excl) in enumerate(rows):
        y = 2.2 + r_idx * 0.95
        ax.text(0.5, y, f'{label} ({n_val})', ha='left', va='center', fontsize=8.0,
                color='#8E4326' if excl else '#1C2530')
        for c_idx, (x, v) in enumerate(zip(xs, vals)):
            if v is None:
                ax.text(x, y, '\u2014', ha='center', va='center', fontsize=8.0, color='#52606D')
                continue
            norm_v = min(1.0, (v / 0.42) ** 0.62)
            ec = '#24436B' if (c_idx == 3 and not excl) else 'white'
            lw = 1.0 if (c_idx == 3 and not excl) else 0.5
            ax.add_patch(Rectangle((x - 5.0, y - 0.38), 10.0, 0.76, facecolor=cmap(norm_v), edgecolor=ec, linewidth=lw))
            ax.text(x, y, f'{v:.3f}', ha='center', va='center', fontsize=7.6,
                    color='white' if norm_v > 0.78 else '#1C2530',
                    fontweight='bold' if (c_idx == 3 and not excl) else 'normal')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    return True


def parse_args():
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--rq2-json', help='Path to two-pathway summary JSON (e.g. results/table7_rq2_summary.json)')
    source.add_argument('--published', action='store_true', help='Render the published Figures 3-6 from scripts/paper_figures/')
    parser.add_argument('--kpath-json', default=None, help='Optional K>=4 summary JSON to populate the four-paths row of Figure 6')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--threshold', type=float, default=0.15)
    return parser.parse_args()


def main():
    args = parse_args()
    destination = Path(args.out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if args.published:
        names = ('relnec_large', 'recovery_large', 'calibration_costs', 'offsets_heatmap')
        for name in names:
            with matplotlib.rc_context():
                source = Path(__file__).with_name('paper_figures') / f'{name}.py'
                runpy.run_path(str(source))['plot'](destination / f'{name}.pdf')
        print(json.dumps({'out_dir': args.out_dir, 'files': [f'{name}.pdf' for name in names]}))
        return

    with open(args.rq2_json, 'r', encoding='utf-8') as f:
        settings = json.load(f)
    kpath_settings = None
    if args.kpath_json:
        with open(args.kpath_json, 'r', encoding='utf-8') as f:
            kpath_settings = json.load(f)
    suite = evaluate_recovery_suite(settings, threshold=args.threshold, kpath_settings=kpath_settings)

    files = []
    if plot_relnec(suite, os.path.join(args.out_dir, 'relnec_large.pdf'), ni_margin=args.threshold):
        files.append('relnec_large.pdf')
    plot_recovery_vs_damage(suite, os.path.join(args.out_dir, 'recovery_large.pdf'))
    files.append('recovery_large.pdf')
    plot_calibration_costs(suite, os.path.join(args.out_dir, 'calibration_costs.pdf'), ni_margin=args.threshold)
    files.append('calibration_costs.pdf')
    if plot_offsets_heatmap(suite, os.path.join(args.out_dir, 'offsets_heatmap.pdf')):
        files.append('offsets_heatmap.pdf')

    print(json.dumps({'out_dir': args.out_dir, 'files': files}))


if __name__ == '__main__':
    main()
