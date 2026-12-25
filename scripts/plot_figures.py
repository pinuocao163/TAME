import argparse
import json
import os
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


def plot_calibration_all(suite, out_path):
    per = suite['per_setting']
    names = list(per.keys())
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))

    ax = axes[0]
    for name in names:
        est = per[name]['estimands']
        color = '#1b365d' if per[name]['group'] != 'whole' else '#d97706'
        ax.scatter(est['Nec_a'], est['Rel_a'], facecolors='none', edgecolors='#c0392b', s=36)
        ax.scatter(est['Nec_b'], est['Rel_b'], facecolors='none', edgecolors='#c0392b', s=36)
        ax.scatter(est['Nec_a'], est['Nec_hat_a'], color=color, s=36)
        ax.scatter(est['Nec_b'], est['Nec_hat_b'], color=color, s=36)
    lims = [-0.25, 1.05]
    ax.plot(lims, lims, '--', color='gray', linewidth=0.9)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Retrained cost')
    ax.set_ylabel('Estimated cost')
    ax.set_title('(a) Pathway costs')

    ax = axes[1]
    for name in names:
        est = per[name]['estimands']
        color = '#1b365d' if per[name]['group'] != 'whole' else '#d97706'
        ax.scatter(est['O'], est['O_F'], facecolors='none', edgecolors='#c0392b', s=36)
        ax.scatter(est['O'], est['O_hat'], color=color, s=36)
    olims = [-0.15, 0.70]
    ax.plot(olims, olims, '--', color='gray', linewidth=0.9)
    ax.set_xlim(olims)
    ax.set_ylim(olims)
    ax.set_xlabel('Retrained redundancy O')
    ax.set_ylabel('Estimated redundancy')
    ax.set_title('(b) Redundancy')

    ax = axes[2]
    y_pos = np.arange(len(names))
    omegas = [per[n]['estimands']['Omega'] for n in names]
    colors = ['#1b365d' if per[n]['group'] != 'whole' else '#d97706' for n in names]
    ax.barh(y_pos, omegas, color=colors, height=0.6)
    ax.axvline(0.0, color='gray', linestyle='--', linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel('Repair overlap Omega')
    ax.set_title('(c) Repair overlap')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_recovery_vs_damage(suite, out_path):
    per = suite['per_setting']
    bias_names = [n for n, v in per.items() if v['group'] != 'whole']
    fig, ax = plt.subplots(figsize=(5.4, 3.8))

    single_d, single_r = [], []
    both_d, both_r, add_r = [], [], []
    for name in bias_names:
        est = per[name]['estimands']
        single_d.extend([est['Rel_a'], est['Rel_b']])
        single_r.extend([est['Rec_a'], est['Rec_b']])
        both_d.append(est['Rel_ab'])
        both_r.append(est['Rec_ab'])
        add_r.append(est['Rec_a'] + est['Rec_b'])

    ax.scatter(single_d, single_r, color='#1b365d', s=40, label='Single removal')
    ax.scatter(both_d, add_r, marker='^', facecolors='none', edgecolors='#c0392b', s=46, label='Both (additive pred.)')
    ax.scatter(both_d, both_r, marker='^', color='#1b365d', s=46, label='Both (measured)')

    if single_d:
        slope = float(np.dot(single_d, single_r) / max(np.dot(single_d, single_d), 1e-12))
        xs = np.linspace(0.0, max(both_d + single_d) * 1.05, 100)
        ax.plot(xs, slope * xs, '--', color='#555555', linewidth=1.0, label='Proportional fit')

    ax.set_xlabel('Ablation damage')
    ax.set_ylabel('Recovery after retraining')
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def plot_laws_comparison(suite, out_path):
    summaries = suite['summaries']
    panels = [('(a) First two settings', summaries.get('first_two', {})), ('(b) Other five settings', summaries.get('other_five', {}))]
    accounts = [('none', 'Plain'), ('additive', 'Additive'), ('proportional', 'Prop.'), ('shared', 'Shared')]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)

    for ax, (title, summary) in zip(axes, panels):
        if not summary:
            ax.set_title(title)
            continue
        x = np.arange(len(accounts))
        maes = [summary[k]['mae'] for k, _ in accounts]
        maxs = [summary[k]['max_err'] for k, _ in accounts]
        decs = [f"{summary[k]['correct']}/{summary[k]['total']}" for k, _ in accounts]
        bars = ax.bar(x, maes, width=0.55, color=['#c0392b', '#7f8c8d', '#5d6d7e', '#1b365d'])
        ax.scatter(x, maxs, marker='D', color='#111111', s=32, zorder=5)
        for idx, (bar, mx, dec) in enumerate(zip(bars, maxs, decs)):
            ax.text(idx, mx + 0.015, f'{maes[idx]:.2f}/{mx:.2f}', ha='center', va='bottom', fontsize=7.5)
            ax.text(idx, max(maxs) + 0.055, dec, ha='center', va='bottom', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in accounts], fontsize=8.5)
        ax.set_title(title)
        ax.set_ylim(0.0, max(maxs) + 0.11)
    axes[0].set_ylabel('Absolute error vs. retraining (W-F1)')

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rq2-json', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--threshold', type=float, default=0.15)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.rq2_json, 'r', encoding='utf-8') as f:
        settings = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    suite = evaluate_recovery_suite(settings, threshold=args.threshold)
    plot_calibration_all(suite, os.path.join(args.out_dir, 'calibration_all.pdf'))
    plot_recovery_vs_damage(suite, os.path.join(args.out_dir, 'recovery.pdf'))
    plot_laws_comparison(suite, os.path.join(args.out_dir, 'laws.pdf'))
    print(json.dumps({'out_dir': args.out_dir, 'files': ['calibration_all.pdf', 'recovery.pdf', 'laws.pdf']}))


if __name__ == '__main__':
    main()
