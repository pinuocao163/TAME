"""Figure 11 (Appendix): Full protocol (Algorithm 1) under 10,000 crossed bootstrap draws
across the six K>=4 models, comparing 5 seeds vs. 15 seeds for the intact model, probe,
and control.
Output: protocol_resampling.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().with_suffix('.pdf')

NAVY = '#24436B'
SKY = '#A4C5DE'
RED = '#C04A3A'
ROSE = '#EAC1BA'
INK = '#1C2530'
GRID = '#E6EBF2'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.2, 'axes.labelsize': 7.4, 'axes.titlesize': 7.6,
    'xtick.labelsize': 6.9, 'ytick.labelsize': 6.9, 'legend.fontsize': 6.8, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': INK,
})


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(W, 1.94))
    fig.subplots_adjust(left=.145, right=.985, bottom=.205, top=.785, wspace=.34)

    w = 0.27
    gap = 0.13
    off = w / 2 + gap / 2
    x = np.array([0.0, 1.18])

    # Panel (a): Check acceptance (%)
    v5_a = [60.5, 15.2]
    v15_a = [70.4, 11.7]
    cols5_a = [SKY, ROSE]
    cols15_a = [NAVY, RED]
    for i in range(2):
        ax_a.bar(x[i] - off, v5_a[i], width=w, facecolor=cols5_a[i], edgecolor=cols15_a[i], lw=.75, zorder=3)
        ax_a.bar(x[i] + off, v15_a[i], width=w, facecolor=cols15_a[i], edgecolor=cols15_a[i], lw=.75, zorder=3)
        ax_a.text(x[i] - off - (0.05 if i == 0 else 0.07), v5_a[i] + 3.0, f'{v5_a[i]:.1f}%', ha='center', va='bottom',
                  fontsize=6.0, color=cols15_a[i])
        ax_a.text(x[i] + off + (0.03 if i == 0 else 0.09), v15_a[i] + 3.0, f'{v15_a[i]:.1f}%', ha='center', va='bottom',
                  fontsize=6.1, color=cols15_a[i], fontweight='bold')
    ax_a.set_xlim(-.62, 1.84)
    ax_a.set_xticks(x, ['Frozen\n(ideal: high)', 'Unfrozen\n(ideal: low)'])
    ax_a.tick_params(axis='x', labelsize=6.5)
    ax_a.set_ylim(0, 114)
    ax_a.set_yticks([0, 30, 60, 90], ['0%', '30%', '60%', '90%'])
    ax_a.set_ylabel('Rate (%)', labelpad=1.5)
    ax_a.set_title('(a) Check accepted', fontsize=7.5, fontweight='bold', pad=4)
    clean(ax_a)

    # Panel (b): Decision error (% of all 26 pathways)
    v5_b = [2.6, 1.2]
    v15_b = [2.1, 0.9]
    for i in range(2):
        ax_b.bar(x[i] - off, v5_b[i], width=w, facecolor=SKY, edgecolor=NAVY, lw=.75, zorder=3)
        ax_b.bar(x[i] + off, v15_b[i], width=w, facecolor=NAVY, edgecolor=NAVY, lw=.75, zorder=3)
        ax_b.text(x[i] - off, v5_b[i] + .10, f'{v5_b[i]:.1f}%', ha='center', va='bottom',
                  fontsize=6.1, color=NAVY)
        ax_b.text(x[i] + off, v15_b[i] + .10, f'{v15_b[i]:.1f}%', ha='center', va='bottom',
                  fontsize=6.2, color=NAVY, fontweight='bold')
    ax_b.set_xlim(-.58, 1.76)
    ax_b.set_xticks(x, ['Wrong\ndecision', 'Wrongly\ndropped'])
    ax_b.tick_params(axis='x', labelsize=6.6)
    ax_b.set_ylim(0, 3.35)
    ax_b.set_yticks([0, 1, 2, 3], ['0%', '1%', '2%', '3%'])
    ax_b.set_title('(b) Decision errors', fontsize=7.5, fontweight='bold', pad=4)
    clean(ax_b)

    handles = [
        Patch(fc=SKY, ec=NAVY, lw=.75),
        Patch(fc=NAVY, ec=NAVY, lw=.75),
    ]
    fig.legend(
        handles, ['5 seeds', '15 seeds (intact, probe, control)'],
        loc='upper center', bbox_to_anchor=(.54, 1.015), ncol=2, frameon=False,
        handlelength=1.1, handletextpad=.35, columnspacing=.9,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
