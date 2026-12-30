"""Figure 9 (Appendix): Decision accuracy and calibration-only share
across borderline half-widths on 14 non-probe frozen pathways over 21 thresholds (294 decisions).
Output: band_sensitivity.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().with_suffix('.pdf')

NAVY = '#24436B'
RED = '#C04A3A'
GOLD = '#B8761A'
INK = '#1C2530'
GRID = '#E6EBF2'
BAR_BG = '#DCE7F3'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.2, 'axes.labelsize': 7.4, 'axes.titlesize': 7.8,
    'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 6.8, 'pdf.fonttype': 42,
    'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': INK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
})

LABELS = ['None\n(0)', r'$\pm 0.02$', r'$\pm 0.03$', r'$\pm 0.05$' + '\n(default)']
CTRL_ACC = [91.8, 99.0, 100.0, 100.0]
CTRL_CAL = [100.0, 80.6, 73.5, 61.9]
FIX_ACC = [77.2, 82.3, 85.0, 90.5]
ABL_ACC = 61.9


def plot(out_path=OUT):
    fig, ax = plt.subplots(figsize=(W, 2.08))
    fig.subplots_adjust(left=.188, right=.975, bottom=.215, top=.815)

    xs = np.arange(len(LABELS))

    # Background bars for % settled without retraining (control)
    ax.bar(xs, CTRL_CAL, width=.44, color=BAR_BG, edgecolor='#B7CBE0', lw=.6, zorder=1)
    # Place bar labels cleanly inside the bottom region of each bar (zero overlap with lines)
    bar_label_ys = [51.0, 74.5, 68.5, 51.0]
    for x, c, yt in zip(xs, CTRL_CAL, bar_label_ys):
        ax.text(x, yt, f'{c:.1f}%' if c < 100 else '100%', ha='center', va='center',
                fontsize=6.3, color='#35587E')

    # Plain ablation horizontal baseline
    ax.axhline(ABL_ACC, color=RED, lw=.9, ls=':', zorder=2)
    ax.text(1.50, ABL_ACC - 2.0, f'Plain ablation ({ABL_ACC:.1f}%)',
            ha='center', va='top', fontsize=6.4, color=RED,
            bbox=dict(fc='white', ec='none', pad=0.6))

    # Fixed 0.20 accuracy curve
    ax.plot(xs, FIX_ACC, color=GOLD, lw=1.3, ls='--', marker='s', ms=4.2,
            mfc='white', mec=GOLD, mew=1.1, zorder=4)
    fix_offsets = [-4.2, +3.6, +3.6, -4.4]
    fix_va = ['top', 'bottom', 'bottom', 'top']
    for x, v, dy, va in zip(xs, FIX_ACC, fix_offsets, fix_va):
        ax.text(x, v + dy, f'{v:.1f}%', ha='center', va=va, fontsize=6.4, color=GOLD, fontweight='bold')

    # Control accuracy curve
    ax.plot(xs, CTRL_ACC, color=NAVY, lw=1.55, marker='o', ms=4.6,
            mfc=NAVY, mec='white', mew=.55, zorder=5)
    for x, v in zip(xs, CTRL_ACC):
        ax.text(x, v + 2.5, f'{v:.1f}%' if v < 100 else '100%', ha='center', va='bottom',
                fontsize=6.6, color=NAVY, fontweight='bold')

    ax.set_xticks(xs, LABELS)
    ax.set_xlim(-.46, 3.46)
    ax.set_ylim(45, 111)
    ax.set_yticks([50, 65, 80, 95, 100], ['50%', '65%', '80%', '95%', '100%'])
    ax.set_ylabel('Share of 294 decisions', labelpad=2.5)
    ax.set_xlabel('Borderline retraining band')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)

    handles = [
        Line2D([], [], color=NAVY, lw=1.55, marker='o', ms=4.4, mfc=NAVY, mec=NAVY),
        Line2D([], [], color=GOLD, lw=1.3, ls='--', marker='s', ms=4.1, mfc='white', mec=GOLD, mew=1.1),
        Patch(fc=BAR_BG, ec='#B7CBE0', lw=.6),
    ]
    fig.legend(
        handles, ['Control correct', 'Fixed 0.20 correct', 'Control not retrained'],
        loc='upper center', bbox_to_anchor=(.55, 1.01), ncol=2, frameon=False,
        handlelength=1.3, handletextpad=.35, columnspacing=1.0, labelspacing=.16,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
