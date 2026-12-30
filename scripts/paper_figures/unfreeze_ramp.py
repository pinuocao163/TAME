"""Figure 6 (Main Text, Sec 5.4): Layer-wise unfreezing of RoBERTa-Large on MELD-F (K=4).
Dual-axis plot showing how encoder plasticity breaks shared recovery:
  Left axis (W-F1 points): Probe gap Gamma, cross-pathway recovery Std_k[Rec], and non-probe MAE.
  Right axis (%): Crossed-bootstrap check acceptance rate (10,000 draws).
Output: unfreeze_ramp.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, RED, GREEN, GOLD, INK, GRID = '#24436B', '#C04A3A', '#1F7A6E', '#B8761A', '#1C2530', '#E6EBF2'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.4, 'axes.labelsize': 7.7, 'axes.titlesize': 8.2,
    'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2, 'legend.fontsize': 6.9, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2, 'ytick.major.pad': 1.8,
    'axes.labelpad': 2, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': INK, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
})

LABELS = ['0\n(frz.)', 'Top 1', 'Top 2', 'Top 4', 'Top 8', '24\n(all)']
X = np.arange(len(LABELS))
GAP = np.array([0.03, 0.02, 0.06, 0.11, 0.14, 0.13])
STD = np.array([0.033, 0.024, 0.033, 0.053, 0.061, 0.052])
MAE = np.array([0.027, 0.020, 0.023, 0.037, 0.047, 0.063])
ACC = np.array([73.8, 75.8, 54.3, 18.4, 10.3, 13.8])


def plot(out_path=OUT):
    fig, ax = plt.subplots(figsize=(W, 1.98))
    fig.subplots_adjust(.145, .205, .835, .835)
    ax2 = ax.twinx()

    # Shaded reject zone (Top 4 to All)
    ax.axvspan(2.5, 5.45, color='#FBF1EF', zorder=0)
    ax.axvline(2.5, color=RED, lw=.7, ls=':', alpha=.75, zorder=1)
    ax.axhline(0.08, color=RED, lw=.75, ls=(0, (3, 2)), alpha=.85, zorder=1)

    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)

    # Left axis series (W-F1 points)
    l1, = ax.plot(X, GAP, '-o', color=RED, lw=1.4, ms=4.5, mec='white', mew=.5,
                  label=r'Probe gap $\Gamma$', zorder=4)
    l2, = ax.plot(X, MAE, '-s', color=GOLD, lw=1.25, ms=4.2, mec='white', mew=.5,
                  label='Non-probe MAE', zorder=3)
    l3, = ax.plot(X, STD, '-^', color=NAVY, lw=1.25, ms=4.4, mec='white', mew=.5,
                  label=r'$\mathrm{Std}_k[\mathrm{Rec}]$', zorder=3)

    # Right axis series (Bootstrap acceptance rate %)
    l4, = ax2.plot(X, ACC, '--D', color=GREEN, lw=1.3, ms=4.1, mfc='white', mec=GREEN, mew=1.05,
                   label='Check accept (%)', zorder=2)

    # Direct regime & threshold annotations
    ax.text(0.04, 0.085, 'Tol. 0.08', color=RED, fontsize=6.6, fontweight='bold', va='bottom')
    ax.text(1.05, 0.151, 'Accepted', color=NAVY, fontsize=6.8, fontweight='bold', ha='center')
    ax.text(3.98, 0.151, 'Rejected', color=RED, fontsize=6.8, fontweight='bold', ha='center')

    ax.set_xlim(-0.35, 5.38)
    ax.set_ylim(0, 0.166)
    ax.set_xticks(X)
    ax.set_xticklabels(LABELS)
    ax.set_yticks([0, 0.04, 0.08, 0.12])
    ax.set_yticklabels(['0', '0.04', '0.08', '0.12'])
    ax.set_xlabel('Unfrozen top RoBERTa-Large layers (MELD, $K=4$)')
    ax.set_ylabel('W-F1 points', color=INK)

    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_yticklabels(['0%', '25%', '50%', '75%', '100%'], color=GREEN)
    ax2.set_ylabel('Accept rate', color=GREEN, labelpad=2)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_color(GREEN)
    ax2.tick_params(axis='y', colors=GREEN, width=.6, length=2.4)
    ax.spines['top'].set_visible(False)

    handles = [l1, l3, l2, l4]
    labels = [h.get_label() for h in handles]
    fig.legend(
        handles, labels, loc='upper center', bbox_to_anchor=(.50, 1.015), ncol=2,
        frameon=False, handletextpad=.35, columnspacing=1.1, labelspacing=.18, handlelength=1.6,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
