"""Figure 12 (Appendix D.6): Risk-compute trade-off across calibration strategies and scaling with K.
  (a) Frozen-encoder GPU-h (4 accepted ERC + CoNLL K=8) alongside exact recorded >0.08 + semi-unfrozen misses (/10)
      and injected stress wrong labels (/28).
  (b) GPU-h savings relative to full retraining as K scales across frozen models (K=4, 6, 8).
Output: risk_compute.pdf at exact ACL 2-column width (6.30 in)."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, RED, GREEN, GOLD, SLATE, INK, GRID = '#24436B', '#C04A3A', '#1F7A6E', '#B8761A', '#6D7A89', '#1C2530', '#E6EBF2'
W = 6.30

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.5, 'axes.labelsize': 7.7, 'axes.titlesize': 8.2,
    'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0, 'legend.fontsize': 6.8, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2, 'ytick.major.pad': 1.8,
    'axes.labelpad': 2, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': INK, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
})


def clean(ax, grid_axis='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W, 2.28), gridspec_kw=dict(width_ratios=[1.18, 1.0]))
    fig.subplots_adjust(.165, .280, .985, .860, wspace=.32)

    # Panel (a): Horizontal compute bars annotated with exact real-failure and stress-test risk
    strats = [
        ('Full retraining',     13.07, SLATE, '0/10 real | 0/28 stress'),
        ('Double-probe',         9.62, GREEN, '0/10 real | 4/28 stress'),
        ('Single-probe (Full)',  7.43, NAVY,  '0/10 real | 8/28 stress'),
        ('Prior + Probe',        5.55, GOLD,  '0/10 real | 2 prior-drift err.'),
        ('Control if frozen',    5.22, RED,   '6/10 real missed!'),
    ]
    ys = np.arange(len(strats))
    for i, (lbl, hrs, col, risk) in enumerate(strats):
        ax1.barh(i, hrs, height=.56, color=col, alpha=.88 if col != NAVY else .94,
                 edgecolor='white', lw=.5, zorder=3)
        ax1.text(hrs + 0.30, i, f'{hrs:.2f} h ({risk})',
                 va='center', ha='left', fontsize=6.3,
                 color=RED if col == RED else INK,
                 fontweight='bold' if col in (NAVY, RED) else 'normal')

    ax1.set_yticks(ys)
    ax1.set_yticklabels([s[0] for s in strats])
    ax1.set_xlim(0, 27.5)
    ax1.set_xticks([0, 4, 8, 12])
    ax1.set_xlabel('Frozen GPU-h: 4 acc. ERC + CoNLL $K=8$')
    clean(ax1, grid_axis='x')
    ax1.text(.5, -.34, '(a) Compute vs. real & injected failure risk', transform=ax1.transAxes,
             ha='center', va='top', fontsize=7.8, fontweight='bold')

    # Panel (b): GPU-h savings vs. K across accepted frozen settings (K=4, 6, 8)
    ks = np.arange(3)
    k_labels = ['$K=4$\n(3 ERC avg.)', '$K=6$\n(MELD-F)', '$K=8$\n(CoNLL NER)']
    sav_prior = [60.1, 57.1, 55.6]
    sav_single = [20.2, 57.1, 55.6]
    sav_double = [-4.8, 42.9, 44.4]

    bw = 0.24
    ax2.axhline(0, color=INK, lw=.6, zorder=2)
    b1 = ax2.bar(ks - bw, sav_prior, width=bw, color=GOLD, alpha=.88, edgecolor='white', lw=.5, label='Prior + Probe')
    b2 = ax2.bar(ks,      sav_single, width=bw, color=NAVY, alpha=.94, edgecolor='white', lw=.5, label='Single-probe')
    b3 = ax2.bar(ks + bw, sav_double, width=bw, color=GREEN, alpha=.88, edgecolor='white', lw=.5, label='Double-probe')

    for bars, col, dx in ((b1, GOLD, -0.03), (b2, NAVY, 0.03), (b3, GREEN, 0.0)):
        for bar in bars:
            h = bar.get_height()
            if h >= 0:
                ax2.text(bar.get_x() + bar.get_width() / 2 + dx, h + 1.5, f'{h:.0f}%',
                         ha='center', va='bottom', fontsize=6.1,
                         fontweight='bold' if col == NAVY else 'normal', color=INK)
            else:
                ax2.text(bar.get_x() + bar.get_width() / 2 + dx, h - 1.8, f'\u2212{abs(h):.0f}%',
                         ha='center', va='top', fontsize=6.1, color=INK)

    ax2.set_xticks(ks)
    ax2.set_xticklabels(k_labels)
    ax2.set_ylim(-15, 78)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_yticklabels(['0%', '20%', '40%', '60%'])
    ax2.set_xlabel('Number of pathways ($K$, frozen encoder)')
    ax2.set_ylabel('GPU-h saved vs. full retraining')
    clean(ax2, grid_axis='y')
    ax2.legend(loc='lower center', bbox_to_anchor=(.48, 1.01), ncol=3, frameon=False,
               handlelength=1.0, handletextpad=.3, columnspacing=.75, fontsize=6.6)
    ax2.text(.5, -.34, '(b) Compute savings scale with $K$', transform=ax2.transAxes,
             ha='center', va='top', fontsize=7.8, fontweight='bold')

    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
