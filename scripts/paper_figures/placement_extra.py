"""Figure 7 (Appendix): Interaction Delta_int with additive experts (five seeds):
(a) Cross-corpus consistency across 14 settings (IEMOCAP S5 vs. MELD-P);
(b) Other splits and visual features with biased W-F1 (INPUT -> GATE).
Output: placement_extra.pdf."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().with_suffix('.pdf')

INK = '#1C2530'
MUTED = '#52606D'
GRID = '#E5E9F0'
NAVY = '#26466D'
TEAL = '#217A70'
RED = '#B84A39'
PURPLE = '#6C5696'
GRAY = '#8D99A6'
CALLOUT = '#B8C2CE'

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.8, 'axes.labelsize': 8.2, 'axes.titlesize': 8.8,
    'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6, 'legend.fontsize': 7.6, 'pdf.fonttype': 42,
    'axes.linewidth': .75, 'xtick.major.width': .75, 'ytick.major.width': .75,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.major.pad': 2.2, 'ytick.major.pad': 2.0,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': INK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
})

# Panel (a): (label, s5_x, meldp_y, category, tx, ty, ha, bold, ci_incl_0)
SCATTER = [
    ('SDT cache',          0.470, 0.340, 'core',   0.365, 0.371, 'right', True,  False),
    ('Frozen attn.',       0.400, 0.310, 'core',   0.305, 0.341, 'right', False, False),
    ('WavLM + CLIP',       0.406, 0.294, 'core',   0.455, 0.304, 'left',  False, False),
    ('Both LN',            0.414, 0.286, 'core',   0.455, 0.276, 'left',  False, False),
    ('Neither LN',         0.380, 0.270, 'core',   0.295, 0.246, 'right', False, False),
    ('Plain experts',      0.360, 0.270, 'abl',    0.275, 0.304, 'right', False, False),
    ('Plain + sup.',       0.400, 0.280, 'abl',    0.455, 0.249, 'left',  False, False),
    ('Causal mask',        0.400, 0.260, 'abl',    0.455, 0.219, 'left',  False, False),
    ('Multimodal',         0.380, 0.230, 'single', 0.455, 0.184, 'left',  False, False),
    ('Omni-7B',            0.360, 0.220, 'single', 0.383, 0.158, 'center', False, False),
    ('Text only',          0.270, 0.200, 'single', 0.200, 0.223, 'right', False, False),
    ('EmoBERTa',           0.240, 0.170, 'single', 0.185, 0.182, 'right', False, False),
    ('BiGRU + skip',       0.240, 0.160, 'single', 0.290, 0.125, 'left',  False, False),
    ('BiGRU (CI incl. 0)', 0.110, 0.100, 'single', 0.135, 0.098, 'left',  True,  True),
]

CAT_STYLE = {
    'core':   (NAVY, 'o', 5.0),
    'abl':    (TEAL, 's', 4.8),
    'single': (RED,  'D', 4.8),
}

# Panel (b): (xtick_label, delta_int, group, wf1_transition)
STEMS = [
    ('MELD-F\n(WavLM)',   0.31, 'wavlm', '66.65\u219267.23'),
    ('MELD-C\n(WavLM)',   0.32, 'wavlm', '66.62\u219267.21'),
    ('MELD-C\n(cache)',   0.35, 'cache', '65.94\u219266.58'),
    ('M3ED\n(CLIP)',      0.36, 'wavlm', '57.47\u219258.14'),
    ('M3ED\n(Aff.Face)',  0.34, 'cache', '57.12\u219257.76'),
]


def plot(out_path=OUT):
    fig = plt.figure(figsize=(3.5068, 4.4032))
    ax_a = fig.add_axes([.145, .512, .835, .362])
    ax_b = fig.add_axes([.145, .135, .835, .225])

    # Panel (a)
    xs = np.array([p[1] for p in SCATTER])
    ys = np.array([p[2] for p in SCATTER])
    slope, intercept = np.polyfit(xs, ys, 1)
    r_val = float(np.corrcoef(xs, ys)[0, 1])
    x_line = np.array([0.09, 0.485])
    ax_a.plot(x_line, slope * x_line + intercept, color=GRAY, ls=(0, (3.5, 2.5)), lw=1.15, zorder=1)

    for lab, x, y, cat, tx, ty, ha, bold, open_mk in SCATTER:
        col, mk, ms = CAT_STYLE[cat]
        if open_mk:
            ax_a.plot(x, y, mk, ms=ms + 1.2, mfc='white', mec=col, mew=1.4, zorder=4)
            ax_a.text(tx, ty, lab, color=col, fontsize=7.2, fontweight='bold', ha=ha, va='center')
        else:
            ax_a.plot(x, y, mk, ms=ms, mfc=col, mec='white', mew=.45, zorder=4)
            ax_a.annotate(
                lab, xy=(x, y), xytext=(tx, ty),
                color=col, fontsize=7.1, fontweight='bold' if bold else 'normal',
                ha=ha, va='center',
                arrowprops=dict(arrowstyle='-', color=CALLOUT, lw=.75, shrinkA=2.5, shrinkB=4.0),
                zorder=3,
            )

    ax_a.text(.98, .08, f'Cross-corpus $r = {r_val:.2f}$', transform=ax_a.transAxes,
              ha='right', color=MUTED, fontsize=7.3)
    ax_a.set_xlim(0.06, 0.568)
    ax_a.set_ylim(0.07, 0.39)
    ax_a.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5], ['0.1', '0.2', '0.3', '0.4', '0.5'])
    ax_a.set_yticks([0.1, 0.2, 0.3], ['0.1', '0.2', '0.3'])
    ax_a.set_xlabel('IEMOCAP S5 interaction, $\\Delta_{\\mathrm{int}}$ (pts)', labelpad=3)
    ax_a.set_ylabel('MELD-P $\\Delta_{\\mathrm{int}}$ (pts)', labelpad=3)
    ax_a.set_title('Cross-corpus consistency (14 additive settings)', fontweight='bold', pad=4)
    ax_a.spines[['top', 'right']].set_visible(False)
    ax_a.grid(True, color=GRID, lw=.55)
    ax_a.set_axisbelow(True)
    ax_a.text(-.16, 1.07, 'a', transform=ax_a.transAxes, fontsize=10.2, fontweight='bold')

    # Top legend for Panel (a)
    h_a = [
        Line2D([], [], ls='none', marker='o', ms=4.8, mfc=NAVY, mec='white', mew=.4),
        Line2D([], [], ls='none', marker='s', ms=4.6, mfc=TEAL, mec='white', mew=.4),
        Line2D([], [], ls='none', marker='D', ms=4.8, mfc=RED,  mec='white', mew=.4),
        Line2D([], [], ls='none', marker='D', ms=5.4, mfc='white', mec=RED, mew=1.2),
    ]
    fig.legend(
        h_a, ['Core & LN', '9-branch abl.', 'Single-stream', 'CI incl. 0'],
        loc='upper center', bbox_to_anchor=(.55, .995), ncol=2, frameon=False,
        handletextpad=.35, columnspacing=1.2, labelspacing=.20,
    )

    # Panel (b)
    for i, (lbl, val, grp, trans) in enumerate(STEMS):
        col = TEAL if grp == 'wavlm' else PURPLE
        mk = 'o' if grp == 'wavlm' else 's'
        ax_b.plot([i, i], [0, val], color=col, lw=1.8, solid_capstyle='butt', zorder=2)
        ax_b.plot(i, val, mk, ms=5.8, mfc=col, mec='white', mew=.55, zorder=3)
        ax_b.text(i, val + 0.025, f'+{val:.2f}', ha='center', va='bottom',
                  color=col, fontsize=7.5, fontweight='bold')
        ax_b.text(i, -0.37, trans, ha='center', va='top', color=MUTED, fontsize=6.4,
                  transform=ax_b.get_xaxis_transform())

    ax_b.set_xlim(-0.55, len(STEMS) - 0.45)
    ax_b.set_ylim(0.0, 0.46)
    ax_b.set_xticks(range(len(STEMS)), [s[0] for s in STEMS], fontsize=7.2)
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4], ['0.0', '0.1', '0.2', '0.3', '0.4'])
    ax_b.set_ylabel('$\\Delta_{\\mathrm{int}}$ (pts)', labelpad=3)
    ax_b.spines[['top', 'right']].set_visible(False)
    ax_b.grid(axis='y', color=GRID, lw=.55)
    ax_b.set_axisbelow(True)
    ax_b.text(.5, 1.21, 'Other splits and visual features', transform=ax_b.transAxes,
              ha='center', fontsize=8.8, fontweight='bold')
    ax_b.text(-.16, 1.18, 'b', transform=ax_b.transAxes, fontsize=10.2, fontweight='bold')

    h_b = [
        Line2D([], [], ls='none', marker='o', ms=4.8, mfc=TEAL, mec='white', mew=.4),
        Line2D([], [], ls='none', marker='s', ms=4.6, mfc=PURPLE, mec='white', mew=.4),
    ]
    ax_b.legend(
        h_b, ['WavLM / CLIP', 'Cache / Aff.Face'],
        loc='upper center', bbox_to_anchor=(.5, 1.19), ncol=2, frameon=False,
        handletextpad=.35, columnspacing=1.2,
    )

    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
