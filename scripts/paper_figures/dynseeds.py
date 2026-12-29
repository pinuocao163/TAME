"""Figure 6 (Appendix): Per-run W-F1 without (r=0, open/dashed) and with (Phi, solid/filled)
the relational bias (top) and paired contrasts (bottom) across seeds 42-46 (WavLM + CLIP).
Output: dynseeds.pdf."""
from pathlib import Path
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
BLUE = '#3D82A8'
PURPLE = '#6C5696'
GOLD = '#C28220'
SHADE_TOP = '#E8EFF6'
SHADE_NEG = '#F8ECEA'

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.8, 'axes.labelsize': 8.2, 'axes.titlesize': 8.4,
    'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6, 'legend.fontsize': 7.5, 'pdf.fonttype': 42,
    'axes.linewidth': .75, 'xtick.major.width': .75, 'ytick.major.width': .75,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.major.pad': 2.2, 'ytick.major.pad': 2.0,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': INK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic', 'axes.unicode_minus': True,
})

SEEDS = [1, 2, 3, 4, 5]

# Per-run W-F1 (%) on seeds 42-46 (WavLM + CLIP, dynamic experts)
DATA = {
    'MELD-F': {
        'gate_phi':  [67.22, 67.15, 67.34, 67.09, 67.37],
        'joint_phi': [67.13, 67.04, 67.36, 66.93, 67.10],
        'input_phi': [66.94, 66.69, 66.88, 66.59, 66.81],
        'gate_0':    [66.62, 66.60, 66.66, 66.51, 66.90],
        'joint_0':   [66.53, 66.41, 66.74, 66.47, 66.65],
        'input_0':   [66.72, 66.43, 66.46, 66.32, 66.59],
        'dint':      [0.20,  0.45,  0.28,  0.34,  0.27],
        'R':         [0.38,  0.37,  0.20,  0.19,  0.23],
        'R_sg':      [0.19,  0.27,  0.22,  0.33,  0.18],
        'E':         [0.00, -0.08,  0.06,  0.12,  0.02],
        'ylim':      (66.22, 67.50),
        'yticks':    [66.4, 66.8, 67.2],
    },
    'IEMOCAP S5': {
        'gate_phi':  [74.24, 74.29, 74.30, 74.07, 74.39],
        'joint_phi': [74.18, 74.05, 74.24, 73.98, 74.02],
        'input_phi': [73.87, 73.78, 73.80, 73.47, 73.63],
        'gate_0':    [73.30, 73.41, 73.66, 73.31, 73.50],
        'joint_0':   [73.32, 73.30, 73.58, 73.21, 73.31],
        'input_0':   [73.14, 73.40, 73.28, 73.05, 73.16],
        'dint':      [0.31,  0.52,  0.36,  0.43,  0.42],
        'R':         [0.13,  0.37,  0.14,  0.35,  0.24],
        'R_sg':      [0.14,  0.34,  0.19,  0.17,  0.25],
        'E':         [0.08,  0.13, -0.02, -0.01,  0.18],
        'ylim':      (72.92, 74.56),
        'yticks':    [73.0, 73.5, 74.0, 74.5],
    },
}


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.55)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig = plt.figure(figsize=(3.4336, 3.68))
    ax_a = fig.add_axes([.130, .615, .378, .285])
    ax_b = fig.add_axes([.614, .615, .378, .285])
    ax_c = fig.add_axes([.130, .145, .378, .285])
    ax_d = fig.add_axes([.614, .145, .378, .285])

    for ax, corpus, let in ((ax_a, 'MELD-F', 'a'), (ax_b, 'IEMOCAP S5', 'b')):
        d = DATA[corpus]
        ax.fill_between(SEEDS, d['gate_0'], d['gate_phi'], color=SHADE_TOP, alpha=.65, zorder=0, lw=0)
        for key_p, key_0, col, mk, ms in (
            ('input_phi', 'input_0', RED, 'o', 4.4),
            ('joint_phi', 'joint_0', TEAL, 's', 4.2),
            ('gate_phi',  'gate_0',  NAVY, 'D', 4.3),
        ):
            ax.plot(SEEDS, d[key_0], color=col, ls=(0, (3.2, 2.0)), lw=1.05, alpha=.82,
                    marker=mk, ms=ms, mfc='white', mec=col, mew=1.05, zorder=2)
            ax.plot(SEEDS, d[key_p], color=col, ls='-', lw=1.25,
                    marker=mk, ms=ms + 0.3, mfc=col, mec='white', mew=.55, zorder=3)
        ax.set_xlim(.7, 5.3)
        ax.set_xticks(SEEDS, [str(s) for s in SEEDS])
        ax.set_ylim(*d['ylim'])
        ax.set_yticks(d['yticks'])
        clean(ax)
        ax.text(.5, -.255, f'({let}) {corpus}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8.2, fontweight='bold')
    ax_a.set_ylabel('W-F1 (%)', labelpad=3)

    for ax, corpus, let in ((ax_c, 'MELD-F', 'c'), (ax_d, 'IEMOCAP S5', 'd')):
        d = DATA[corpus]
        ax.axhspan(-.12, 0, color=SHADE_NEG, zorder=0, lw=0)
        ax.axhline(0, color=MUTED, ls=(0, (3, 2)), lw=.85, zorder=1)
        ax.plot(SEEDS, d['dint'], color=PURPLE, lw=1.25, marker='D', ms=4.5, mfc=PURPLE, mec='white', mew=.5, zorder=3)
        ax.plot(SEEDS, d['R'],    color=TEAL,   lw=1.20, marker='o', ms=4.5, mfc=TEAL,   mec='white', mew=.5, zorder=4)
        ax.plot(SEEDS, d['R_sg'], color=GOLD,   lw=1.15, ls=(0, (1.2, 1.5)), marker='^', ms=5.0, mfc='white', mec=GOLD, mew=1.15, zorder=5)
        ax.plot(SEEDS, d['E'],    color=BLUE,   lw=1.15, marker='s', ms=4.2, mfc=BLUE,   mec='white', mew=.5, zorder=3)
        ax.set_xlim(.7, 5.3)
        ax.set_xticks(SEEDS, [str(s) for s in SEEDS])
        ax.set_ylim(-.12, .62)
        ax.set_yticks([0, .2, .4, .6], ['0', '0.2', '0.4', '0.6'])
        clean(ax)
        ax.text(.5, -.385, f'({let}) {corpus}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8.2, fontweight='bold')
    ax_c.set_ylabel('Contrast (pts)', labelpad=3)
    ax_d.spines['left'].set_visible(False)
    ax_d.tick_params(axis='y', length=0, labelleft=False)
    fig.text(.56, .062, 'Run index (seeds 42\u201346)', ha='center', color=MUTED, fontsize=7.6)

    # Top legend
    h_top = [
        Line2D([], [], color=NAVY, lw=1.3, marker='D', ms=4.5, mfc=NAVY, mec=NAVY),
        Line2D([], [], color=TEAL, lw=1.3, marker='s', ms=4.3, mfc=TEAL, mec=TEAL),
        Line2D([], [], color=RED,  lw=1.3, marker='o', ms=4.5, mfc=RED,  mec=RED),
        Line2D([], [], color=MUTED, lw=1.1, ls=(0, (3, 2)), marker='o', ms=4.3, mfc='white', mec=MUTED, mew=1.1),
    ]
    fig.legend(
        h_top, ['GATE, $\\Phi$', '$J$, $\\Phi$', '$I$, $\\Phi$', '$r=0$ (open)'],
        loc='upper center', bbox_to_anchor=(.56, .992), ncol=4, frameon=False,
        handlelength=1.4, handletextpad=.35, columnspacing=.95,
    )

    # Middle legend (contrasts)
    h_bot = [
        Line2D([], [], color=PURPLE, lw=1.3, marker='D', ms=4.5, mfc=PURPLE, mec=PURPLE),
        Line2D([], [], color=TEAL,   lw=1.3, marker='o', ms=4.5, mfc=TEAL,   mec=TEAL),
        Line2D([], [], color=GOLD,   lw=1.2, ls=(0, (1.2, 1.5)), marker='^', ms=4.8, mfc='white', mec=GOLD, mew=1.1),
        Line2D([], [], color=BLUE,   lw=1.3, marker='s', ms=4.3, mfc=BLUE,   mec=BLUE),
    ]
    fig.legend(
        h_bot, ['$\\Delta_{\\mathrm{int}}$', '$R$', '$R_{\\mathrm{sg}}$', '$E$'],
        loc='center', bbox_to_anchor=(.56, .474), ncol=4, frameon=False,
        handlelength=1.4, handletextpad=.35, columnspacing=1.1,
    )

    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
