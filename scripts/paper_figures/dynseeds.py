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
GRID = '#E6EBF2'
NAVY = '#24436B'
TEAL = '#1F7A6E'
RED = '#C04A3A'
BLUE = '#3D7EA6'
PURPLE = '#65509D'
GOLD = '#B8761A'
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
        'gate_phi':  [67.28, 67.38, 67.19, 67.06, 67.22],
        'joint_phi': [67.05, 67.10, 67.37, 66.88, 67.14],
        'input_phi': [66.56, 66.92, 66.88, 66.73, 66.79],
        'gate_0':    [66.62, 66.83, 66.63, 66.59, 66.65],
        'joint_0':   [66.43, 66.59, 66.74, 66.49, 66.56],
        'input_0':   [66.33, 66.58, 66.53, 66.44, 66.60],
        'dint':      [0.33,  0.27,  0.26,  0.33,  0.34],
        'R':         [0.39,  0.17,  0.28,  0.10,  0.39],
        'R_sg':      [0.25,  0.32,  0.27,  0.16,  0.19],
        'E':         [0.04,  0.04, -0.07,  0.08, -0.01],
        'ylim':      (66.22, 67.50),
        'yticks':    [66.4, 66.8, 67.2],
    },
    'IEMOCAP S5': {
        'gate_phi':  [74.30, 74.37, 74.07, 74.34, 74.21],
        'joint_phi': [74.01, 74.11, 73.95, 74.12, 74.24],
        'input_phi': [73.64, 73.44, 73.72, 73.98, 73.75],
        'gate_0':    [73.38, 73.60, 73.39, 73.49, 73.35],
        'joint_0':   [73.30, 73.39, 73.23, 73.23, 73.56],
        'input_0':   [73.14, 73.08, 73.13, 73.34, 73.38],
        'dint':      [0.45,  0.37,  0.45,  0.38,  0.42],
        'R':         [0.21,  0.36,  0.13,  0.25,  0.31],
        'R_sg':      [0.17,  0.27,  0.16,  0.26,  0.23],
        'E':         [0.21,  0.05, -0.04, -0.04,  0.18],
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
