"""Figure 8 (Appendix): (a) Lead of GATE in bias gain over additive JOINT and over six
conditioning controls replacing INPUT; (b) Gains of biased placements over one-pass F_empty
alongside whole-summary redundancy O.
Output: controls.pdf."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().with_suffix('.pdf')

INK = '#1C2530'
GRID = '#E5E9F0'
NAVY = '#26466D'
TEAL = '#217A70'
RED = '#B84A39'
PALE_RED = '#F8ECEA'
PURPLE = '#6C5696'

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.8, 'axes.labelsize': 8.2, 'axes.titlesize': 8.8,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 7.6, 'legend.fontsize': 7.5, 'pdf.fonttype': 42,
    'axes.linewidth': .75, 'xtick.major.width': .75, 'ytick.major.width': .75,
    'xtick.major.size': 2.6, 'ytick.major.size': 2.6, 'xtick.major.pad': 2.2, 'ytick.major.pad': 2.0,
    'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK, 'ytick.color': INK,
    'axes.edgecolor': INK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
})

# Panel (a): (label, iemocap_s5_lead, meldc_lead)
CONTROLS = [
    ('Rank-7\n(+0.02M)',    0.43, 0.29),
    ('Parallel\n(+1.20M)',  0.39, 0.29),
    ('FiLM\n(+0.30M)',      0.37, 0.30),
    ('Dyn. in.\n(+0.30M)',  0.33, 0.28),
    ('JOINT\n(+0M)',        0.21, 0.16),
    ('1st stage\n(+0M)',    0.47, 0.38),
]

# Panel (b): (label, gate_gain, joint_gain, input_gain, input_ns, redundancy_O)
ONEPASS = [
    ('S5 cache\nadd. (71.68)',  0.95, 0.50, 0.10, True,  0.55),
    ('MELD-C\nadd. (65.92)',    0.66, 0.37, 0.02, True,  0.31),
    ('S5 WavLM\ndyn. (73.33)',  0.93, 0.76, 0.38, False, 0.55),
    ('MELD-F\ndyn. (66.57)',    0.66, 0.54, 0.21, True,  0.33),
]


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.55)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig = plt.figure(figsize=(3.4893, 3.8404))
    ax_a = fig.add_axes([.138, .585, .848, .325])
    ax_b = fig.add_axes([.138, .088, .848, .325])

    # Panel (a)
    x = np.arange(len(CONTROLS))
    w = 0.32
    gap = 0.03
    s5_vals = [c[1] for c in CONTROLS]
    mc_vals = [c[2] for c in CONTROLS]
    ax_a.bar(x - (w / 2 + gap / 2), s5_vals, width=w, color=NAVY, zorder=3)
    ax_a.bar(x + (w / 2 + gap / 2), mc_vals, width=w, color=RED, zorder=3)
    for i, (sv, mv) in enumerate(zip(s5_vals, mc_vals)):
        ax_a.text(i - (w / 2 + gap / 2), sv + 0.015, f'+{sv:.2f}', ha='center', va='bottom',
                  color=NAVY, fontsize=6.9, fontweight='bold')
        ax_a.text(i + (w / 2 + gap / 2), mv + 0.015, f'+{mv:.2f}', ha='center', va='bottom',
                  color=RED, fontsize=6.9)

    ax_a.set_xlim(-0.55, len(CONTROLS) - 0.45)
    ax_a.set_ylim(0.0, 0.58)
    ax_a.set_xticks(x, [c[0] for c in CONTROLS], fontsize=7.1)
    ax_a.set_yticks([0.0, 0.2, 0.4], ['0.0', '0.2', '0.4'])
    ax_a.set_ylabel('GATE lead, $\\Delta_{\\mathrm{int}}$ (pts)', labelpad=3)
    clean(ax_a)
    ax_a.text(.5, 1.18, 'GATE lead over six conditioning controls', transform=ax_a.transAxes,
              ha='center', fontsize=8.8, fontweight='bold')
    ax_a.text(-.15, 1.16, 'a', transform=ax_a.transAxes, fontsize=10.2, fontweight='bold')
    ax_a.legend(
        [Patch(fc=NAVY), Patch(fc=RED)],
        ['IEMOCAP S5 (72.63)', 'MELD-C (66.58)'],
        loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=2, frameon=False,
        handlelength=1.1, handletextpad=.4, columnspacing=1.1,
    )

    # Panel (b)
    x2 = np.arange(len(ONEPASS))
    bw = 0.145
    offs = [-0.26, -0.09, 0.08, 0.26]
    for i, (lbl, vg, vj, vi, ns, vo) in enumerate(ONEPASS):
        ax_b.bar(i + offs[0], vg, width=bw, color=NAVY, zorder=3)
        ax_b.bar(i + offs[1], vj, width=bw, color=TEAL, zorder=3)
        if ns:
            ax_b.bar(i + offs[2], vi, width=bw, facecolor=PALE_RED, edgecolor=RED, lw=1.0, zorder=3)
        else:
            ax_b.bar(i + offs[2], vi, width=bw, color=RED, zorder=3)
        ax_b.plot([i + offs[3], i + offs[3]], [0, vo], color=PURPLE, lw=1.6, solid_capstyle='butt', zorder=3)
        ax_b.plot(i + offs[3], vo, 'D', ms=5.8, mfc=PURPLE, mec='white', mew=.5, zorder=4)

        ax_b.text(i + offs[0], vg + 0.025, f'+{vg:.2f}', ha='center', va='bottom',
                  color=NAVY, fontsize=6.9, fontweight='bold')
        ax_b.text(i + offs[1], vj + 0.025, f'+{vj:.2f}', ha='center', va='bottom',
                  color=TEAL, fontsize=6.9)
        ax_b.text(i + offs[2] - (0.02 if ns else 0.0), vi + 0.025,
                  f'+{vi:.2f}' + ('\u00b0' if ns else ''),
                  ha='center', va='bottom', color=RED, fontsize=6.9)
        ax_b.text(i + offs[3], vo + 0.055, f'{vo:.2f}', ha='center', va='bottom',
                  color=PURPLE, fontsize=6.9, fontweight='bold')

    ax_b.set_xlim(-0.48, len(ONEPASS) - 0.52)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_xticks(x2, [g[0] for g in ONEPASS], fontsize=7.1)
    ax_b.set_yticks([0.0, 0.3, 0.6, 0.9], ['0.0', '0.3', '0.6', '0.9'])
    ax_b.set_ylabel('Gain over $F_\\varnothing$ / $O$ (pts)', labelpad=3)
    clean(ax_b)
    ax_b.text(.5, 1.18, 'Gains over one-pass $F_\\varnothing$ and redundancy $O$', transform=ax_b.transAxes,
              ha='center', fontsize=8.8, fontweight='bold')
    ax_b.text(-.15, 1.16, 'b', transform=ax_b.transAxes, fontsize=10.2, fontweight='bold')

    h_b = [
        Patch(fc=NAVY),
        Patch(fc=TEAL),
        Patch(fc=RED),
        Line2D([], [], color=PURPLE, lw=1.4, marker='D', ms=5.0, mfc=PURPLE, mec=PURPLE),
    ]
    ax_b.legend(
        h_b, ['GATE', 'JOINT', 'INPUT (pale: \u00b0)', 'Redundancy $O$'],
        loc='upper center', bbox_to_anchor=(.5, 1.15), ncol=4, frameon=False,
        handlelength=1.0, handletextpad=.3, columnspacing=.65, fontsize=7.1,
    )

    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
