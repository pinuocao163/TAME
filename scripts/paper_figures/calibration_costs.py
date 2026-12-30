"""Figure 5: Plain ablation vs. calibrated estimates for (a) removal costs and (b) redundancy,
across bias and whole-summary removals.
Output: calibration_costs.pdf at exact ACL column width (3.03 in). Values from the recovery table."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, RED, GOLD, GREEN, INK, GRID = '#24436B', '#C04A3A', '#B8761A', '#1F7A6E', '#1C2530', '#E6EBF2'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.5, 'axes.labelsize': 7.8, 'axes.titlesize': 8.2,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 7.4, 'legend.fontsize': 7.4, 'pdf.fonttype': 42,
    'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4, 'xtick.major.pad': 2, 'ytick.major.pad': 1.8,
    'axes.labelpad': 2, 'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': INK,
    'ytick.color': INK, 'axes.edgecolor': INK, 'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial', 'mathtext.it': 'Arial:italic',
})

# setting: Rel (router, experts, both), Nec, Rec
BIAS = {
    'MELD':   ((.45, .22, .70), (.27, .08, .55), (.18, .14, .15)),
    'IEMO':   ((.65, .34, 1.00), (.37, .11, .75), (.28, .23, .25)),
    'MELD-c': ((.37, .19, .59), (.21, .04, .46), (.17, .15, .13)),
    'IEMO-c': ((.59, .35, .95), (.33, .06, .68), (.26, .29, .28)),
    'M3ED':   ((.57, .33, .95), (.32, .09, .67), (.26, .24, .28)),
    'MELD-s': ((.39, .18, .61), (.20, .06, .45), (.19, .12, .17)),
    'IEMO-s': ((.57, .28, .82), (.30, .09, .60), (.28, .19, .22)),
}
WHOLE = {
    'MELD': ((.74, .47, 1.02), (.33, -.12, .54), (.41, .59, .48)),
    'IEMO': ((.91, .58, 1.36), (.38, -.17, .76), (.53, .75, .61)),
}


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig = plt.figure(figsize=(W, 1.88))
    A = fig.add_axes([.132, .335, .362, .455])
    B = fig.add_axes([.624, .335, .366, .455])

    al = lambda: dict(ls='none', mfc='white', mec=RED, mew=1, ms=4.3)
    ar = lambda ax, x, a, b: ax.annotate(
        '', (x, b), (x, a),
        arrowprops=dict(arrowstyle='-|>', lw=.5, color='#9AA7B6', mutation_scale=4.5, shrinkA=2.5, shrinkB=2.5),
        zorder=2,
    )

    for ax, lo, hi in ((A, -.25, .48), (B, .13, .63)):
        ax.fill_between([lo, hi], [lo - .05, hi - .05], [lo + .05, hi + .05], color='#DFF0ED', zorder=0, lw=0)
        ax.plot([lo, hi], [lo, hi], color=GREEN, lw=1, zorder=1)
        ax.set_xlim(lo, hi)

    A.fill_between([-.25, .15], .15, 1, color='#FBF0EE', zorder=0, lw=0)
    A.axvline(.15, color=GREEN, lw=.7, ls=(0, (3, 2)))
    A.axhline(.15, color=GREEN, lw=.7, ls=(0, (3, 2)))

    for D, c in ((BIAS, NAVY), (WHOLE, GOLD)):
        for r, n, e in D.values():
            for i, mk in ((0, 'o'), (1, 's')):
                ar(A, n[i], r[i], r[i] - e[2])
                A.plot(n[i], r[i], mk, zorder=3, **al())
                A.plot(n[i], r[i] - e[2], 'D' if c == GOLD else mk, color=c, ms=4.2, mec='white', mew=.4, zorder=4)
            O, OF = n[2] - n[0] - n[1], r[2] - r[0] - r[1]
            ar(B, O, OF, OF + e[2])
            B.plot(O, OF, 'o', zorder=3, **al())
            B.plot(O, OF + e[2], 'D' if c == GOLD else 'o', color=c, ms=4.2, mec='white', mew=.4, zorder=4)

    A.text(-.235, .745, 'False\nalarm', color=RED, fontweight='bold', linespacing=1.05)
    A.set_ylim(-.1, 1)
    A.set_xticks([-.2, 0, .15, .4], ['\u22120.2', '0', '0.15', '0.4'])
    A.set_yticks([0, .3, .6, .9], ['0', '0.3', '0.6', '0.9'])

    B.axhline(0, color=INK, lw=.6)
    B.set_ylim(-.27, .65)
    B.set_xticks([.2, .4, .6], ['0.2', '0.4', '0.6'])
    B.set_yticks([-.2, 0, .2, .4, .6], ['\u22120.2', '0', '0.2', '0.4', '0.6'])

    for ax, t, l in ((A, 'Removal costs', 'a'), (B, 'Redundancy', 'b')):
        ax.set_xlabel('Retrained (points)', labelpad=1.8)
        clean(ax)
        ax.text(.5, -.46, f'({l}) {t}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8.0, fontweight='bold')
    A.set_ylabel('Estimate (points)', labelpad=1)

    h = [
        Line2D([], [], marker='o', **al()),
        Line2D([], [], marker='D', color=GOLD, ls='none', ms=4.4),
        Line2D([], [], marker='o', color=NAVY, ls='none', ms=4.4),
        Patch(fc='#DFF0ED', ec=GREEN, lw=.8),
    ]
    fig.legend(
        h, ['Plain ablation', 'Calibrated (whole)', 'Calibrated (bias)', '$y=x$ \u00b1 0.05'],
        loc='upper center', bbox_to_anchor=(.55, 1.012), ncol=2, frameon=False,
        handletextpad=.35, columnspacing=1.5, labelspacing=.2, handlelength=1.4,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
