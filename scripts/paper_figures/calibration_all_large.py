"""Figure 5: Plain ablation vs. calibrated estimates for (a) removal costs, (b) redundancy,
and (c) repair overlap Omega across bias and whole-summary removals.
Output: calibration_all_large.pdf at exact ACL column width (3.03 in). Values from Table 6."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, RED, GOLD, GREEN, INK, GRID = '#27456F', '#BB4A38', '#B47418', '#217A6F', '#1C2530', '#E5E9F0'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.5, 'axes.labelsize': 7.8, 'axes.titlesize': 8.4,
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
    'MELD-c': ((.37, .16, .60), (.20, .04, .46), (.17, .12, .14)),
    'IEMO-c': ((.61, .34, .94), (.33, .06, .68), (.28, .28, .26)),
    'M3ED':   ((.62, .35, .95), (.32, .09, .67), (.30, .26, .28)),
    'MELD-s': ((.36, .22, .59), (.20, .06, .45), (.16, .16, .14)),
    'IEMO-s': ((.60, .33, .86), (.30, .09, .60), (.30, .24, .26)),
}
WHOLE = {
    'MELD': ((.74, .47, 1.02), (.33, -.12, .54), (.41, .59, .48)),
    'IEMO': ((.91, .58, 1.37), (.38, -.17, .76), (.53, .75, .61)),
}
OMEGA = {'MELD': .17, 'IEMO': .26, 'MELD-c': .15, 'IEMO-c': .30, 'M3ED': .28, 'MELD-s': .18, 'IEMO-s': .28}
OMEGA_W = {'MELD': .52, 'IEMO': .67}


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def panel(ax, s, dx=-.16, dy=1.05):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9.2, fontweight='bold')


def plot(out_path=OUT):
    fig = plt.figure(figsize=(W, 2.85))
    A = fig.add_axes([.128, .525, .365, .325])
    B = fig.add_axes([.62, .525, .37, .325])
    C = fig.add_axes([.128, .105, .862, .255])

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
        ax.set_title(t, fontweight='bold', pad=3)
        ax.set_xlabel('Retrained (points)')
        clean(ax)
        panel(ax, l, -.27, 1.04)
    A.set_ylabel('Estimate (points)', labelpad=1)

    x = 0
    ticks = []
    for D, c, mk in ((OMEGA, NAVY, 'o'), (OMEGA_W, GOLD, 'D')):
        for k, v in D.items():
            C.plot([x, x], [0, v], color=c, lw=1.7, solid_capstyle='butt', zorder=2)
            C.plot(x, v, mk, color=c, ms=5, mec='white', mew=.5, zorder=3)
            C.text(x, v + .065, f'{v:.2f}', ha='center', color=INK, fontsize=7.4)
            ticks.append((x, k))
            x += 1
        x += .25

    C.axvspan(6.62, 9, color='#FBF6EC', zorder=0)
    C.axhline(0, color=RED, lw=.8, ls=(0, (3, 2)))
    C.set_xlim(-.5, 8.75)
    C.set_ylim(0, .92)
    C.text(3, .70, 'Bias removal (7 settings)', ha='center', color=NAVY, fontweight='bold')
    C.text(6.72, .755, 'Whole', color=GOLD, fontweight='bold')
    C.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], rotation=27, ha='right', rotation_mode='anchor')
    C.set_yticks([0, .4, .8], ['0', '0.4', '0.8'])
    C.set_ylabel('$\\Omega$ (points)', labelpad=3)
    C.set_title('Repair overlap ($\\Omega=0$ if additive)', fontweight='bold', pad=2.5)
    clean(C)
    panel(C, 'c', -.128, 1.06)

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
