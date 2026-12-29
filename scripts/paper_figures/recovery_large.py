"""Figure 4: Recovery against ablation damage for the 21 bias removals across 7 settings.
Output: recovery_large.pdf at exact ACL column width (3.03 in). Values from Table 6."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, RED, GREEN, INK, GRID = '#27456F', '#BB4A38', '#217A6F', '#1C2530', '#E5E9F0'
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
    'MELD-c': ((.38, .18, .60), (.20, .04, .46), (.18, .14, .14)),
    'IEMO-c': ((.60, .35, .94), (.33, .06, .68), (.27, .29, .26)),
    'M3ED':   ((.62, .34, .95), (.32, .09, .67), (.30, .25, .28)),
    'MELD-s': ((.35, .21, .59), (.20, .06, .45), (.15, .15, .14)),
    'IEMO-s': ((.58, .31, .86), (.30, .09, .60), (.28, .22, .26)),
}


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig, ax = plt.subplots(figsize=(W, 1.9))
    fig.subplots_adjust(.125, .165, .985, .885)
    single = [(r[i], c[i]) for r, _, c in BIAS.values() for i in (0, 1)]
    allrec = [v for *_, c in BIAS.values() for v in c]
    rho = sum(a * b for a, b in single) / sum(a * a for a, _ in single)

    ax.axhspan(min(allrec), max(allrec), color='#EAF0F8', zorder=0)
    ax.axhline(sum(allrec) / 21, color=NAVY, lw=.8, ls=':', zorder=1)
    ax.plot([0, 1.03], [0, 1.03 * rho], color='#55606E', lw=1, ls=(0, (4, 2)), zorder=1)

    for i, (r, _, c) in enumerate(BIAS.values()):
        ax.plot([r[2]] * 2, [c[2], c[0] + c[1]], color=RED, lw=.8, alpha=.4, zorder=1)
        kw = dict(ls='none', zorder=3, mew=.5, mec='white')
        ax.plot(r[0], c[0], 'o', color=NAVY, ms=5, label='Router' if not i else None, **kw)
        ax.plot(r[1], c[1], 's', color=GREEN, ms=4.6, label='Experts' if not i else None, **kw)
        ax.plot(r[2], c[2], '^', color='#1B2F4F', ms=5.4, label='Both' if not i else None, **kw)
        ax.plot(
            r[2], c[0] + c[1], '^', mfc='white', mec=RED, mew=1.1, ms=5.2,
            ls='none', zorder=3, label='Both, if additive' if not i else None,
        )

    ax.text(.025, .322, f'All 21 recoveries ({min(allrec):.2f}\u2013{max(allrec):.2f})', color=NAVY, fontweight='bold')
    ax.text(.265, .075, 'Proportional fit', color='#55606E')
    ax.plot([.215, .258], [.215 * rho - .006, .088], color='#55606E', lw=.7)

    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, .62)
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.50', '0.75', '1.00'])
    ax.set_yticks([0, .2, .4], ['0', '0.2', '0.4'])
    ax.set_xlabel('Ablation damage (W-F1 points)')
    ax.set_ylabel('Recovery (points)')
    clean(ax)
    fig.legend(
        loc='upper center', bbox_to_anchor=(.53, 1.02), ncol=4, frameon=False,
        handletextpad=.1, columnspacing=.9,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
