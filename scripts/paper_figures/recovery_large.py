"""Figure 4: Recovery against ablation damage for the 21 bias removals across 7 settings.
Output: recovery_large.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().with_suffix('.pdf')
RED, INK, GRID, GRAY = '#C04A3A', '#1C2530', '#E6EBF2', '#55606E'
CORPUS = {'MELD': '#2A5C9A', 'IEMOCAP': '#1F8A70', 'M3ED': '#C77F12'}  # pairwise distinct under CVD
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

# corpus, Rel (router, experts, both), Rec (same order); one row per setting of Table 10
BIAS = [
    ('MELD', (.45, .22, .70), (.18, .14, .15)),
    ('IEMOCAP', (.65, .34, 1.00), (.28, .23, .25)),
    ('MELD', (.37, .19, .59), (.17, .15, .13)),      # cached features
    ('IEMOCAP', (.59, .35, .95), (.26, .29, .28)),   # cached features
    ('M3ED', (.57, .33, .95), (.26, .24, .28)),
    ('MELD', (.39, .18, .61), (.19, .12, .17)),      # sparse MoE
    ('IEMOCAP', (.57, .28, .82), (.28, .19, .22)),   # sparse MoE
]


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    fig, ax = plt.subplots(figsize=(W, 1.9))
    fig.subplots_adjust(.125, .158, .985, .835)
    single = [(rel[i], rec[i]) for _, rel, rec in BIAS for i in (0, 1)]
    rho = sum(a * b for a, b in single) / sum(a * a for a, _ in single)

    ax.plot([0, 1.03], [0, 1.03 * rho], color=GRAY, lw=1, ls=(0, (4, 2)), zorder=1)
    for corpus, rel, rec in BIAS:
        color = CORPUS[corpus]
        ax.plot([rel[2]] * 2, [rec[2], rec[0] + rec[1]], color=RED, lw=.7, alpha=.35, zorder=1)
        ax.plot(rel[2], rec[0] + rec[1], '^', mfc='white', mec=RED, mew=1, ms=5, zorder=3)
        order = (1, 0, 2)  # by damage: experts, router, both
        ax.plot([rel[i] for i in order], [rec[i] for i in order], color=color, lw=1.1, alpha=.55, zorder=2)
        for i, marker, size in ((0, 'o', 5), (1, 's', 4.6), (2, '^', 5.6)):
            # M3ED and IEMOCAP (cached) coincide at the joint removal: the larger marker stays visible behind.
            big = 2.6 if corpus == 'M3ED' and i == 2 else 0
            ax.plot(rel[i], rec[i], marker, color=color, ms=size + big, mew=.5, mec='white', zorder=3 if big else 4)

    ax.text(.30, .055, 'Proportional fit', color=GRAY)
    ax.plot([.225, .292], [.225 * rho - .006, .072], color=GRAY, lw=.7)

    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, .62)
    ax.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.50', '0.75', '1.00'])
    ax.set_yticks([0, .2, .4, .6], ['0', '0.2', '0.4', '0.6'])
    ax.set_xlabel('Ablation damage (W-F1 points)')
    ax.set_ylabel('Recovery (points)')
    clean(ax)

    def key(marker, **kw):
        return plt.Line2D([], [], ls='none', marker=marker, **{'color': INK, 'mec': 'white', 'mew': .5, **kw})

    sites = [key('s', ms=4.8), key('o', ms=5.2), key('^', ms=5.8), key('^', ms=5, mfc='white', mec=RED, mew=1)]
    opts = dict(loc='upper center', frameon=False, borderpad=0, borderaxespad=0)
    fig.legend(sites, ['Experts', 'Router', 'Both', 'Both, if additive'], bbox_to_anchor=(.55, .99), ncol=4,
               handletextpad=.1, columnspacing=.9, **opts)
    fig.legend([plt.Line2D([], [], color=c, lw=2) for c in CORPUS.values()], list(CORPUS), bbox_to_anchor=(.55, .915),
               ncol=3, handletextpad=.5, columnspacing=1.6, handlelength=1.3, **opts)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
