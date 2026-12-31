"""Figure 3: Reliance (left, open) and necessity (right, filled, 95% CIs) on MELD and IEMOCAP S5.
Output: relnec_large.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().with_suffix('.pdf')
NAVY, BLUE, RED, GOLD, GREEN, INK, GRID = (
    '#24436B', '#3D7EA6', '#C04A3A', '#B8761A', '#1F7A6E', '#1C2530', '#E6EBF2'
)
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
    'MELD': ((.45, .22, .70), (.27, .08, .55), (.18, .14, .15)),
    'IEMO': ((.65, .34, 1.00), (.37, .11, .75), (.28, .23, .25)),
}
WHOLE = {
    'MELD': ((.74, .47, 1.02), (.33, -.12, .54), (.41, .59, .48)),
    'IEMO': ((.91, .58, 1.38), (.38, -.17, .76), (.53, .75, .61)),
}


def fmt(v, s='{:.2f}'):
    return s.format(v).replace('-', '\u2212')


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=.5)
    ax.set_axisbelow(True)


def plot(out_path=OUT):
    y = lambda p: (p - 45.753) / (63.257 - 45.753) * .3
    ser = [
        ('Router (whole)', NAVY, 'o', '-'),
        ('Experts (whole)', RED, 'o', '-'),
        ('Router (bias)', BLUE, 's', '--'),
        ('Experts (bias)', GOLD, 's', '--'),
    ]
    ci = {
        'MELD': [
            ((77.843, 100.015), (54.505, 75.509)),
            ((63.84, 83.094), (28.249, 48.67)),
            ((63.256, 81.344), (52.171, 70.842)),
            ((51.587, 66.174), (41.669, 59.172)),
        ],
        'IEMO': [
            ((85.428, 112.267), (56.255, 80.177)),
            ((67.924, 91.846), (24.748, 46.92)),
            ((72.592, 94.763), (56.255, 78.427)),
            ((56.838, 74.342), (42.252, 62.09)),
        ],
    }
    lab = {
        'MELD': [(.75, .39), (.53, -.16), (.40, .24), (.21, .05)],
        'IEMO': [(.92, .44), (.57, -.19), (.69, .31), (.33, .06)],
    }

    fig, axs = plt.subplots(1, 2, figsize=(W, 1.98), sharey=True)
    fig.subplots_adjust(.143, .235, .995, .825, wspace=.05)
    for ax, k, t, l in zip(axs, ('MELD', 'IEMO'), ('MELD', 'IEMOCAP S5'), 'ab'):
        ax.axhspan(-.4, .15, color='#E6F4F1', zorder=0)
        ax.axhline(.15, color=GREEN, lw=.8, ls=(0, (3, 2)))
        ax.axhline(0, color=INK, lw=.6)
        if l == 'a':
            ax.text(-.46, .04, r'$\tau=0.15$', color=GREEN, fontsize=6.4, va='center', ha='left')
        val = [
            (WHOLE[k][0][0], WHOLE[k][1][0]),
            (WHOLE[k][0][1], WHOLE[k][1][1]),
            (BIAS[k][0][0], BIAS[k][1][0]),
            (BIAS[k][0][1], BIAS[k][1][1]),
        ]
        for i, ((n, c, mk, ls), v) in enumerate(zip(ser, val)):
            x = (0, 1) if i < 2 else (.13, 1.13)
            ax.plot(x, v, color=c, ls=ls, lw=1.15, zorder=2)
            for j in (0, 1):
                a, b = (y(q) for q in ci[k][i][j])
                ax.plot([x[j]] * 2, [a, b], color=c, lw=.9, alpha=.65, zorder=1)
                assert a < v[j] < b
                ax.plot(
                    x[j], v[j], mk, ms=4.6,
                    mfc='white' if j == 0 else c,
                    mec=c if j == 0 else 'white',
                    mew=1.1 if j == 0 else .5,
                    zorder=3, label=n if j else None,
                )
                ax.text(
                    -.09 if j == 0 else 1.22, lab[k][i][j], fmt(v[j]),
                    color=c, ha='right' if j == 0 else 'left', va='center',
                    fontsize=7.3, fontweight='bold' if i < 2 else 'normal',
                )
        ax.set_xlim(-.5, 1.66)
        ax.set_ylim(-.4, 1.2)
        ax.set_yticks([-.3, 0, .3, .6, .9, 1.2], [fmt(v, '{:.1f}') if v else '0' for v in (-.3, 0, .3, .6, .9, 1.2)])
        ax.set_xticks([.06, 1.06], ['Ablated\n(Rel)', 'Retrained\n(Nec)'])
        clean(ax)
        ax.text(.5, -.28, f'({l}) {t}', transform=ax.transAxes,
                ha='center', va='top', fontsize=8.0, fontweight='bold')

    axs[1].spines['left'].set_visible(False)
    axs[1].tick_params(axis='y', length=0)
    axs[0].set_ylabel('W-F1 loss (points)')
    h, n = axs[0].get_legend_handles_labels()
    fig.legend(
        [h[0], h[2], h[1], h[3]], [n[0], n[2], n[1], n[3]],
        loc='upper center', bbox_to_anchor=(.55, 1.015), ncol=2, frameon=False,
        handletextpad=.3, columnspacing=1.6, labelspacing=.20,
    )
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
