"""Figure 6 (Appendix D.2): Annotated heatmap of single-pathway cost MAE
(W-F1 points) across 8 removal types and 5 offset sources.
Output: offsets_heatmap.pdf at exact ACL column width (3.03 in)."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().with_suffix('.pdf')

INK = '#1C2530'
MUTED = '#52606D'
RULE = '#C9D3DF'
W = 3.03

mpl.rcParams.update({
    'font.family': 'Arial', 'font.size': 7.1, 'pdf.fonttype': 42,
    'text.color': INK, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
})

ROWS = [
    ('Bias, first two',       4,  [0.208, 0.048, 0.048, 0.023, 0.002], False),
    ('Bias, other five',      10, [0.214, 0.050, 0.047, 0.030, 0.027], False),
    ('Bias, frozen attn.',    4,  [0.160, 0.040, 0.050, 0.050, 0.058], False),
    ('Bias, separate attn.*', 4,  [0.193, 0.018, 0.018, 0.083, 0.090], True),
    ('Bias, four paths',      12, [0.243, 0.085, None,  0.027, None],  False),
    ('Whole, dynamic*',       4,  [0.570, 0.370, 0.362, 0.100, 0.122], True),
    ('Whole, additive',       4,  [0.500, 0.300, 0.292, 0.030, 0.032], False),
    ('New, set in advance',   4,  [0.212, 0.097, 0.097, 0.043, 0.022], False),
]

COLS = ['Abl.', 'Fixed\n0.20', 'Per\npath', 'Con-\ntrol', '+\npath']

CMAP = LinearSegmentedColormap.from_list(
    'err_map',
    [(0.0, '#E3F2EF'), (0.14, '#F5F7FA'), (0.32, '#FCE5CF'), (0.65, '#EA9A7F'), (1.0, '#C85645')],
)


def plot(out_path=OUT):
    fig = plt.figure(figsize=(W, 2.52))
    ax = fig.add_axes([.01, .02, .98, .96])
    n_rows = len(ROWS)
    ax.set(xlim=(0, 100), ylim=(n_rows + 2.48, 0))
    ax.set_axis_off()

    xs = [48.2, 59.1, 70.0, 81.8, 92.7]
    cw = 10.3

    ax.text(59.1, 0.52, 'No new model', ha='center', va='center', fontsize=7.0, fontweight='bold', color=MUTED)
    ax.plot([43.0, 75.2], [0.92, 0.92], color=RULE, lw=.7)
    ax.text(87.25, 0.52, 'One new model', ha='center', va='center', fontsize=7.0, fontweight='bold', color='#24436B')
    ax.plot([76.6, 97.9], [0.92, 0.92], color='#24436B', lw=.75)

    ax.text(0.5, 1.55, 'Removal (n)', ha='left', va='center', fontsize=7.1, fontweight='bold')
    for x, col in zip(xs, COLS):
        ax.text(x, 1.55, col, ha='center', va='center', fontsize=6.7, fontweight='bold', linespacing=1.0)
    ax.plot([0.5, 98.2], [2.15, 2.15], color=INK, lw=.75)
    ax.plot([75.9, 75.9], [2.25, n_rows + 2.25], color=RULE, lw=.7, ls='--')

    for r_idx, (label, n_val, vals, excl) in enumerate(ROWS):
        y = 2.75 + r_idx * 0.95
        if r_idx == len(ROWS) - 1:
            ax.plot([0.5, 98.2], [y - .48, y - .48], color=RULE, lw=.65)
            y += 0.08
        ax.text(0.5, y, f'{label} ({n_val})', ha='left', va='center', fontsize=6.7,
                color='#8E4326' if excl else INK)
        for c_idx, (x, v) in enumerate(zip(xs, vals)):
            if v is None:
                ax.text(x, y, '\u2014', ha='center', va='center', fontsize=6.7, color=MUTED)
                continue
            norm_v = min(1.0, (v / 0.42) ** 0.62)
            fc = CMAP(norm_v)
            ec = '#24436B' if (c_idx == 3 and not excl) else 'white'
            lw = .85 if (c_idx == 3 and not excl) else .4
            ax.add_patch(Rectangle((x - cw / 2, y - .38), cw, .76, facecolor=fc, edgecolor=ec, linewidth=lw))
            txt_col = 'white' if norm_v > 0.78 else INK
            ax.text(x, y, f'{v:.3f}', ha='center', va='center', fontsize=6.4,
                    color=txt_col, fontweight='bold' if (c_idx == 3 and not excl) else 'normal')

    ax.plot([0.5, 98.2], [n_rows + 2.38, n_rows + 2.38], color=INK, lw=.75)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == '__main__':
    plot()
