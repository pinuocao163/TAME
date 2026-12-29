"""Figure 7. Compare additive interactions across corpora, splits, and features."""

from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


OUT = Path(__file__).resolve().with_suffix('.pdf')
INK = '#1C2530'
MUTED = '#52606D'
BLUE = '#2166A0'
RULE = '#D2DBE5'
TRACK = '#EBF0F5'

# Setting, IEMOCAP S5, MELD-P, and whether both intervals include zero.
GROUPS = [
    ('Features and normalization', [
        ('SDT cache', 0.47, 0.34, False),
        ('WavLM + CLIP', 0.41, 0.29, False),
        ('Both LN', 0.41, 0.29, False),
        ('Frozen attention', 0.40, 0.31, False),
        ('Neither LN', 0.38, 0.27, False),
    ]),
    ('Nine-branch controls', [
        ('Plain + supervision', 0.40, 0.28, False),
        ('Causal mask', 0.40, 0.26, False),
        ('Plain experts', 0.36, 0.27, False),
    ]),
    ('Alternative backbones', [
        ('Multimodal', 0.38, 0.23, False),
        ('Omni-7B', 0.36, 0.22, False),
        ('Text only', 0.27, 0.20, False),
        ('EmoBERTa', 0.24, 0.17, False),
        ('BiGRU + skip', 0.24, 0.16, False),
        ('BiGRU', 0.11, 0.10, True),
    ]),
]

# Setting, interaction (W-F1 points), and biased W-F1 in INPUT and GATE.
SPLITS = [
    ('MELD-F · WavLM', 0.31, 66.65, 67.23),
    ('MELD-C · WavLM', 0.32, 66.62, 67.21),
    ('MELD-C · cache', 0.35, 65.94, 66.58),
    ('M3ED · CLIP', 0.36, 57.47, 58.14),
    ('M3ED · AffectDenseFace', 0.34, 57.12, 57.76),
]


def draw_corpora(ax, groups):
    n_rows = sum(len(settings) for _, settings in groups)
    height = 2.8 + 1.36 * len(groups) + .91 * n_rows
    ax.set(xlim=(0, 100), ylim=(height, 0))
    ax.set_axis_off()

    pairs = np.asarray([(s5, meld) for _, rows in groups for _, s5, meld, _ in rows])
    ax.text(0, .76, '(a) Cross-corpus comparison', fontsize=8.9, weight='bold', va='center')
    if len(pairs) >= 2 and np.all(np.ptp(pairs, axis=0) > 0):
        correlation = np.corrcoef(pairs.T)[0, 1]
        ax.text(100, .76, f'$r = {correlation:.2f}$', ha='right', va='center', color=MUTED)
    ax.text(0, 2.12, r'Interaction, $\Delta_{\mathrm{int}}$ (pts)', va='center', color=MUTED)
    for col, name in zip((63, 88), ('IEMOCAP S5', 'MELD-P')):
        ax.text(col, 2.12, name, ha='center', va='center', weight='bold')

    row = 3.25
    limit = max(.5, np.abs(pairs).max(initial=0))
    for group, settings in groups:
        ax.hlines(row - .5, 0, 100, color=RULE, linewidth=.65)
        ax.text(0, row, group, va='center', weight='bold', color=MUTED, fontsize=7.5)
        row += .96
        for label, s5, meld, includes_zero in settings:
            ax.text(.3, row, label, va='center')
            for col, value in zip((63, 88), (s5, meld)):
                palette = 'Reds' if value < 0 else 'Blues'
                color = 'white' if includes_zero else mpl.colormaps[palette](.12 + .375 * abs(value) / limit)
                ax.add_patch(Rectangle(
                    (col - 11.85, row - .385), 23.7, .77,
                    facecolor=color, edgecolor=BLUE if includes_zero else 'none',
                    linewidth=.65,
                ))
                ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8.1)
            row += .91
        row += .40


def draw_splits(ax, splits):
    ax.set(xlim=(0, 100), ylim=(2.95 + 1.05 * len(splits), 0))
    ax.set_axis_off()
    ax.text(0, .61, '(b) Other splits and visual features', fontsize=8.9, weight='bold', va='center')
    ax.text(0, 1.88, 'Setting', va='center', weight='bold')
    ax.text(57, 1.88, r'$\Delta_{\mathrm{int}}$ (pts)', ha='center', va='center', weight='bold')
    ax.text(100, 1.88, 'Biased W-F1', ha='right', va='center', weight='bold')
    ax.hlines(2.38, 0, 100, color=RULE, linewidth=.65)

    bar_start, bar_width = 44.5, 16.5
    scale_min = min(0, *(value for _, value, _, _ in splits))
    scale_max = max(.40, *(value for _, value, _, _ in splits))
    units = bar_width / (scale_max - scale_min)
    zero = bar_start - scale_min * units
    for row, (label, value, score_input, score_gate) in enumerate(splits):
        y = 3.03 + row * 1.05
        ax.text(0, y, label, va='center', fontsize=7.5)
        ax.barh(y, bar_width, left=bar_start, height=.36, color=TRACK)
        color = '#B84A39' if value < 0 else BLUE
        ax.barh(y, units * value, left=zero, height=.36, color=color)
        ax.text(72, y, f'{value:+.2f}', ha='right', va='center', color=color, fontsize=7.5)
        scores = '—' if score_input is None or score_gate is None else f'{score_input:.2f} → {score_gate:.2f}'
        ax.text(100, y, scores, ha='right', va='center', fontsize=7.5)


def plot(out_path=OUT, groups=GROUPS, splits=SPLITS):
    corpora_height = (.45 + .105 * sum(len(rows) for _, rows in groups) + .31 * len(groups)) if groups else 0
    splits_height = (.47 + .16 * len(splits)) if splits else 0
    height = corpora_height + splits_height + (.08 if groups and splits else 0) + .10
    if not groups and not splits:
        raise ValueError('Figure 7 requires cross-corpus or other-split estimates')
    with mpl.rc_context({'font.family': 'DejaVu Sans', 'font.size': 7.9,
                         'pdf.fonttype': 42, 'text.color': INK}):
        fig = plt.figure(figsize=(3.14, height))
        if groups:
            draw_corpora(fig.add_axes([.014, 1 - (corpora_height + .03) / height, .972, corpora_height / height]), groups)
        if splits:
            draw_splits(fig.add_axes([.014, .043 / height, .972, splits_height / height]), splits)
        fig.savefig(out_path)
        plt.close(fig)


if __name__ == '__main__':
    plot()
