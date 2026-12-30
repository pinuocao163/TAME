"""Figure 7. Compare additive interactions across corpora, splits, and features.
Styled with a perceptually uniform Nature/Science multi-hue sequential palette
(warm ivory -> ice aqua -> cerulean -> deep Oxford indigo), colorblind-safe."""

from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np


OUT = Path(__file__).resolve().with_suffix('.pdf')
INK = '#182433'
MUTED = '#526273'
INDIGO = '#1D4678'
CERULEAN = '#3A82B5'
CORAL = '#D15847'
RULE = '#D8E1EA'
TRACK = '#EDF2F7'

# Nature / ColorBrewer-refined multi-hue sequential palette (YlGnBu editorial)
NATURE_SEQ = LinearSegmentedColormap.from_list(
    'nature_ylgnbu',
    ['#FAF8F0', '#D9EFEA', '#8FC8DE', '#3F86BC', '#1B4374'],
)
NATURE_NEG = LinearSegmentedColormap.from_list(
    'nature_coral',
    ['#FDF5F2', '#F5C9BC', '#E0846E', '#C44536'],
)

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


def _text_color(rgba):
    r, g, b = rgba[:3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    return 'white' if lum < 0.47 else INK


def draw_corpora(ax, groups):
    n_rows = sum(len(settings) for _, settings in groups)
    height = 1.65 + 1.32 * len(groups) + .90 * n_rows
    ax.set(xlim=(0, 100), ylim=(height, 0))
    ax.set_axis_off()

    pairs = np.asarray([(s5, meld) for _, rows in groups for _, s5, meld, _ in rows])
    corr_txt = ''
    if len(pairs) >= 2 and np.all(np.ptp(pairs, axis=0) > 0):
        correlation = np.corrcoef(pairs.T)[0, 1]
        corr_txt = f' ($r = {correlation:.2f}$)'

    ax.text(0, .75, r'Interaction, $\Delta_{\mathrm{int}}$ (pts)', va='center', color=MUTED, fontsize=7.6)
    for col, name in zip((63, 88), ('IEMOCAP S5', 'MELD-P')):
        ax.text(col, .75, name, ha='center', va='center', weight='bold', fontsize=8.0, color=INK)

    row = 1.92
    limit = max(.50, float(np.abs(pairs).max(initial=0)) + 0.03)
    for group, settings in groups:
        ax.hlines(row - .50, 0, 100, color=RULE, linewidth=.65)
        ax.text(0, row, group, va='center', weight='bold', color=MUTED, fontsize=7.4)
        row += .94
        for label, s5, meld, includes_zero in settings:
            ax.text(.3, row, label, va='center', fontsize=7.8, color=INK)
            for col, value in zip((63, 88), (s5, meld)):
                if includes_zero:
                    color = 'white'
                    edge = CERULEAN
                    lw = .95
                    tcol = INDIGO
                else:
                    cmap = NATURE_NEG if value < 0 else NATURE_SEQ
                    t = min(1.0, max(0.08, abs(value) / limit))
                    color = cmap(t)
                    edge = 'white'
                    lw = .5
                    tcol = _text_color(color)
                ax.add_patch(FancyBboxPatch(
                    (col - 11.4, row - .35), 22.8, .70,
                    boxstyle='round,pad=0.0,rounding_size=0.14',
                    mutation_aspect=0.18,
                    facecolor=color, edgecolor=edge, linewidth=lw,
                ))
                ax.text(col, row, f'{value:.2f}', ha='center', va='center', fontsize=8.0,
                        color=tcol, weight='bold' if tcol == 'white' else 'normal')
            row += .90
        row += .38
    return corr_txt


def draw_splits(ax, splits):
    ax.set(xlim=(0, 100), ylim=(1.85 + 1.05 * len(splits), 0))
    ax.set_axis_off()
    ax.text(0, .72, 'Setting', va='center', weight='bold', fontsize=7.8, color=INK)
    ax.text(55.5, .72, r'$\Delta_{\mathrm{int}}$ (pts)', ha='center', va='center',
            weight='bold', fontsize=7.8, color=INK)
    ax.text(100, .72, 'Biased W-F1', ha='right', va='center', weight='bold', fontsize=7.8, color=INK)
    ax.hlines(1.25, 0, 100, color=RULE, linewidth=.65)

    bar_start, bar_width = 43.5, 17.5
    scale_min = min(0, *(value for _, value, _, _ in splits))
    scale_max = max(.40, *(value for _, value, _, _ in splits))
    units = bar_width / (scale_max - scale_min)
    zero = bar_start - scale_min * units
    for row, (label, value, score_input, score_gate) in enumerate(splits):
        y = 1.95 + row * 1.05
        ax.text(0, y, label, va='center', fontsize=7.5, color=INK)
        ax.barh(y, bar_width, left=bar_start, height=.38, color=TRACK)
        color = CORAL if value < 0 else (INDIGO if 'M3ED' in label else CERULEAN)
        ax.barh(y, units * value, left=zero, height=.38, color=color)
        ax.text(72.5, y, f'{value:+.2f}', ha='right', va='center', color=color,
                fontsize=7.5, weight='bold')
        scores = '—' if score_input is None or score_gate is None else f'{score_input:.2f} → {score_gate:.2f}'
        ax.text(100, y, scores, ha='right', va='center', fontsize=7.4, color=MUTED)


def plot(out_path=OUT, groups=GROUPS, splits=SPLITS):
    if not groups and not splits:
        raise ValueError('Figure 7 requires cross-corpus or other-split estimates')
    with mpl.rc_context({'font.family': 'Arial', 'font.size': 7.8,
                         'pdf.fonttype': 42, 'text.color': INK,
                         'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                         'mathtext.it': 'Arial:italic'}):
        fig = plt.figure(figsize=(3.4893, 4.30))
        if groups and splits:
            corr_txt = draw_corpora(fig.add_axes([.014, .378, .972, .608]), groups)
            fig.text(.50, .354, f'(a) Cross-corpus comparison{corr_txt}',
                     ha='center', va='top', fontsize=8.3, weight='bold', color=INK)
            draw_splits(fig.add_axes([.014, .062, .972, .258]), splits)
            fig.text(.50, .014, '(b) Other splits and visual features',
                     ha='center', va='bottom', fontsize=8.3, weight='bold', color=INK)
        elif groups:
            corr_txt = draw_corpora(fig.add_axes([.014, .08, .972, .90]), groups)
            fig.text(.50, .02, f'(a) Cross-corpus comparison{corr_txt}',
                     ha='center', va='bottom', fontsize=8.3, weight='bold', color=INK)
        else:
            draw_splits(fig.add_axes([.014, .12, .972, .84]), splits)
            fig.text(.50, .02, '(b) Other splits and visual features',
                     ha='center', va='bottom', fontsize=8.3, weight='bold', color=INK)
        fig.savefig(out_path)
        plt.close(fig)


if __name__ == '__main__':
    plot()
