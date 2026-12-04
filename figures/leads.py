"""Figure 3: with one foot, the model's located sensitivity and its difference from the best one-foot rule, by the lesion's peak rise, by
the alarm rate, and by the lesion's place and width, from results/located.json.

    uv run python -m figures.leads [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from comparison.criteria import ALARM_RATE, RULES
from comparison.located import RESULTS, WIDTHS_CM
from figures.style import GUIDE_TEXT, MM, MODEL, OTHER, RULE, SEPARATOR, TEXT_MM, ZERO, comparison_rows, difference_marks, percent, save
from lesions.build import RISE

LOCATED = json.loads(RESULTS.read_text())
HEIGHT_MM, KEY_MM = 97, 6             # of a figure of two comparisons and the rows beside them, and of its key over them
REGIONS = dict(hallux='Hallux', lesser_toes='Lesser toes', heads='Metatarsal heads', midfoot='Midfoot', heel='Heel')


def curves(leads):
    """{quantity: its values over the given comparisons}."""
    return {k: np.array([lead[k] for lead in leads]) for k in ('method', 'best', 'gap', 'low', 'high')}


def difference_range(leads):
    """The limits of a difference axis that hold every interval, at whole tenths and with zero inside."""
    low, high = min(lead['low'] for lead in leads), max(lead['high'] for lead in leads)
    return min(np.floor(10 * low) / 10, -0.1), np.ceil(10 * high) / 10


def three_panels():
    """A figure with two comparisons over their differences and, beside them, rows over the whole height: (figure, the two pairs of axes, the
    rows' axes)."""
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM))
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - KEY_MM / HEIGHT_MM))
    grid = fig.add_gridspec(2, 4, height_ratios=[2.1, 1], width_ratios=[1, 1, 1.1, 0.7])
    return fig, [[fig.add_subplot(grid[row, column]) for row in range(2)] for column in range(2)], [fig.add_subplot(grid[:, column]) for column in (2, 3)]


def comparison_panels(axes, x, lead, title, xlabel, tick_labels, differences, guide=None, guide_label=None, others=()):
    """One comparison in two axes: above, the located sensitivity of the model and of the best rule (the point estimate's rule at each x,
    dashed) over others, (values, style) of further lines; below, the paired difference with its 95 % interval; on both, a guide at the
    comparison the paper states. Returns the lines of the best rule and the model."""
    sensitivity, difference = axes
    for values, style in others:
        sensitivity.plot(x, values, **style)
    rule, = sensitivity.plot(x, lead['best'], '--s', color=RULE, mfc='white', ms=3.2, lw=1.0, zorder=3)
    model, = sensitivity.plot(x, lead['method'], '-o', color=MODEL, ms=3.2, lw=1.2, zorder=4)
    sensitivity.set(ylim=(0, 1), xticks=x)
    sensitivity.set_title(title, loc='left', fontweight='bold')
    sensitivity.tick_params(labelbottom=False)

    difference.axhline(0, color=ZERO, lw=0.8, zorder=1)
    difference_marks(difference, lead['gap'], x, lead['low'], lead['high'], vertical=True)
    difference.set(ylim=differences, xlabel=xlabel)
    difference.set_xticks(x, tick_labels)
    percent(sensitivity.yaxis, difference.yaxis)

    if guide is not None:
        for ax in axes:
            ax.axvline(guide, color=SEPARATOR, lw=0.6, ls=':', zorder=0)
        at_end = guide == x[-1]    # the label stands over the curves, where the panel has room
        sensitivity.annotate(guide_label, (guide, 0.985), xytext=(-3 if at_end else 3, 0), textcoords='offset points', color=GUIDE_TEXT,
                             fontsize=plt.rcParams['legend.fontsize'], ha='right' if at_end else 'left', va='top', linespacing=1.1)
    return rule, model


def key(fig, over, handles, labels):
    """The key in the room over the panels, from the left edge of one of them."""
    fig.canvas.draw()
    fig.set_layout_engine('none')    # the panels stay where the layout put them
    fig.legend(handles, labels, loc='upper left', bbox_to_anchor=(over.get_position().x0, 1 - 0.5 / HEIGHT_MM), ncol=len(labels), handlelength=2.4, columnspacing=1.4, borderpad=0, borderaxespad=0)


def one_foot(out):
    """At every peak rise at the rule's alarm rate, at every alarm rate at RISE, and at RISE by the region of the sole and by the width of the
    lesion's warmth, against the best rule of each row."""
    rises, rates = LOCATED['by_rise'], LOCATED['by_alarm_rate']
    at, levels = np.array([float(rise) for rise in rises]), np.array([float(rate) for rate in rates])
    by_rise, by_rate = ([record['one_foot']['all'] for record in by.values()] for by in (rises, rates))
    differences = difference_range([*by_rise, *by_rate])
    fig, (rise_axes, rate_axes), row_axes = three_panels()
    forms = [([record['located'][rule] for record in rises.values()], dict(color=OTHER, lw=0.6, zorder=1)) for rule in RULES['one_foot']]
    both_feet = [record['two_foot']['all']['best'] for record in rises.values()]
    rule, model = comparison_panels(rise_axes, at, curves(by_rise), '(a) By peak rise', 'Peak rise (\N{DEGREE SIGN}C)', [f'{rise:g}' for rise in at], differences,
                                    RISE, 'main\ncomparison', [*forms, (both_feet, dict(color=RULE, lw=1.0, ls=':', zorder=2))])
    comparison_panels(rate_axes, levels, curves(by_rate), '(b) By alarm rate', 'Alarm rate (%)', [f'{100 * rate:.0f}' for rate in levels], differences, ALARM_RATE, 'rule\u2019s rate')
    rise_axes[0].set_ylabel('Located sensitivity (%)')
    rise_axes[1].set_ylabel('Difference (points)')

    groups = {'all': 'All'} | REGIONS | {width: width[0].upper() + width[1:] for width in WIDTHS_CM}
    y = np.array([9.8, *np.arange(8.4, 4.0, -1), *np.arange(3.0, -0.5, -1)])    # all, the regions and the widths set apart
    comparison_rows(*row_axes, y, [rises[f'{RISE:g}']['one_foot'][group] for group in groups], 'best in the row')
    row_axes[0].set_title('(c) By place and width', loc='left', fontweight='bold')
    row_axes[0].set(xlim=(0, 1), xlabel='Located sensitivity (%)')
    row_axes[1].set(xlim=(-0.15, 0.65), xticks=[0, 0.2, 0.4, 0.6], xlabel='Difference (points)')
    for ax in row_axes:
        ax.set(ylim=(-0.6, 10.4))
        for between in (9.1, 3.7):
            ax.axhline(between, color=OTHER, lw=0.5)
    row_axes[0].set_yticks(y, groups.values())
    row_axes[1].set_yticks(y, [''] * len(y))
    fig.align_ylabels()
    lines = [rise_axes[0].lines[0], rule, rise_axes[0].lines[len(forms)], model]
    key(fig, rise_axes[0], lines, ['each one-foot rule', 'best one-foot rule', 'best form of the rule, with both feet', 'model'])
    save(fig, out, 'fig3_one_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    one_foot(parser.parse_args().out)
