"""Figure 3: with one foot, the model's located sensitivity and its difference from the best one-foot rule, by the lesion's peak rise, by
the alarm rate, and by the lesion's place and width, from results/located.json.

    uv run python -m figures.one_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison.criteria import ALARM_RATE, RULES
from comparison.located import RESULTS, WIDTHS_CM
from figures.style import OTHER, RULE, comparison_panels, comparison_rows, difference_range, key, save, three_panels
from lesions.build import RISE

LOCATED = json.loads(RESULTS.read_text())
REGIONS = dict(hallux='Hallux', lesser_toes='Lesser toes', heads='Metatarsal heads', midfoot='Midfoot', heel='Heel')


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
    rule, model = comparison_panels(rise_axes, at, by_rise, '(a) By peak rise', 'Peak rise (\N{DEGREE SIGN}C)', [f'{rise:g}' for rise in at], differences,
                                    RISE, 'main\ncomparison', [*forms, (both_feet, dict(color=RULE, lw=1.0, ls=':', zorder=2))])
    comparison_panels(rate_axes, levels, by_rate, '(b) By alarm rate', 'Alarm rate (%)', [f'{100 * rate:.0f}' for rate in levels], differences, ALARM_RATE, 'rule\u2019s rate')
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
