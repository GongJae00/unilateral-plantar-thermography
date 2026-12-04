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
from figures.style import (MODEL, MODEL_MARK, OTHER, OTHER_READING, RULE, RULE_MARK, UNDER_KEY, comparison_panels, curves, difference_range,
                           difference_rows, guide, key, line_name, percent, save, three_panels)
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
    rule, _, with_both, form, *_ = comparison_panels(rise_axes, at, by_rise, by_rise, '(a) By peak rise', 'Peak rise (\N{DEGREE SIGN}C)', [f'{rise:g}' for rise in at],
                                                         differences, [(both_feet, dict(color=RULE, **OTHER_READING)), *forms])
    comparison_panels(rate_axes, levels, by_rate, by_rate, '(b) By alarm rate', 'Alarm rate (%)', [f'{100 * rate:.0f}' for rate in levels], differences)
    guide(rise_axes, RISE, 'main comparison', UNDER_KEY)
    guide(rate_axes, ALARM_RATE, 'rule’s rate')
    key(rise_axes[0], [with_both, rule, form], ['best rule, both feet', 'best one-foot rule', 'one-foot rules'])
    line_name(rise_axes[0], RISE, rises[f'{RISE:g}']['one_foot']['all']['method'], 'model', MODEL, offset=(-5, 1), ha='right')
    for name, whose, color in (('model', 'method', MODEL), ('best rule', 'best', RULE)):
        line_name(rate_axes[0], levels[-2], curves(by_rate)[whose][-2], name, color)
    rise_axes[0].set_ylabel('Located sensitivity (%)')
    rise_axes[1].set_ylabel('Difference (points)')

    groups = {'all': 'All'} | REGIONS | {width: width[0].upper() + width[1:] for width in WIDTHS_CM}
    y = np.array([9.8, *np.arange(8.4, 4.0, -1), *np.arange(3.0, -0.5, -1)])    # all, the regions and the widths set apart
    leads = [rises[f'{RISE:g}']['one_foot'][group] for group in groups]
    sensitivity, difference = row_axes
    for text, whose, mark in (('best rule', 'best', RULE_MARK), ('model', 'method', MODEL_MARK)):
        values = curves(leads)[whose]
        sensitivity.plot(values, y, **mark)
        line_name(sensitivity, values[0], y[0], text, mark['color'])
    difference_rows(difference, y, leads)
    sensitivity.set_title('(c) By place and width', loc='left', fontweight='bold')
    sensitivity.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Located sensitivity (%)')
    difference.set(xlim=(-0.15, 0.65), xticks=[0, 0.2, 0.4, 0.6], xlabel='Difference (points)')
    percent(sensitivity.xaxis, difference.xaxis)
    for ax in row_axes:
        ax.set(ylim=(-0.6, 10.7))
        for between in (9.1, 3.7):
            ax.axhline(between, color=OTHER, lw=0.5)
    sensitivity.set_yticks(y, groups.values())
    difference.set_yticks(y, [''] * len(y))
    fig.align_ylabels()
    save(fig, out, 'fig3_one_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    one_foot(parser.parse_args().out)
