"""Figure 6: what the other foot adds where it is imaged, and for which conditions. The model with both feet beside the model with one and the
forms of the 2.2 degC rule, by the lesion's peak rise and by how warm the other foot is at the mirrored site, and both readings of the model
at RISE by the condition the lesion is drawn after, beside the share of feet on which each alarms anywhere. The model was trained on the first
condition alone. Every difference is the model with both feet minus the model with one. From results/located.json,
results/mirrored_warmth.json and results/conditions.json.

    uv run python -m figures.other_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.legend_handler import HandlerTuple

from comparison import conditions, located, mirrored_warmth
from comparison.criteria import RULES
from detectors.rules import RULE_DEGC
from figures.style import (FEET, MODEL, MODEL_MARK, NAMES, OTHER, OTHER_READING, RULE, RULE_MARK, UNDER_KEY, comparison_panels, difference_range,
                           difference_rows, guide, key, line_name, percent, save, three_panels)
from lesions.build import RISE

GUIDELINE = dict(color='0.25', marker='^', mfc='white', ms=3, lw=0.8, zorder=2)     # the six-site rule as the guideline reads it, between the other forms' gray and the best form
MARKS = dict(by_condition=dict(best=RULE_MARK, method=MODEL_MARK), on_the_foot=dict(best=RULE_MARK | dict(color='#b3c8e0', mfc='#b3c8e0', zorder=1), method=MODEL_MARK | dict(color=OTHER, zorder=1)))


def other_foot(out):
    rises, warm, record = (json.loads(module.RESULTS.read_text()) for module in (located, mirrored_warmth, conditions))
    rises, at_rise = rises['by_rise'], f'{RISE:g}'
    at, shares = np.array([float(rise) for rise in rises]), np.array([float(share) for share in warm])
    added = [[of['second_foot'] for of in by.values()] for by in (rises, warm)]
    differences = difference_range(sum(added, []))
    fig, (rise_axes, share_axes), (sensitivity, difference) = three_panels()
    one_foot = dict(color=MODEL, **OTHER_READING)
    forms = [([of['located'][rule] for of in rises.values()], GUIDELINE if rule == 'literal' else dict(color=OTHER, lw=0.6, zorder=1))
             for rule in sorted(RULES['two_foot'], key=lambda rule: rule != 'literal')]
    best, both, one, guideline, form, *_ = comparison_panels(rise_axes, at, [of['two_foot']['all'] for of in rises.values()], added[0], '(a) By peak rise', 'Peak rise (\N{DEGREE SIGN}C)',
                                               [f'{rise:g}' for rise in at], differences, [([of['one_foot']['all']['method'] for of in rises.values()], one_foot), *forms])
    comparison_panels(share_axes, shares, [of['two_foot'] for of in warm.values()], added[1], '(b) By the other foot’s warmth', 'Share of the lesion’s rise (%)',
                      [f'{100 * share:.0f}' for share in shares], differences, [([of['one_foot']['method'] for of in warm.values()], one_foot)])
    for ax in share_axes:
        ax.set_xlim(-0.08, 1.08)
    guide(rise_axes, RISE, 'main comparison', UNDER_KEY)
    key(rise_axes[0], [both, one, best, form], ['model, both feet', 'model, one foot', 'best rule', 'each form'])
    line_name(rise_axes[0], at[-1], guideline.get_ydata()[-2], f'six sites at {RULE_DEGC} \N{DEGREE SIGN}C', guideline.get_color(), (2, -8), 'right', 'top')
    for of, name, color, (x, offset, ha) in (('two_foot', 'both feet', MODEL, (0, (6, 2), 'left')), ('one_foot', 'one foot', MODEL, (-1, (0, 3), 'right'))):
        line_name(share_axes[0], shares[x], [record[of]['method'] for record in warm.values()][x], name, color, offset, ha)
    line_name(share_axes[0], shares[0], [record['two_foot']['best'] for record in warm.values()][0], 'best rule', RULE, (6, 2), 'left')
    rise_axes[0].set_ylabel('Located sensitivity (%)')
    rise_axes[1].set_ylabel('Gain (points)')

    first = 3.4 * np.arange(len(NAMES))[::-1]      # three lines per condition: its name, one foot, both feet
    for readout, marks in MARKS.items():
        for whose, mark in marks.items():
            for reading, line in zip(FEET, (1, 0)):
                sensitivity.plot([record[readout][condition][at_rise][reading][whose] for condition in NAMES], first + line, **mark)
    difference_rows(difference, first + 0.5, [record['by_condition'][condition][at_rise]['second_foot'] for condition in NAMES])
    (rule, model), anywhere = ([sensitivity.plot([], [], **mark)[0] for mark in marks.values()] for marks in MARKS.values())
    sensitivity.legend([rule, model, (rule, model), tuple(anywhere)], ['best rule', 'model', 'located', 'alarm anywhere'], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.6)},
                       loc='upper left', ncol=2, handlelength=1.5, handletextpad=0.5, columnspacing=1.0, labelspacing=0.3, borderpad=0, borderaxespad=0.4)
    sensitivity.set_title('(c) By condition', loc='left', fontweight='bold')
    sensitivity.set(xlim=(0, 1), xlabel='Lesions (%)')
    difference.set(xlabel='Gain (points)')
    percent(sensitivity.xaxis, difference.xaxis)
    for ax in (sensitivity, difference):
        ax.set(ylim=(-0.8, 3.4 * len(NAMES) + 1.5))
        for above in first + 2.65:
            ax.axhline(above, color=OTHER, lw=0.5)
    sensitivity.set_yticks(np.concatenate([first + 1, first]), np.repeat([name.lower() for name in FEET.values()], len(NAMES)))
    difference.set_yticks(first + 0.5, [''] * len(NAMES))
    for name, line in zip(NAMES.values(), first + 2):
        sensitivity.annotate(name, (0, line), xytext=(4, 0), textcoords='offset points', va='center')
    fig.align_ylabels()
    save(fig, out, 'fig6_other_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    other_foot(parser.parse_args().out)
