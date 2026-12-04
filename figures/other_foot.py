"""Figure 6: what the other foot adds where it is imaged, and for which conditions. The model with both feet against the best form of the
2.2 degC rule by the lesion's peak rise and by how warm the other foot is at the mirrored site, and both readings of the model at RISE by
the condition the lesion is drawn after, beside the share of feet on which each alarms anywhere. The model was trained on the first condition alone.
From results/located.json, results/altered_feet.json and results/conditions.json.

    uv run python -m figures.other_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.legend_handler import HandlerTuple

from comparison import altered_feet, conditions, located
from comparison.criteria import RULES
from detectors.rules import RULE_DEGC
from figures.leads import HEIGHT_MM, comparison_panels, curves, difference_range, key, three_panels
from figures.lesions import NAMES
from figures.style import FEET, MODEL, OTHER, RULE, comparison_rows, save
from lesions.build import RISE

GUIDELINE = '0.25'     # the six-site rule as the guideline reads it, between the other forms' gray and the best form
ONE_FOOT = dict(color=MODEL, lw=1.0, ls=':', zorder=2)


def other_foot(out):
    rises, warm, record = (json.loads(module.RESULTS.read_text()) for module in (located, altered_feet, conditions))
    rises, warm, at_rise = rises['by_rise'], warm['mirrored warmth'], f'{RISE:g}'
    at, shares = np.array([float(rise) for rise in rises]), np.array([float(share) for share in warm])
    by_rise, by_share = [record['two_foot']['all'] for record in rises.values()], [record['two_foot'] for record in warm.values()]
    differences = difference_range([*by_rise, *by_share])
    fig, (rise_axes, share_axes), row_axes = three_panels()
    forms = [([record['located'][rule] for record in rises.values()], dict(color=OTHER, lw=0.6, zorder=1)) for rule in RULES['two_foot'] if rule != 'literal']
    guideline = [record['located']['literal'] for record in rises.values()]
    rule, model = comparison_panels(rise_axes, at, curves(by_rise), '(a) By peak rise', 'Peak rise (\N{DEGREE SIGN}C)', [f'{rise:g}' for rise in at], differences, RISE, 'main\ncomparison',
                                    [*forms, (guideline, dict(color=GUIDELINE, marker='^', mfc='white', ms=3, lw=0.8, zorder=2)),
                                     ([record['one_foot']['all']['method'] for record in rises.values()], ONE_FOOT)])
    comparison_panels(share_axes, shares, curves(by_share), '(b) By the other foot\u2019s warmth', 'Share of the lesion\u2019s rise (%)', [f'{100 * share:.0f}' for share in shares], differences,
                      others=[([record['one_foot']['method'] for record in warm.values()], ONE_FOOT)])
    share_axes[1].set_xlim(-0.08, 1.08)
    share_axes[0].set_xlim(-0.08, 1.08)
    rise_axes[0].set_ylabel('Located sensitivity (%)')
    rise_axes[1].set_ylabel('Difference (points)')

    rows = [(condition, reading) for condition in NAMES for reading in FEET]
    y = np.array([2.6 * (len(NAMES) - k // 2) - k % 2 for k in range(len(rows))])      # the two readings of a condition stand together
    of = lambda readout: [record[readout][condition][at_rise][reading] for condition, reading in rows]
    sensitivity, difference = row_axes
    comparison_rows(sensitivity, difference, y, of('by_condition'), 'best rule')
    on_foot = [sensitivity.plot([lead[whose] for lead in of('on_the_foot')], y, '|', color=color, ms=6, mew=0.9)[0] for whose, color in (('best', RULE), ('method', MODEL))]
    sensitivity.set_title('(c) By condition', loc='left', fontweight='bold')
    sensitivity.set(xlim=(0, 1), xlabel='Located sensitivity (%)')
    low, high = difference_range(of('by_condition'))
    difference.set(xlim=(low - 0.02, high), xticks=np.arange(np.ceil(low / 0.2), high / 0.2 + 0.01) * 0.2, xlabel='Difference (points)')
    for ax in row_axes:
        ax.set(ylim=(y.min() - 0.7, y.max() + 0.7))
        for k in range(1, len(NAMES)):
            ax.axhline(2.6 * k + 0.8, color=OTHER, lw=0.5)
    sensitivity.set_yticks(y, [FEET[reading].lower() for _, reading in rows])
    difference.set_yticks(y, [''] * len(y))
    for condition, middle in zip(NAMES, y[::2] - 0.5):
        sensitivity.annotate(NAMES[condition], (0, middle), xycoords=sensitivity.get_yaxis_transform(), xytext=(-38, 0), textcoords='offset points', ha='right', va='center', linespacing=1.05)
    fig.align_ylabels()
    lines = rise_axes[0].lines
    key(fig, rise_axes[0], [lines[0], lines[len(forms)], rule, lines[len(forms) + 1], model], ['each form', f'six-site rule at {RULE_DEGC} \N{DEGREE SIGN}C', 'best form of the rule', 'model, one foot', 'model, both feet'])
    fig.legend([tuple(on_foot)], ['alarm anywhere on the foot'], handler_map={tuple: HandlerTuple(ndivide=None, pad=1.5)}, loc='upper right', bbox_to_anchor=(difference.get_position().x1, 1 - 4.3 / HEIGHT_MM),
               handlelength=1.0, handletextpad=0.4, borderpad=0, borderaxespad=0)
    save(fig, out, 'fig6_other_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    other_foot(parser.parse_args().out)
