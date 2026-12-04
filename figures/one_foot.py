"""Figure 4: the pre-ulcerative lesions that the model and the best rule locate with one foot and with both, against the share of lesion-free
people alarmed and against the lesion's peak rise, and with one foot by the lesion's region and width. The first panel's curves are read from the
reported run's tables (comparison/criteria.py), the others from results/located.json.

    uv run python -m figures.one_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from comparison.located import RESULTS, RULES_AT_A_RATE
from data.inaoe import REPORTED
from figures.style import FEET, READS, SIDES, TEXT_MM, axes_at, canvas, key, letter_at, percent, save, with_ends
from lesions.build import RISE

GROUPS = dict(Region=dict(hallux='Hallux', lesser_toes='Lesser toes', heads='Metatarsal heads', midfoot='Midfoot', heel='Heel'),
              Width={'under 2 cm': 'Under 2 cm', '2 to 3 cm': '2–3 cm', '3 to 4 cm': '3–4 cm', 'over 4 cm': 'Over 4 cm'})
HEIGHT_MM, TOP_MM, PANEL_MM = 54, 4.5, 40
PLACES_MM = (12, 42), (67, 42), (136, 35)      # the left edge and the width of each panel
APART = dict(one_foot=-1, two_foot=1)         # how the points of the two readings are set apart along an axis


def curves_panel(ax, located):
    """The located share at every number of lesion-free people alarmed, the best rule chosen at each, and the main comparison's with its interval."""
    table = C.tables(REPORTED / 'test')
    free, lesions = C.free_units(table), C.lesion_reads(table)
    for reading, style in READS.items():
        lead = located['by_rise'][f'{RISE:g}'][reading]['all']
        for side, detectors in (('method', [reading]), ('best', RULES_AT_A_RATE[reading])):
            points = []
            for people in range(len(free) + 1):
                at_rate = [C.detector_thresholds(free, detector, people / len(free)) for detector in detectors]
                share, alarmed = max((C.located_share(C.located(lesions, thresholds), lesions), C.fires(free, thresholds).mean()) for thresholds in at_rate)
                points.append((alarmed, share))
            ax.plot(*np.transpose(points), color=SIDES[side]['color'], ls=style['ls'])
            with_ends(ax, [C.ALARM_RATE + 0.012 * APART[reading]], [lead[side]], [lead[f'{side}_ends']], zorder=3, **SIDES[side] | style)
    ax.text(0.72, 0.87, 'Model', color=SIDES['method']['color'])
    ax.text(0.72, 0.3, 'Best rule')
    ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Alarm rate (%)')
    percent(ax.xaxis)


def rises_panel(ax, located):
    rises = [float(rise) for rise in located['by_rise']]
    for side, look in SIDES.items():
        for reading, style in READS.items():
            leads = [of[reading]['all'] for of in located['by_rise'].values()]
            with_ends(ax, np.array(rises) + 0.04 * APART[reading], [lead[side] for lead in leads], [lead[f'{side}_ends'] for lead in leads], **look | style)
    key(ax, {FEET[reading]: dict(color='black', marker='s') | style for reading, style in READS.items()}, loc='upper left')
    ax.set(xlim=(0.8, 4.2), xticks=range(1, 5), xlabel='Peak rise (°C)')


def groups_panel(ax, located):
    """The located share of the lesions of every region and width, from the top down."""
    of, names = located['by_rise'][f'{RISE:g}']['one_foot'], []
    for group, members in GROUPS.items():
        for row, member in enumerate(members, len(names) + 1):
            for side, shift in (('method', -0.14), ('best', 0.14)):
                share, (low, high) = of[member][side], of[member][f'{side}_ends']
                ax.errorbar(share, row + shift, xerr=[[share - low], [high - share]], elinewidth=0.6, capthick=0.6, **SIDES[side])
        names += [group, *members.values()]
    ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Lesions located (%)', ylim=(len(names) - 0.4, -0.6))
    ax.set_yticks(range(len(names)), names)
    for label in ax.get_yticklabels():
        label.set_fontstyle('italic' if label.get_text() in GROUPS else 'normal')
    ax.tick_params(axis='y', length=0)
    percent(ax.xaxis)


def one_foot(out):
    located, fig = json.loads(RESULTS.read_text()), canvas(TEXT_MM, HEIGHT_MM)
    for (left, width), letter, panel in zip(PLACES_MM, 'abc', (curves_panel, rises_panel, groups_panel)):
        ax = axes_at(fig, left, TOP_MM, width, PANEL_MM)
        panel(ax, located)
        letter_at(fig, left - dict(a=12, b=12, c=25)[letter], TOP_MM - 1.5, letter)
        if letter != 'c':
            ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6), ylabel='Lesions located (%)' if letter == 'a' else None)
            percent(ax.yaxis)
    save(fig, out, 'fig4_one_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    one_foot(parser.parse_args().out)
