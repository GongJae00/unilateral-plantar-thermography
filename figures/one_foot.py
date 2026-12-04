"""Figure 5: the pre-ulcerative lesions that the model and the best rule locate with one foot and with both, against the share of lesion-free
people alarmed, by the lesion's region of the sole and by its width. The first panel's curves are read from the reported run's tables
(comparison/criteria.py), the others from results/located.json.

    uv run python -m figures.one_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from comparison.located import RESULTS, RULES_AT_A_RATE
from data.inaoe import REPORTED
from figures.style import MARKS, READS, SIDES, TEXT_MM, axes_at, canvas, key, letter_at, percent, save, with_ends
from lesions.build import RISE

REGIONS = dict(hallux='Hallux', lesser_toes='Lesser\ntoes', heads='Metatarsal\nheads', midfoot='Midfoot', heel='Heel')
WIDTHS = {'under 2 cm': '< 2', '2 to 3 cm': '2–3', '3 to 4 cm': '3–4', 'over 4 cm': '> 4'}
TOP_MM, PANEL_MM = 5, 37
BESIDE = dict(one_foot=-0.013, two_foot=0.013)      # of the main comparison's alarm rate, so that its intervals stand apart
PLACES_MM = (12.5, 45.5), (63, 68), (136, 37.5)      # the left edge and the width of each panel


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
            with_ends(ax, [C.ALARM_RATE + BESIDE[reading]], [lead[side]], [lead[f'{side}_ends']], zorder=3, **SIDES[side] | style)
    ax.axvline(C.ALARM_RATE, color='#8c8c8c', lw=0.8, ls=(0, (1, 1.5)), zorder=0)
    ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Alarm rate (%)', ylabel='Lesions located (%)')
    percent(ax.xaxis)


def groups_panel(ax, located, groups):
    """The located share of the lesions of every group."""
    for k, (side, reading) in enumerate((side, reading) for side in SIDES for reading in READS):
        leads = [located['by_rise'][f'{RISE:g}'][reading][group] for group in groups]
        with_ends(ax, np.arange(len(groups)) + 0.17 * (k - 1.5), [lead[side] for lead in leads], [lead[f'{side}_ends'] for lead in leads], **SIDES[side] | READS[reading] | dict(ls='none'))
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_xticks(range(len(groups)), groups.values())
    ax.tick_params(axis='x', length=0)


def one_foot(out):
    located, fig = json.loads(RESULTS.read_text()), canvas(TEXT_MM, TOP_MM + PANEL_MM + 8.5)
    curves, regions, widths = (axes_at(fig, left, TOP_MM, width, PANEL_MM) for left, width in PLACES_MM)
    curves_panel(curves, located)
    groups_panel(regions, located, REGIONS)
    groups_panel(widths, located, WIDTHS)
    widths.set_xlabel('Width (cm)')
    key(regions, MARKS, loc='upper center', ncols=2, columnspacing=1.5)
    for ax, (left, _), letter in zip((curves, regions, widths), PLACES_MM, 'abc'):
        ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6))
        percent(ax.yaxis)
        letter_at(fig, 0 if ax is curves else left, TOP_MM - 1.5, letter)
        if ax is not curves:
            ax.set_yticklabels([])
    save(fig, out, 'fig5_one_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    one_foot(parser.parse_args().out)
