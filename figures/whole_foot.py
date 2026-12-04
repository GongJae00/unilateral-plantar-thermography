"""Figure 7: what the other foot adds, and how one foot shows that it is warm as a whole. The located share of every condition with one foot and with both,
a lesion-free foot and another person's Charcot foot with the same mean temperature (typical_pair), and the share of the Charcot feet on which each
reading of the whole foot alarms by itself. From results/conditions.json and the reported run's lesions.

    uv run python -m figures.whole_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison import conditions, criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, image_map
from figures.style import INK, MODEL, NAMES, RULE, SLATE, TEXT_MM, axes_at, band, below, canvas, color_bar, named, percent, save, text_at
from layer.cells import trimmed_outline
from lesions.build import RISE, stored_cells

SHOWN_C = 3.0      # the Charcot feet's peak rise
PAIR = (('DM055_F', 'L'), ('DM098_M', 'L'))      # of the pairs of typical_pair, one whose outlines show every toe
HEIGHT_MM, TOP_MM, PANEL_MM, FOOT_MM = 58, 7, 40, 18.5
READINGS_OF_THE_WHOLE = (('two_foot', 'method', 'other foot', INK, dict(marker='v', ls=':')), ('one_foot', 'method', 'own pattern', '#6f4a8e', dict(marker='o', ls='-')),
                         ('one_foot', 'best', 'six sites', SLATE, dict(marker='s', ls='--', mfc='white')))


def foot_means(reads):
    return np.array([(cells['temp'][0] * cells['mask'][0]).sum() / cells['mask'][0].sum() for cells in (stored_cells(BUILD, foot, reads=[row]) for foot, row in zip(reads.foot, reads.cache_row))])


def typical_pair(free, charcot):
    """PAIR, two people's feet whose means lie within 0.05 °C: a lesion-free foot within 0.5 °C of what its pattern leads one to expect, and a
    Charcot foot whose rise above its own pattern lies within 0.2 °C of the median."""
    lesion_free, warm = (reads[(reads.unit == unit) & (reads.side == side)].iloc[0] for reads, (unit, side) in zip((free, charcot), PAIR))
    assert abs(lesion_free['mean'] - warm['mean']) < 0.05 and abs(lesion_free.one_foot_whole_c) < 0.5 and abs(warm.one_foot_whole_c - charcot.one_foot_whole_c.median()) < 0.2
    return lesion_free, warm


def pair_panels(fig, pair, left):
    images = []
    for read, name in zip(pair, ('Lesion-free', 'Charcot')):
        if name == 'Lesion-free':
            temp, _ = load_foot(read.unit, read.side)
            outline = trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)
        else:
            temp, _, outline, _ = planted_thermogram(read)
        images.append((name, read, temp, outline))
    low, high = np.percentile(np.concatenate([temp[outline] for *_, temp, outline in images]), [1, 99.5])
    for k, (name, read, temp, outline) in enumerate(images):
        ax = axes_at(fig, left + k * FOOT_MM, TOP_MM + 4, FOOT_MM - 1, PANEL_MM - 4, frame=False)
        shown = image_map(ax, temp, outline, cmap='inferno', vmin=low, vmax=high)
        (top, bottom), (first, last) = ((np.flatnonzero(outline.any(axis))[[0, -1]] + [-2, 3]) * PIXEL_CM for axis in (1, 0))
        ax.set(xlim=(first, last), ylim=(bottom, top))
        middle = left + (k + 0.5) * FOOT_MM - 0.5
        text_at(fig, middle, TOP_MM + 2.5, name, ha='center')
        below(fig, middle, TOP_MM + PANEL_MM, f'{read.one_foot_whole_c:+.1f} °C')
    below(fig, left + FOOT_MM - 0.5, TOP_MM + PANEL_MM + 4, 'above the expected mean')
    color_bar(fig, shown, left + 2 * FOOT_MM + 0.5, TOP_MM + 10, PANEL_MM - 16, [30, 32], '°C')


def alarms_panel(fig, left, width):
    """The share of 2 degC and other Charcot feet that each reading of the whole foot alarms on by itself."""
    record = json.loads(conditions.RESULTS.read_text())['whole_foot']['charcot']
    ax, at = axes_at(fig, left, TOP_MM, width, PANEL_MM), [float(rise) for rise in record]
    for reading, whose, name, color, line in READINGS_OF_THE_WHOLE:
        band(ax, at, [lead[reading][f'{whose}_ends'] for lead in record.values()], color)
        ax.plot(at, [lead[reading][whose] for lead in record.values()], label=name, color=color, lw=1.6, ms=4.4, **line)
    ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6), xticks=[1, 2, 3, 4], xlabel='Peak rise (°C)', ylabel='Feet alarmed on (%)')
    ax.legend(loc='lower right', handlelength=2.0, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.2, borderpad=0)
    percent(ax.yaxis)


def conditions_panel(fig, left, width):
    """The share of every condition at RISE that the model and, under it, the best rule locate, one foot and both joined by a line."""
    record = json.loads(conditions.RESULTS.read_text())['by_condition']
    ax, y = axes_at(fig, left, TOP_MM, width, PANEL_MM), np.arange(len(NAMES))[::-1]
    for whose, color, marker, offset in (('method', MODEL, 'o', 0.2), ('best', RULE, 's', -0.2)):
        one_foot, two_foot = (np.array([record[condition][f'{RISE:g}'][reading][whose] for condition in NAMES]) for reading in ('one_foot', 'two_foot'))
        ax.hlines(y + offset, one_foot, two_foot, color=color, lw=1.3)
        ax.plot(one_foot, y + offset, marker, color=color, ms=4.2)
        ax.plot(two_foot, y + offset, marker, mfc='white', mec=color, mew=1.2, ms=4.2)
        ax.text(two_foot[1] + 0.035, y[1] + offset, dict(method='model', best='rule')[whose], color=color, fontweight='bold', va='center')
        if whose == 'method':
            ax.text(one_foot[0] - 0.035, y[0] + offset, 'one foot', ha='right', va='center')
            ax.text(two_foot[0] + 0.035, y[0] + offset, 'both', va='center')
    ax.set(xlim=(0, 0.8), ylim=(-0.6, len(NAMES) - 0.4), xticks=np.linspace(0, 0.8, 5), xlabel='Lesions located (%)')
    ax.set_yticks(y, NAMES.values())
    ax.tick_params(axis='y', length=0)
    percent(ax.xaxis)


def whole_foot(out):
    table = C.tables(BUILD)
    table = table[table.dataset == 'INAOE']
    free, charcot = table[table.read == 'free'].reset_index(drop=True), C.lesion_reads(table, SHOWN_C, condition='charcot')
    charcot = charcot.sort_values('weight', ascending=False, kind='stable').drop_duplicates('foot').reset_index(drop=True)      # the site where most Charcot feet are affected
    free, charcot = (reads.assign(mean=foot_means(reads)) for reads in (free, charcot))
    fig = canvas(TEXT_MM, HEIGHT_MM)
    conditions_panel(fig, 40.5, 38)
    pair_panels(fig, typical_pair(free, charcot), 87)
    alarms_panel(fig, 146, 27)
    for left, letter, name in ((0.5, 'a', 'Conditions'), (87, 'b', 'Equally warm feet'), (135, 'c', 'Charcot feet')):
        named(fig, left, 3.5, letter, name)
    save(fig, out, 'fig7_whole_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    whole_foot(parser.parse_args().out)
