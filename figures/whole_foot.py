"""Figure 7: the lesions of every condition that the model and the best rule locate with one foot and with both, a lesion-free foot and another person's
Charcot foot with the same mean temperature (typical_pair), and what the model finds with one foot as the whole foot's alarm is given more of its
alarms. From results/conditions.json and the reported run's lesions.

    uv run python -m figures.whole_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison import conditions, criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, planted_thermogram
from figures.feet import close_to_foot, pixel_grid, thermogram
from figures.internals import STYLES
from figures.style import FEET, NAMES, READS, SIDES, TEXT_MM, axes_at, canvas, color_bar, key, letter_at, percent, save, text_at, tile_at
from layer.cells import trimmed_outline
from lesions.build import RISE, WHOLE_FOOT_CONDITIONS, stored_cells

SHOWN_C = 3.0      # the Charcot feet's peak rise
PAIR = (('DM055_F', 'L'), ('DM098_M', 'L'))      # of the pairs of typical_pair, one whose outlines show every toe
TOP_MM, PANEL_MM = 4.5, 42
LEFT_MM = dict(conditions=(37, 38), pair=(81, 16), shared=(137, 34))      # the left edge and the width of a panel, or of a foot of the pair


def foot_means(reads):
    return np.array([(cells['temp'][0] * cells['mask'][0]).sum() / cells['mask'][0].sum() for cells in (stored_cells(BUILD, foot, reads=[row]) for foot, row in zip(reads.foot, reads.cache_row))])


def typical_pair(free, charcot):
    """PAIR, two people's feet whose means lie within 0.05 °C: a lesion-free foot within 0.5 °C of what its pattern leads one to expect, and a
    Charcot foot whose rise above its own pattern lies within 0.2 °C of the median."""
    lesion_free, warm = (reads[(reads.unit == unit) & (reads.side == side)].iloc[0] for reads, (unit, side) in zip((free, charcot), PAIR))
    assert abs(lesion_free['mean'] - warm['mean']) < 0.05 and abs(lesion_free.one_foot_whole_c) < 0.5 and abs(warm.one_foot_whole_c - charcot.one_foot_whole_c.median()) < 0.2
    return lesion_free, warm


def conditions_panel(fig):
    """The located share of every condition's lesions at RISE, the model's and the best rule's with one foot and with both."""
    record, (left, width) = json.loads(conditions.RESULTS.read_text())['by_condition'], LEFT_MM['conditions']
    ax = axes_at(fig, left, TOP_MM, width, PANEL_MM)
    point = dict(ls='none', ms=2.7)
    for k, (side, reading) in enumerate((side, reading) for side in SIDES for reading in READS):
        leads = [record[condition][f'{RISE:g}'][reading] for condition in NAMES]
        shares, ends = np.array([lead[side] for lead in leads]), np.transpose([lead[f'{side}_ends'] for lead in leads])
        ax.errorbar(shares, np.arange(len(NAMES)) + 0.21 * (k - 1.5), xerr=[shares - ends[0], ends[1] - shares], elinewidth=0.6, capthick=0.6, capsize=1, **SIDES[side] | READS[reading] | point)
    key(ax, {f'{name}, {FEET[reading].lower()}': look | style | point for name, look in zip(('Model', 'Rule'), SIDES.values()) for reading, style in READS.items()}, loc='lower right', bbox_to_anchor=(1, 0.06), handlelength=1)
    ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Lesions located (%)', ylim=(len(NAMES) - 0.5, -0.5))
    ax.set_yticks(range(len(NAMES)), NAMES.values())
    ax.tick_params(axis='y', length=0)
    percent(ax.xaxis)


def pair_tiles(fig, pair):
    """The two feet, with the rise of each above the mean that its pattern leads one to expect."""
    images, (left, width) = [], LEFT_MM['pair']
    for read, name in zip(pair, ('Lesion-free', 'Charcot')):
        if name == 'Lesion-free':
            temp, _ = load_foot(read.unit, read.side)
            outline = trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)
        else:
            temp, _, outline, _ = planted_thermogram(read)
        images.append((name, read, temp, outline))
    low, high = np.percentile(np.concatenate([temp[outline] for *_, temp, outline in images]), [0.5, 99.5])
    for k, (name, read, temp, outline) in enumerate(images):
        ax, (points, extent) = tile_at(fig, left + k * (width + 0.3), TOP_MM, width, PANEL_MM - 5), pixel_grid(temp.shape)
        shown, foot = thermogram(ax, temp, outline, points, extent, low - 0.15 * (high - low), high)
        close_to_foot(ax, foot, extent)
        text_at(fig, left + k * (width + 0.3) + width / 2, TOP_MM - 1.4, name, ha='center')
        text_at(fig, left + k * (width + 0.3) + width / 2, TOP_MM + PANEL_MM - 1.2, f'{read.one_foot_whole_c:+.1f} °C'.replace('-', '\N{MINUS SIGN}'), ha='center')
    color_bar(fig, shown, left + 2 * width + 1.5, TOP_MM, PANEL_MM - 5, [30, 32], '°C')


def shared_panel(fig, used):
    """With one foot, the lesions located and the feet alarmed on as the whole foot's alarm takes none to all of the people alarmed, and where the model's has `used`."""
    record, (left, width) = json.loads(conditions.RESULTS.read_text())['alarms_shared'], LEFT_MM['shared']
    ax, given = axes_at(fig, left, TOP_MM, width, PANEL_MM), [split['given'] for split in record]
    lines = {'Pre-ulcerative': ('pre_ulcer', [split['located'] for split in record])} | {NAMES[condition]: (condition, [split['alarmed'][condition] for split in record]) for condition in WHOLE_FOOT_CONDITIONS}
    for condition, values in lines.values():
        ax.plot(given, values, color='black', markevery=[np.abs(np.array(given) - at).argmin() for at in (0.2, 0.4, 0.6, 0.8)], **STYLES[condition])
    ax.axvline(given[used], color='#808080', lw=0.6)
    ax.text(0.13, 0.575, 'Located')
    ax.text(0.3, 0.17, 'Alarmed')
    ax.set(xlim=(0, 1), xticks=np.linspace(0, 1, 6), xlabel='Alarms for the whole foot (%)', ylim=(0, 1), yticks=np.linspace(0, 1, 6), ylabel='Located or alarmed (%)')
    key(ax, {name: dict(color='black') | STYLES[condition] for name, (condition, _) in lines.items()}, loc='upper right')
    percent(ax.xaxis, ax.yaxis)


def whole_foot(out):
    table = C.tables(BUILD)
    table = table[table.dataset == 'INAOE']
    free_units, free, charcot = C.free_units(table), table[table.read == 'free'].reset_index(drop=True), C.lesion_reads(table, SHOWN_C, condition='charcot')
    charcot = charcot.sort_values('weight', ascending=False, kind='stable').drop_duplicates('foot').reset_index(drop=True)      # the site where most Charcot feet are affected
    free, charcot = (reads.assign(mean=foot_means(reads)) for reads in (free, charcot))
    fig = canvas(TEXT_MM, TOP_MM + PANEL_MM + 8)
    conditions_panel(fig)
    pair_tiles(fig, typical_pair(free, charcot))
    shared_panel(fig, (free_units.one_foot_whole_c >= C.detector_thresholds(free_units, 'one_foot')['one_foot_whole_c']).sum())
    for left, letter in ((0, 'a'), (LEFT_MM['pair'][0] - 5, 'b'), (LEFT_MM['shared'][0] - 11, 'c')):
        letter_at(fig, left, TOP_MM - 1.4, letter)
    save(fig, out, 'fig7_whole_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    whole_foot(parser.parse_args().out)
