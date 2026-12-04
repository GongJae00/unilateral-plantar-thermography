"""Figures S1-S4, the two pages of supplemental material: the outlines of people drawn at random from each data set, what lesion-free feet look like on
the sole map and how they differ, planted lesions of every condition at every peak rise, and the model's channels by level. They need the reported
run and the data sets' thermograms, S4 also results/internals.json.

    uv run python -m figures.supplement [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.internals import LEVELS, RESULTS, block_outputs
from data.external import CAPTURES, read_outlines
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, OVER_MEAN, case_pixels, case_readings, operating_points, planted_thermogram, typical_case
from figures.feet import PIXEL_CM, cell_xy, close_to_foot, credit_circle, filled, image_map, mean_sole, outline_on_cells, smooth_map
from figures.framework import DEVIATION, SPREAD, lesion_channels
from figures.style import INK, MODEL, MODEL_LINE, NAMES, SLATE, TEXT_MM, axes_at, below, canvas, color_bar, named, percent, save, text_at, under
from layer.atlas import GRID
from layer.cells import inaoe_pairs, person_folds, trimmed_outline
from lesions.build import RISES, stored_cells

SEED = 20261204
SETS = dict(INAOE='INAOE', IAC='IAC-TecMed', CINVESTAV='CINVESTAV')
GROUPS = {'INAOE\nno diabetes': 'CG', 'INAOE\ndiabetes': 'DM', 'IAC-TecMed': 'IAC', 'CINVESTAV': 'CINVESTAV'}
PATTERNS, SHOWN_PATTERNS = 12, 4        # principal components of the curve and of the maps
STILL_COVERED = 0.9                     # a cell is compared where this share of the feet cover it


def row_name(fig, middle, name):
    text_at(fig, 0.3, middle, name, rotation=90, ha='left', va='center', multialignment='center', fontweight='bold', linespacing=1.05)


def outline_images(dataset, table, rng, count):
    """count people's images cut to the feet with the outline of each foot, of one capture a person."""
    if dataset == 'INAOE':
        for person in rng.choice(np.unique(inaoe_pairs()[0]['subject']), count, replace=False):
            feet = [load_foot(person, side)[0] for side in 'LR']
            feet[1] = feet[1][:, ::-1]      # load_foot mirrors the right foot
            yield [(temp, trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)) for temp in feet][::-1]
    else:
        people = table[(table.dataset == dataset) & (table.read == 'free')].groupby('person').name.min()
        for name in rng.choice(people, count, replace=False):
            yield CAPTURES[dataset][0](name)['temp'], list(read_outlines(dataset, name).values())


def outlines(out, table, columns=10):
    """Figure S1."""
    left, apart = 6, 1.6
    pitch = (TEXT_MM - left) / columns
    fig, rng = canvas(TEXT_MM, len(SETS) * (pitch + apart)), np.random.default_rng(SEED)
    for row, (dataset, name) in enumerate(SETS.items()):
        top = row * (pitch + apart)
        row_name(fig, top + pitch / 2, name)
        for column, drawn in enumerate(outline_images(dataset, table, rng, columns)):
            ax = axes_at(fig, left + column * pitch, top, pitch - 0.6, pitch - 0.6, frame=False)
            if dataset == 'INAOE':      # the set gives each foot as an image of its own
                height, widths = max(len(temp) for temp, _ in drawn), [temp.shape[1] for temp, _ in drawn]
                image, feet = np.zeros((height, sum(widths) + 8)), [np.zeros((height, sum(widths) + 8), bool) for _ in drawn]
                for (temp, outline), start, foot in zip(drawn, (0, widths[0] + 8), feet):
                    image[:len(temp), start:start + temp.shape[1]], foot[:len(temp), start:start + temp.shape[1]] = temp, outline
            else:
                image, feet = drawn
            both = np.logical_or.reduce(feet)
            (first, last), (near, far) = (np.flatnonzero(both.any(axis))[[0, -1]] for axis in (1, 0))
            half = max(last - first, far - near) * 0.54
            ax.set_facecolor('black')
            ax.set_axis_on()
            ax.set(xticks=[], yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            low, high = np.percentile(image[both], [1, 99.5])
            ax.imshow(image, cmap='inferno', vmin=low, vmax=high, interpolation='bicubic')
            for foot in feet:
                ax.contour(foot, levels=[0.5], colors='white', linewidths=0.8)
            ax.set(xlim=((near + far) / 2 - half, (near + far) / 2 + half), ylim=((first + last) / 2 + half, (first + last) / 2 - half))
    save(fig, out, 'figS1_outlines')


def lesion_free_maps(table):
    """{group: every person's feet (people, feet, cells) over the foot's mean, NaN off the foot} on the sole map."""
    pairs, _ = inaoe_pairs()
    relative = lambda temp, mask: np.where(mask, temp - np.where(mask, temp, 0).sum((-2, -1), keepdims=True) / mask.sum((-2, -1), keepdims=True), np.nan)
    maps = {}
    for group in GROUPS.values():
        if group in ('CG', 'DM'):
            of_group = pairs['group'] == group
            maps[group] = relative(pairs['temp'][of_group], pairs['mask'][of_group] > 0)
        else:
            free = table[(table.dataset == group) & (table.read == 'free')]
            first = free[free.name.isin(free.groupby('person').name.min())]
            cells = [stored_cells(BUILD, int(foot), group, reads=[row]) for foot, row in zip(first.foot, first.cache_row)]
            maps[group] = relative(np.concatenate([of['temp'] for of in cells]), np.concatenate([of['mask'] for of in cells]))
    return maps


def patterns(maps):
    """The principal components of the feet's maps over the cells that STILL_COVERED of them cover, each in °C per SD, and the share of the variance of each."""
    covered = np.isfinite(maps).mean(0) > STILL_COVERED
    values = maps[:, covered]
    values = np.where(np.isfinite(values), values, np.nanmean(values, 0)) - np.nanmean(values, 0)
    _, scale, components = np.linalg.svd(values, full_matrices=False)
    shown = np.full((PATTERNS, *covered.shape), np.nan)
    shown[:, covered] = components[:PATTERNS] * scale[:PATTERNS, None] / np.sqrt(len(values))
    return shown * np.where(np.nanmean(shown[:, :32], (1, 2)) < 0, -1, 1)[:, None, None], scale ** 2 / (scale ** 2).sum()


def on_the_sole(ax, values, cm, **style):
    """A map of the cells, filled, inside the mean sole's outline."""
    shown = ax.imshow(filled(values, np.isfinite(values)), extent=(0, GRID[1] * cm[1], GRID[0] * cm[0], 0), interpolation='bilinear', **style)
    shown.set_clip_path(mean_sole(ax, cm, fc='none', ec=INK, lw=0.9, clip_on=False))
    return shown


def atlas(out, table):
    """Figure S2."""
    maps, cm = lesion_free_maps(table), np.median(inaoe_pairs()[1], 0)
    height, top, pitch, right = 30, (5, 45), 19, 101
    width, fig = height * GRID[1] * cm[1] / (GRID[0] * cm[0]), canvas(TEXT_MM, 86)
    sole = lambda left, row: axes_at(fig, left, top[row], width, height, frame=False)
    for k, (name, group) in enumerate(GROUPS.items()):
        covered = np.isfinite(maps[group]).mean(0) > 0.5
        for row, (values, style) in enumerate(((np.nanmean(maps[group], 0), DEVIATION), (np.nanstd(maps[group], 0), SPREAD))):
            shown = on_the_sole(sole(3 + k * pitch, row), np.where(covered, values, np.nan), cm, **style)
            if k == len(GROUPS) - 1:
                color_bar(fig, shown, 3 + len(GROUPS) * pitch, top[row] + 6, 20, ([-3, 0, 3], [0, 0.9, 1.8])[row], '°C', extend=('both', 'max')[row])
        below(fig, 3 + k * pitch + width / 2, top[1] + height, name)
    components, shares = patterns(np.concatenate([maps['CG'], maps['DM']]))
    for k in range(SHOWN_PATTERNS):
        shown = on_the_sole(sole(right + k * 16, 0), components[k], cm, cmap='RdBu_r', vmin=-2, vmax=2)
        below(fig, right + k * 16 + width / 2, top[0] + height, f'{100 * shares[k]:.0f}%')
    color_bar(fig, shown, right + SHOWN_PATTERNS * 16, top[0] + 6, 20, [-2, 0, 2], '°C')
    ax = axes_at(fig, right + 11, top[1] + 2, 52, height - 3)
    ax.plot(np.arange(1, PATTERNS + 1), np.cumsum(shares[:PATTERNS]), color=INK, marker='o', ms=4, lw=1.5)
    ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 5), xticks=range(2, PATTERNS + 1, 2), xlabel='Number of patterns', ylabel='Variance (%)')
    percent(ax.yaxis)
    for left, row, letter, name in ((0.5, 0, 'a', 'Mean'), (0.5, 1, 'b', 'SD'), (right - 2, 0, 'c', 'Patterns in which feet differ'), (right - 2, 1, 'd', 'Cumulative variance')):
        named(fig, left, top[row] - 1.7, letter, name)
    save(fig, out, 'figS2_atlas')


RISE_FEET = 2       # lesions drawn of each condition at each rise


def drawn_lesions(table, rng):
    """{condition: its lesions drawn, RISE_FEET a rise}: each of another person and of a site drawn by its weight, so that the rises, sites and
    widths are those of the test lesions."""
    planted, drawn = table[(table.dataset == 'INAOE') & (table.read != 'free')], {}
    for condition in NAMES:
        drawn[condition], people = [], set()
        for rise in RISES:
            of_rise = planted[(planted.condition == condition) & (planted.rise_c == rise) & ~planted.unit.isin(people)]
            for at in rng.choice(of_rise.index, 40, replace=False, p=of_rise.weight / of_rise.weight.sum()):
                row = of_rise.loc[at]
                if row.unit not in people and len(drawn[condition]) < RISE_FEET * (1 + list(RISES).index(rise)):
                    drawn[condition].append(row)
                    people.add(row.unit)
    return drawn


def planted(out, table):
    """Figure S3."""
    rng, left, pitch, apart, row_mm, foot_mm = np.random.default_rng(SEED), 22, 12.6, 3.4, 17.4, 16.3
    fig = canvas(TEXT_MM, 5 + len(NAMES) * row_mm + 0.5)
    for row, (condition, drawn) in enumerate(drawn_lesions(table, rng).items()):
        top = 5 + row * row_mm
        text_at(fig, 0.3, top + row_mm / 2, NAMES[condition].replace('ive i', 'ive\ni').replace('sue i', 'sue\ni'), va='center', linespacing=1.1, fontweight='bold')
        for column, lesion in enumerate(drawn):
            temp, change, outline, center = planted_thermogram(lesion)
            ax = axes_at(fig, left + column * pitch + column // RISE_FEET * apart, top, pitch, row_mm, frame=False)
            shown = image_map(ax, temp - (temp - change)[outline].mean(), outline, **OVER_MEAN)
            credit_circle(ax, cell_xy(center, (PIXEL_CM, PIXEL_CM)), width=0.6)
            (first, last), (near, far) = (np.flatnonzero(outline.any(axis))[[0, -1]] * PIXEL_CM for axis in (1, 0))
            scale = (last - first) / foot_mm
            ax.set(xlim=((near + far) / 2 - pitch / 2 * scale, (near + far) / 2 + pitch / 2 * scale), ylim=((first + last) / 2 + row_mm / 2 * scale, (first + last) / 2 - row_mm / 2 * scale))
    for k, rise in enumerate(RISES):
        text_at(fig, left + (k + 0.5) * RISE_FEET * pitch + k * apart, 3.2, f'{rise:g} °C', ha='center', fontweight='bold')
    color_bar(fig, shown, left + len(RISES) * (RISE_FEET * pitch + apart) - 2, 5 + 2.2 * row_mm, 1.8 * row_mm, [-4, -2, 0, 2, 4], '°C')
    save(fig, out, 'figS3_planted')


BLOCK = (2, 3)      # channels drawn of each level, down and across
HALVES = ('encoder channels', 0, 3), ('decoder channels', 4, 6)
WITHOUT = {'nothing': 'whole model', 'skip, full resolution': 'no skip at 16', 'skip, half': 'no skip at 32', 'skip, quarter': 'no skip at 64', 'all skips': 'no skips', 'lesion-free reference': 'mean and SD blank'}


def channel_maps(fig, lesion, top):
    """The channels of every level on one foot that differ most between its lesion and the rest of it, in that order."""
    cells, planes, _ = case_readings(lesion)
    net, _, _ = fold_nets(WEIGHTS / 'one_foot', 'cpu')[0][person_folds()[lesion.foot]][0]
    height, pitch, pixels, cm = 16.2, 24.6, case_pixels(lesion), cells['cm']
    width, extent, outline = height * GRID[1] * cm[1] / (GRID[0] * cm[0]), (0, GRID[1] * cm[1], GRID[0] * cm[0], 0), outline_on_cells(pixels['outlines']['target'], pixels['cells']['target'])
    for k, level in enumerate(block_outputs(net, torch.tensor(planes['one_foot'])[None])[0]):
        level, left = level[0].numpy(), 1 + k * pitch
        order, foot = lesion_channels(level, cells['zone'], cells['mask'], BLOCK[0] * BLOCK[1])
        for i, channel in enumerate(order[::-1]):
            ax = axes_at(fig, left + i % BLOCK[1] * (width + 0.6), top + i // BLOCK[1] * (height + 0.6), width, height, frame=False)
            low, high = np.percentile(level[channel][foot], [2, 98])
            smooth_map(ax, filled(np.kron(level[channel], np.ones((GRID[0] // level.shape[1],) * 2)), cells['mask']), np.ones(GRID, bool), extent, outline, cmap='viridis', vmin=low, vmax=high)
            close_to_foot(ax, outline, extent, margin_cm=0.1)
        below(fig, left + BLOCK[1] * (width + 0.6) / 2, top + BLOCK[0] * (height + 0.6) - 1, str(len(level)))
    for name, first, last in HALVES:
        under(fig, name, 1 + first * pitch, 1 + last * pitch + BLOCK[1] * (width + 0.6), top + BLOCK[0] * (height + 0.6) + 4.4)


def channels(out, table):
    """Figure S4."""
    record, top, height = json.loads(RESULTS.read_text())['one_foot'], 56, 24
    fig = canvas(TEXT_MM, 90.5)
    channel_maps(fig, typical_case(table, operating_points(table)), 5)
    ax, at = axes_at(fig, 13, top, 62, height), np.arange(len(LEVELS))
    of_channels = {float(q): [record['channels'][level][q] for level in LEVELS] for q in record['channels'][LEVELS[0]]}
    ax.vlines(at, of_channels[0.05], of_channels[1], color=SLATE, lw=1.1)
    ax.vlines(at, of_channels[0.25], of_channels[0.75], color=SLATE, lw=5.5)
    ax.plot(at, of_channels[0.5], '_', color='white', ms=5.5, mew=1.4)
    ax.plot(at, [record['separation']['pre_ulcer'][level] for level in LEVELS], **MODEL_LINE)
    ax.set(ylim=(0.5, 1), yticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1], ylabel='AUC')
    ax.set(xlim=(-0.5, len(LEVELS) - 0.5))
    ax.set_xticks(at, [16, 32, 64, 128, 64, 32, 16])
    for name, first, last in HALVES:
        under(fig, name, 13 + 62 * (first + 0.15) / len(LEVELS), 13 + 62 * (last + 0.85) / len(LEVELS), top + height + 5.5)
    for x, text, color in ((-0.35, 'whole level', MODEL), (2.2, 'single channels', SLATE)):
        ax.text(x, 0.945, text, color=color, fontweight='bold')
    ax = axes_at(fig, 118, top, 52, height)
    shares, y = [record['located_without'][part] for part in WITHOUT], np.arange(len(WITHOUT))[::-1]
    ax.barh(y, shares, height=0.62, color=[MODEL, *[SLATE] * (len(y) - 1)])
    for level, share in zip(y, shares):
        ax.text(share + 0.012, level, f'{100 * share:.0f}', va='center')
    ax.set(xlim=(0, 0.7), xticks=[0, 0.2, 0.4, 0.6], xlabel='Lesions located (%)')
    ax.set_yticks(y, WITHOUT.values())
    ax.tick_params(axis='y', length=0)
    percent(ax.xaxis)
    for left, at_top, letter, name in ((0.5, 3.5, 'a', 'Channels that differ most at a lesion'), (0.5, top - 3, 'b', 'Single channels and the whole level'), (89, top - 3, 'c', 'Without a part')):
        named(fig, left, at_top, letter, name)
    save(fig, out, 'figS4_channels')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    table = C.tables(BUILD)
    outlines(args.out, table)
    atlas(args.out, table)
    planted(args.out, table)
    channels(args.out, table)
