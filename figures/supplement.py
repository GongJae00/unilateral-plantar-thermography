"""Figures S1-S4, the two pages of supplemental material: the outlines of people drawn at random from each dataset, what lesion-free feet look like on
the atlas and how they differ, planted lesions of every condition at every peak rise, and the model's channels by level. They need the reported
run and the datasets' thermograms, S1 also STANDUP's lesions build and S4 results/internals.json.

    uv run python -m figures.supplement [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from comparison import criteria as C
from comparison.internals import LEVELS, RESULTS, block_outputs
from data.external import CAPTURES, read_outlines
from data.inaoe import REPORTED, load_foot
from figures.example import BUILD, case_cells, case_planes, example_lesion, planted_thermogram
from figures.feet import PIXEL_CM, cells_grid, close_to_foot, computed, filled, mean_sole, lesion_ring, pixel_grid, smooth_outline, thermogram
from figures.framework import SPREAD_C
from figures.internals import CHANNELS, halves
from figures.style import MODEL, NAMES, TEXT_MM, THERMAL, axes_at, canvas, color_bar, letter_at, percent, save, text_at, tile_at
from layer.atlas import GRID, cell_points
from layer.cells import INAOE_FIT_PIXEL_MM, inaoe_pairs
from lesions.build import RISES, stored_cells

SEED = 20261204
SETS = dict(INAOE='INAOE', IAC='IAC-TecMed', CINVESTAV='CINVESTAV', STANDUP='STANDUP')
GROUPS = {'INAOE,\nno diabetes': 'CG', 'INAOE,\ndiabetes': 'DM', 'IAC-TecMed': 'IAC', 'CINVESTAV': 'CINVESTAV'}
COMPONENTS, SHOWN_COMPONENTS = 12, 4      # principal components of the curve and of the maps
STILL_COVERED = 0.9                     # a cell is compared where this share of the feet cover it
HEAD = 0.35                             # the part of the feet's length from the toes down beside which a STANDUP image shows the person's head


def outline_images(dataset, table, rng, count):
    """count people's images with the outline of each foot, of one capture a person; STANDUP's without the head between the feet."""
    if dataset == 'INAOE':
        for person in rng.choice(np.unique(inaoe_pairs()[0]['subject']), count, replace=False):
            feet = [load_foot(person, side)[0] for side in 'LR']
            feet[1] = feet[1][:, ::-1]      # load_foot mirrors the right foot
            yield [(temp, temp > 0) for temp in feet][::-1]
    else:
        people = table[(table.dataset == dataset) & (table.read == 'free')].groupby('person').name.min()
        for name in rng.choice(people, count, replace=False):
            capture, feet = CAPTURES[dataset][0](name), list(read_outlines(dataset, name).values())
            image, both = capture['temp'], np.logical_or.reduce(feet)
            if dataset == 'STANDUP':
                rows = np.flatnonzero(both.any(1))
                image = np.where(both | (np.arange(len(image)) > rows[0] + HEAD * len(rows))[:, None], image, image.min())
            yield image, feet


def outlines(out, table, columns=10):
    """Figure S1."""
    left, apart = 4, 1.2
    pitch = (TEXT_MM - left) / columns
    fig, rng = canvas(TEXT_MM, len(SETS) * (pitch + apart)), np.random.default_rng(SEED)
    for row, (dataset, name) in enumerate(SETS.items()):
        top = row * (pitch + apart)
        text_at(fig, 0.3, top + pitch / 2, name, rotation=90, ha='left', va='center')
        for column, (image, feet) in enumerate(outline_images(dataset, table, rng, columns)):
            if dataset == 'INAOE':      # the set gives each foot as an image of its own
                (image, outline), (beside, outline_beside) = image, feet
                rows, cols = max(len(image), len(beside)), [image.shape[1], beside.shape[1]]
                pad = lambda values: np.pad(values, ((0, rows - len(values)), (0, 0)))
                image, gap = np.hstack([pad(image), np.zeros((rows, 8)), pad(beside)]), np.zeros((rows, 8), bool)
                feet = [np.hstack([pad(outline), gap, np.zeros((rows, cols[1]), bool)]), np.hstack([np.zeros((rows, cols[0]), bool), gap, pad(outline_beside)])]
            both = np.logical_or.reduce(feet)
            (first, last), (near, far) = (np.flatnonzero(both.any(axis))[[0, -1]] for axis in (1, 0))
            half, (low, high) = max(last - first, far - near) * 0.54, np.percentile(image[both], [0.5, 99.5])
            ax = tile_at(fig, left + column * pitch, top, pitch - 0.3, pitch - 0.3)
            ax.imshow(image, cmap=THERMAL, vmin=low - 0.15 * (high - low), vmax=high, interpolation='bicubic')
            for foot in feet:
                ax.contour(ndimage.gaussian_filter(ndimage.binary_fill_holes(foot).astype(float), 0.8), levels=[0.5], colors='white', linewidths=0.6)
            ax.set(xlim=((near + far) / 2 - half, (near + far) / 2 + half), ylim=((first + last) / 2 + half, (first + last) / 2 - half))
    save(fig, out, 'figS1_outlines')


def lesion_free_maps(table):
    """{group: every person's feet (people, feet, cells) over the foot's mean, NaN off the foot} on the atlas."""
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


def principal_components(maps):
    """The principal components of the feet's maps over the cells that STILL_COVERED of them cover, each in °C per SD, and the share of the variance of each."""
    covered = np.isfinite(maps).mean(0) > STILL_COVERED
    values = maps[:, covered]
    values = np.where(np.isfinite(values), values, np.nanmean(values, 0)) - np.nanmean(values, 0)
    _, scale, components = np.linalg.svd(values, full_matrices=False)
    shown = np.full((COMPONENTS, *covered.shape), np.nan)
    shown[:, covered] = components[:COMPONENTS] * scale[:COMPONENTS, None] / np.sqrt(len(values))
    return shown * np.where(np.nanmean(shown[:, :32], (1, 2)) < 0, -1, 1)[:, None, None], scale ** 2 / (scale ** 2).sum()


WARM_OVER_MEAN = dict(low=-5, high=7)      # degC, of feet with a lesion over their mean without it
TILE_MM = 16.4                             # the width of a map on the sole


def sole_tile(fig, left, top, height, values, cm, low, high):
    """A map of the cells inside the mean sole, NaN where it has no value; returns the drawn image."""
    length, width = np.array(GRID) * cm
    ax = tile_at(fig, left, top, TILE_MM, height)
    shown = ax.imshow(filled(values, np.isfinite(values)), extent=(0, width, length, 0), interpolation='bilinear', cmap=THERMAL, vmin=low, vmax=high)
    shown.set_clip_path(mean_sole(ax, cm, fc='none', ec='#8c8c8c', lw=0.5))
    margin = 0.04 * length
    half = (length / 2 + margin) * TILE_MM / height
    ax.set(xlim=(width / 2 - half, width / 2 + half), ylim=(length + margin, -margin))
    return shown


def atlas(out, table):
    """Figure S2."""
    maps, cm = lesion_free_maps(table), np.median(inaoe_pairs()[1], 0)
    height, tops, pitch, right = 28, (8, 39.5), TILE_MM + 1.4, 97
    fig = canvas(TEXT_MM, 69)
    for row, (reduce, style, ticks) in enumerate(((np.nanmean, dict(low=-3, high=3), [-2, 0, 2]), (np.nanstd, dict(low=0, high=SPREAD_C), [0, 0.5, 1, 1.5]))):
        for k, (name, group) in enumerate(GROUPS.items()):
            shown = sole_tile(fig, 5 + k * pitch, tops[row], height, np.where(np.isfinite(maps[group]).mean(0) > 0.5, reduce(maps[group], 0), np.nan), cm, **style)
            if row == 0:
                for line, part in enumerate(reversed(name.split('\n'))):
                    text_at(fig, 5 + k * pitch + TILE_MM / 2, tops[0] - 1.4 - 3.1 * line, part, ha='center')
        color_bar(fig, shown, 5 + len(GROUPS) * pitch, tops[row], height, ticks, '°C')
    components, shares = principal_components(np.concatenate([maps['CG'], maps['DM']]))
    for k in range(SHOWN_COMPONENTS):
        shown = sole_tile(fig, right + k * pitch, tops[0], height, components[k], cm, -2, 2)
        text_at(fig, right + k * pitch + TILE_MM / 2, tops[0] - 1.4, f'{100 * shares[k]:.0f}%', ha='center')
    color_bar(fig, shown, right + SHOWN_COMPONENTS * pitch, tops[0], height, [-2, 0, 2], '°C')
    ax = axes_at(fig, right + 10, tops[1], 56, height - 6)
    ax.plot(np.arange(1, COMPONENTS + 1), np.cumsum(shares[:COMPONENTS]), color='black', marker='o')
    ax.set(xlim=(0, COMPONENTS + 1), ylim=(0, 1), yticks=np.linspace(0, 1, 6), xticks=range(2, COMPONENTS + 1, 2), xlabel='Components', ylabel='Variance (%)')
    percent(ax.yaxis)
    for left, row, letter in ((0, 0, 'a'), (0, 1, 'b'), (right - 5, 0, 'c'), (right - 5, 1, 'd')):
        letter_at(fig, left, tops[row] + 2.6, letter)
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
    rng, left, top, width, height, apart = np.random.default_rng(SEED), 21, 4.5, 13.5, 16.9, 0.9
    fig = canvas(TEXT_MM, top + len(NAMES) * (height + 0.3))
    for row, (condition, drawn) in enumerate(drawn_lesions(table, rng).items()):
        text_at(fig, left - 1.5, top + (row + 0.5) * (height + 0.3), NAMES[condition].replace('ive i', 'ive\ni').replace('sue i', 'sue\ni'), ha='right', va='center', linespacing=1.1)
        for column, lesion in enumerate(drawn):
            ax = tile_at(fig, left + column * (width + 0.3) + column // RISE_FEET * apart, top + row * (height + 0.3), width, height)
            temp, change, outline, center = planted_thermogram(lesion)
            points, extent = pixel_grid(temp.shape)
            shown, foot = thermogram(ax, temp - (temp - change)[outline].mean(), outline, points, extent, **WARM_OVER_MEAN)
            close_to_foot(ax, foot, extent)
            lesion_ring(ax, (np.array(center[::-1]) + 0.5) * PIXEL_CM)
    text_at(fig, left - 1.5, top - 1.4, 'Peak rise', ha='right')
    for k, rise in enumerate(RISES):
        text_at(fig, left + (k + 0.5) * RISE_FEET * (width + 0.3) + k * apart, top - 1.4, f'{rise:g} °C', ha='center')
    color_bar(fig, shown, left + len(RISES) * (RISE_FEET * (width + 0.3) + apart) + 0.3, top + 2 * height, 2 * height, [-4, -2, 0, 2, 4, 6], '°C')
    save(fig, out, 'figS3_planted')


BLOCK = (2, 3)      # channels drawn of each level, down and across
WITHOUT = {'nothing': 'Whole model', 'skip, full resolution': 'No skip at 16', 'skip, half': 'No skip at 32', 'skip, quarter': 'No skip at 64', 'all skips': 'No skips', 'lesion-free reference': 'Mean and SD flat'}


def lesion_channels(level, zone, mask, count):
    """The count channels of a level whose values at the lesion lie farthest from the rest of the foot's, in its SDs, the farthest last."""
    step = GRID[0] // level.shape[1]
    within = lambda cells: cells.reshape(level.shape[1], step, level.shape[2], step).mean((1, 3)) >= 0.5
    at, rest = within(zone & mask) if within(zone & mask).any() else zone.reshape(level.shape[1], step, level.shape[2], step).any((1, 3)), within(mask & ~zone)
    apart = abs(level[:, at].mean(1) - level[:, rest].mean(1)) / (level[:, rest].std(1) + 1e-3)
    return np.argsort(apart)[-count:], ndimage.binary_fill_holes(within(mask))


def channel_tiles(fig, lesion, top):
    """The channels of every level on one foot that differ most between its lesion and the rest of it, in that order."""
    cells, (_, _, outline, _) = case_cells(lesion), planted_thermogram(lesion)
    planes, nets = case_planes(lesion, cells)
    points, extent = cells_grid(cell_points(outline, INAOE_FIT_PIXEL_MM), cells['cm'])
    width, height, pitch, foot = 7.9, 16, 24.9, smooth_outline(outline, points)
    for k, level in enumerate(block_outputs(nets[0][0], planes)[0]):
        level = level[0].numpy()
        order, within = lesion_channels(level, cells['zone'], cells['mask'], BLOCK[0] * BLOCK[1])
        for i, channel in enumerate(order[::-1]):
            ax = tile_at(fig, k * pitch + i % BLOCK[1] * (width + 0.2), top + i // BLOCK[1] * (height + 0.2), width, height)
            low, high = np.percentile(level[channel][within], [2, 98])
            computed(ax, np.where(cells['mask'], np.kron(level[channel], np.ones((GRID[0] // level.shape[1],) * 2)), np.nan), foot, extent, high, low=low)
            close_to_foot(ax, foot, extent)
        text_at(fig, k * pitch + BLOCK[1] * (width + 0.2) / 2, top - 1.2, CHANNELS[k], ha='center')
    halves(fig, 0, pitch, top - 4.2, below=False, indent=5)


def channels(out, table):
    """Figure S4."""
    record, top, height = json.loads(RESULTS.read_text())['one_foot'], 49, 28
    fig = canvas(TEXT_MM, top + height + 9)
    channel_tiles(fig, example_lesion(table), 8)
    ax, at = axes_at(fig, 12, top, 74, height), np.arange(len(LEVELS)) + 0.5
    of_channels = [record['channels'][level] for level in LEVELS]
    ax.bxp([dict(whislo=of['0.05'], q1=of['0.25'], med=of['0.5'], q3=of['0.75'], whishi=of['1'], fliers=[]) for of in of_channels], positions=at, widths=0.4, showfliers=False,
           **{f'{part}props': dict(lw=0.7, color='black') for part in ('box', 'whisker', 'cap', 'median')})
    ax.plot(at, [record['separation']['pre_ulcer'][level] for level in LEVELS], color=MODEL, marker='o', label='Whole level')
    ax.set(xlim=(0, len(LEVELS)), ylim=(0.5, 1), yticks=np.linspace(0.5, 1, 6), ylabel='AUC')
    ax.set_xticks(at, CHANNELS)
    ax.legend(loc='upper left')
    halves(fig, 12, 74 / len(LEVELS), top + height + 4.8, below=True)
    ax = axes_at(fig, 122, top, 50, height)
    shares, y = [record['located_without'][part] for part in WITHOUT], np.arange(len(WITHOUT))
    ax.plot(shares, y, 'o', color=MODEL)
    ax.set(xlim=(0, 0.6), xticks=np.linspace(0, 0.6, 4), xlabel='Lesions located (%)', ylim=(len(WITHOUT) - 0.5, -0.5))
    ax.set_yticks(y, WITHOUT.values())
    ax.tick_params(axis='y', length=0)
    percent(ax.xaxis)
    for left, at_top, letter in ((0, 3.2, 'a'), (0, top - 1.4, 'b'), (95, top - 1.4, 'c')):
        letter_at(fig, left, at_top, letter)
    save(fig, out, 'figS4_channels')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    table = C.tables(BUILD)
    atlas(args.out, table)
    planted(args.out, table)
    channels(args.out, table)
    outlines(args.out, pd.concat([table, C.tables(REPORTED / 'standup')]))
