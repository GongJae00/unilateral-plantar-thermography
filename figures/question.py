"""Figure 1: one person's feet with the six sites that the clinical rule compares, the foot with the planted lesion alone, as after an amputation of the other
leg, and what the model computes from it. The lesion is example.py's example_lesion, which Figures 6 and S4 show too, so the figure needs the reported run
and INAOE's thermograms.

    uv run python -m figures.question [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from detectors.rules import foot_sites
from figures.example import BUILD, case_cells, detector_tile, example_lesion, model_map, planted_thermogram
from figures.feet import cell_xy, cells_grid, close_to_foot, lesion_ring, thermogram
from figures.style import COLUMN_MM, canvas, color_bar, letter_at, save, text_at, tile_at
from layer.cells import INAOE_FIT_PIXEL_MM, trimmed_outline
from layer.atlas import cell_points
from lesions.placement import lesion_center

TOP_MM, HEIGHT_MM, FOOT_MM = 4.5, 32, 15
LEFTS_MM, BAR_MM = (0, 15, 31.2, 46.2, 69), 62.2      # of the tiles, and of the color bar of the first four
SITES = dict(marker='o', ls='none', mfc='none', mec='white', mew=0.8, ms=4.6)


def question(out):
    table = C.tables(BUILD)
    lesion = example_lesion(table)
    cells = case_cells(lesion)
    thresholds = {'one_foot': C.detector_thresholds(C.free_units(table), 'one_foot')['one_foot']}
    other_side = 'L' if lesion.side == 'R' else 'R'
    other, _ = load_foot(lesion.unit, other_side)
    image, _, outline, _ = planted_thermogram(lesion)
    feet = {lesion.side: (image, outline), other_side: (other, trimmed_outline(other, other > 0, MM_PER_CSV_PIXEL))}
    low, high = np.percentile(np.concatenate([values[inside] for values, inside in feet.values()]), [0.5, 99.8])
    low, high = low - 0.15 * (high - low), high + 0.25 * (high - low)      # the coolest skin is not the black around the feet, nor the warmest the white of the marks

    fig = canvas(COLUMN_MM, TOP_MM + HEIGHT_MM)
    tiles = [tile_at(fig, left, TOP_MM, FOOT_MM, HEIGHT_MM) for left in LEFTS_MM]

    def foot_tile(ax, side):
        values, inside = feet[side]
        points, extent = cells_grid(cell_points(inside, INAOE_FIT_PIXEL_MM), cells['cm'])
        shown, foot = thermogram(ax, values, inside, points, extent, low, high)
        close_to_foot(ax, foot, extent)
        return shown, foot, extent

    def as_seen(ax, side):
        if side == 'R':
            ax.invert_xaxis()      # the atlas mirrors a right foot

    lesion_at = np.array(cell_xy(lesion_center(cells['zone']), cells['cm']))
    for first, seen in ((0, 'RL'), (2, lesion.side)):
        for k, side in enumerate('RL'):
            ax = tiles[first + k]
            if side in seen:
                foot_tile(ax, side)
                lesion_free_temp, _ = load_foot(lesion.unit, side)
                if side == lesion.side:
                    lesion_ring(ax, lesion_at)
                if len(seen) == 2:
                    ax.plot(*np.transpose([cell_xy(cell, cells['cm']) for cell in foot_sites(lesion_free_temp, lesion_free_temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM).values()]), **SITES)
                as_seen(ax, side)
    shown, foot, extent = foot_tile(tiles[4], lesion.side)
    color_bar(fig, shown, BAR_MM, TOP_MM, HEIGHT_MM, range(int(np.ceil(low)), int(high) + 1, 2), '')
    text_at(fig, BAR_MM, TOP_MM - 1.4, '°C')
    tiles[4].clear()
    tiles[4].set(xticks=[], yticks=[], facecolor='black')
    detector_tile(tiles[4], 'one_foot', model_map(lesion, cells), thresholds, cells, foot, extent)
    as_seen(tiles[4], lesion.side)
    for k, letter in zip((0, 2, 4), 'abc'):
        letter_at(fig, LEFTS_MM[k], TOP_MM - 1.4, letter)
    save(fig, out, 'fig1_question')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    question(parser.parse_args().out)
