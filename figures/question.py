"""Figure 1: why one foot has to be read at every point: the six sites that the 2.2 °C rule compares between the feet, the same sites on the foot that
is left after an amputation, and the model's output on that foot, on the case of Figure 6.

    uv run python -m figures.question [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import ConnectionPatch
from matplotlib.patheffects import withStroke

from comparison import criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from detectors.rules import foot_sites
from figures.example import ALARMED, BUILD, MARGINS, case_outcome, case_pixels, case_readings, operating_points, temperature_range, typical_case
from figures.feet import cell_xy, close_to_foot, outline_on_cells, padded, smooth_map, thermogram_on_cells
from figures.style import COLUMN_MM, INK, axes_at, canvas, named, save
from layer.cells import INAOE_FIT_PIXEL_MM

HEIGHT_MM, TOP_MM, FOOT_MM = 38, 5, (12.6, 32)
LEFT_MM = (0, 34.9, 70)             # the scenes' left edges: two feet, two feet, one foot
NAMES_MM = (0.5, 34.9, 70)
SITES = dict(marker='o', ls='none', mfc='none', mec=INK, mew=0.9, ms=5.4, zorder=4, path_effects=[withStroke(linewidth=2.1, foreground='white')])


def question(out):
    table = C.tables(BUILD)
    points = operating_points(table)
    lesion = typical_case(table, points)
    cells, _, readings = case_readings(lesion)
    pixels, outcome, cm = case_pixels(lesion), case_outcome(readings['one_foot'], points['one_foot'], cells), cells['cm']
    extent = (0, cells['mask'].shape[1] * cm[1], cells['mask'].shape[0] * cm[0], 0)      # cm, the toe tip at the top
    (low, high), outlines = temperature_range(pixels), {foot: outline_on_cells(pixels['outlines'][foot], pixels['cells'][foot]) for foot in pixels['outlines']}
    sites = {}
    for foot, side in dict(target=lesion.side, other='L' if lesion.side == 'R' else 'R').items():
        temp, _ = load_foot(lesion.unit, side)
        sites[foot] = {name: cell_xy(cell, cm) for name, cell in foot_sites(temp, temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM).items()}

    def panel(left, foot):
        ax = axes_at(fig, left, TOP_MM, *FOOT_MM, frame=False)
        close_to_foot(ax, outlines['target'] | outlines['other'], extent, margin_cm=0.15)
        ax.set_aspect('equal')
        if (foot == 'target') != (lesion.side == 'L'):
            ax.invert_xaxis()
        return ax

    def thermogram(ax, foot):
        thermogram_on_cells(ax, *(pixels[part][foot] for part in ('images', 'outlines', 'cells')), extent, cmap='inferno', vmin=low, vmax=high)
        ax.plot(*zip(*sites[foot].values()), **SITES)

    fig = canvas(COLUMN_MM, HEIGHT_MM)
    second = FOOT_MM[0] + 1.2
    rule = {foot: panel(LEFT_MM[0] + k * second, foot) for k, foot in enumerate(('other', 'target'))}
    for foot, ax in rule.items():
        thermogram(ax, foot)
    for name in sites['target']:
        fig.add_artist(ConnectionPatch(sites['other'][name], sites['target'][name], 'data', 'data', axesA=rule['other'], axesB=rule['target'],
                                       color=INK, lw=0.8, shrinkA=3.2, shrinkB=3.2, path_effects=[withStroke(linewidth=1.5, foreground='white')]))
    panel(LEFT_MM[1], 'other').contour(outlines['other'], levels=[0.5], colors=INK, linewidths=0.8, linestyles=[(0, (3, 2.2))], extent=padded(extent), origin='upper')
    thermogram(panel(LEFT_MM[1] + second, 'target'), 'target')
    ax = panel(LEFT_MM[2], 'target')
    shown, fine = smooth_map(ax, outcome['margins'], ~np.isnan(outcome['margins']), extent, outlines['target'], **MARGINS)
    ax.contour(np.where(np.isnan(fine), -9, fine), levels=[0], colors=INK, linewidths=0.8, extent=shown.get_extent(), origin='upper')
    ax.plot(*cell_xy(outcome['mark'], cm), **ALARMED)
    for left, letter, name in zip(NAMES_MM, 'abc', ('2.2 °C rule', 'After amputation', 'Model')):
        named(fig, left, 3.2, letter, name)
    save(fig, out, 'fig1_question')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    question(parser.parse_args().out)
