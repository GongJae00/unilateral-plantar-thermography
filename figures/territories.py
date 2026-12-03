"""Figure 6: the arterial territories of the sole, and where the one-foot reading alarms on lesion-free feet when a part of both
feet is 2 degC colder, from results/territories.json. The territories are INAOE's cut of the sole and the blue is the
cooling averaged over the feet, so the figure needs the reported run's cells.

    uv run python -m figures.territories [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

from comparison.territories import RESULTS, cold_part, lesion_free_feet
from data.inaoe import ANGIOSOMES, REPORTED
from figures.style import MM, MODEL, OTHER, TEXT_MM, ZERO, group_heading, save
from layer.atlas import ATLAS_OUTLINE, GRID
from layer.cells import TOE_ROWS

READING = 'one_foot'
CASES = {'uncooled': '(b) Uncooled', 'plantar arteries': '(c) Plantar arteries', 'PT': '(d) Posterior tibial artery', 'lateral heel': '(e) Lateral heel'}
HEIGHT_MM, TOP_MM, SOLE_MM = 82, 12, 53
LEFT_MM = {'territories': 2, 'uncooled': 34, 'plantar arteries': 76, 'PT': 108, 'lateral heel': 149}    # room for the labels right of (b) and (d)
COLD = LinearSegmentedColormap.from_list('cold', ['white', '#3b6ea8'])
OTHER_PEAK = dict(marker='o', ls='none', ms=3.0, mfc='white', mec=MODEL, mew=0.5)
ADDED_PEAK = dict(marker='o', ls='none', ms=3.2, mfc=MODEL, mec='white', mew=0.3)
LABELS = {'MPA,\nLPA': (28, 8.3), 'LPA': (40, 31), 'MPA': (50, 8.1), 'MCA': (99, 12), 'LCA': (99, 30)}    # the cell each name is centered on


def borders(feet, cm):
    """In cm from the toe tip and the medial edge, where half of the feet's masks put the borders of INAOE's cut: the heel's
    front edge, the line along the front of the foot and the one along the heel, and the lower edge of what both plantar
    arteries feed."""
    covered = np.maximum(np.mean([foot['mask'] for foot in feet.values()], 0), 0.02)
    share = {name: np.mean([foot['territories'][name] for foot in feet.values()], 0) / covered for name in ANGIOSOMES}
    return dict(heel=np.argmax((share['MCA'] + share['LCA'])[:, GRID[1] // 2] > 0.5) * cm[0],
                plantar=np.argmax(share['MPA'][60] < 0.5) * cm[1],
                calcaneal=np.argmax(share['LCA'][100] > 0.5) * cm[1],
                both=np.argmax(share['LPA'][:, 8] < 0.5) * cm[0])


def sole(fig, case, cm):
    """An axis in cm, toes up and the medial edge at the left, with the mean sole outline; returns the outline's patch."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    ax = fig.add_axes([LEFT_MM[case] / TEXT_MM, 1 - (TOP_MM + SOLE_MM) / HEIGHT_MM, SOLE_MM * width / length / TEXT_MM, SOLE_MM / HEIGHT_MM])
    patch = ax.add_patch(Polygon((np.load(ATLAS_OUTLINE) * [length, width])[:, ::-1], fc='none', ec=ZERO, lw=0.6, zorder=3, clip_on=False))
    ax.set(xlim=(0, width), ylim=(length, 0))
    ax.axis('off')
    return ax, patch


def under(ax, text):
    ax.text(0.5, -0.03, text, transform=ax.transAxes, ha='center', va='top', fontsize=plt.rcParams['legend.fontsize'])


def territories_panel(ax, patch, border, cm):
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    ax.add_patch(Rectangle((border['calcaneal'], border['heel']), width, length, fc=OTHER)).set_clip_path(patch)
    for x, y in (([0, width], [border['heel']] * 2), ([border['plantar']] * 2, [0, border['heel']]),
                 ([border['calcaneal']] * 2, [border['heel'], length]), ([0, border['plantar']], [border['both']] * 2)):
        ax.plot(x, y, color=MODEL, lw=0.5)[0].set_clip_path(patch)
    for name, (row, col) in LABELS.items():
        ax.text((col + 0.5) * cm[1], (row + 0.5) * cm[0], name, ha='center', va='center', fontsize=7, linespacing=1.1)
    under(ax, 'peroneal artery in gray')


def alarm_panel(ax, patch, case, record, feet, border, cm):
    """The cooling averaged over the feet, the lateral heel's border, the toe rows' lower edge and the alarms' peaks."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    covered = np.sum([foot['mask'] for foot in feet.values()], 0)
    cooling = np.zeros(GRID) if case == 'uncooled' else -np.sum([cold_part(case, foot) for foot in feet.values()], 0) / np.maximum(covered, 1)
    shown = ax.imshow(cooling, extent=(0, width, length, 0), cmap=COLD, vmin=0, vmax=4, interpolation='bilinear', aspect='auto')
    shown.set_clip_path(patch)
    for x, y, style in (([border['calcaneal']] * 2 + [width], [length] + [border['heel']] * 2, '-'), ([0, width], [TOE_ROWS * cm[0]] * 2, (0, (2, 1.5)))):
        ax.plot(x, y, color=MODEL, lw=0.5, ls=style)[0].set_clip_path(patch)
    alarms = record['uncooled' if case == 'uncooled' else f'{case}, both_feet']
    for peaks, style in ((alarms['other_peaks'], OTHER_PEAK), (alarms['added_peaks'], ADDED_PEAK)):
        rows, cols = np.unravel_index(np.array(peaks, int), GRID)
        ax.plot((cols + 0.5) * cm[1], (rows + 0.5) * cm[0], zorder=4, clip_on=False, **style)
    under(ax, f'alarm rate {100 * alarms["people"]:.0f}%')
    return shown


def label(ax, text, cell, row, cm):
    """A label in the gap right of a sole, its middle at a row, with a line to a (row, col) cell."""
    x, y = GRID[1] * cm[1] + 0.3, (row + 0.5) * cm[0]
    for color, width in (('white', 1.5), (MODEL, 0.5)):
        ax.plot([x, (cell[1] + 0.5) * cm[1]], [y, (cell[0] + 0.5) * cm[0]], color=color, lw=width, clip_on=False, zorder=3.5)
    ax.text(x + 0.2, y, text, va='center', linespacing=1.15, fontsize=plt.rcParams['legend.fontsize'])


def territories(out):
    feet = lesion_free_feet(REPORTED / 'lesions')
    cm = np.median([foot['cm'] for foot in feet.values()], 0)
    border = borders(feet, cm)
    record = json.loads(RESULTS.read_text())['alarms'][READING]
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    panels = {}
    for case, title in {'territories': '(a) Territories', **CASES}.items():
        panels[case], patch = sole(fig, case, cm)
        panels[case].set_title(title, loc='left', fontweight='bold')
        if case == 'territories':
            territories_panel(panels[case], patch, border, cm)
        else:
            shown = alarm_panel(panels[case], patch, case, record, feet, border, cm)
    group_heading(fig, panels['plantar arteries'], panels['lateral heel'], 'Cooled part of both feet', above_mm=6.0)
    left, right = panels['plantar arteries'].get_position().x0, panels['lateral heel'].get_position().x1
    bar = fig.colorbar(shown, cax=fig.add_axes([left, 8.4 / HEIGHT_MM, right - left, 1.8 / HEIGHT_MM]), orientation='horizontal', ticks=range(5))
    bar.set_label('Cooling (°C)')
    for case, text, cell, row in [('uncooled', 'toe rows', (20, 36), 20), ('uncooled', 'alarm', (49, 42), 49),
                                  ('uncooled', 'lateral heel', (90, 37), 90), ('PT', 'alarm,\nuncooled too', (45, 42), 45),
                                  ('PT', 'alarm only\nwhen cooled', (92, 37), 92)]:
        label(panels[case], text, cell, row, cm)
    save(fig, out, 'fig6_territories')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    territories(parser.parse_args().out)
