"""Figure 2: the planted lesions of six conditions at RISE. For each, where on the sole it is planted, one typical lesion on a person's
thermogram and the change it makes there, and how wide the warmth of all of them is beside the widths on published thermograms. The
lesions are planted again on the native pixels, so the figure needs the reported run and INAOE's thermograms.

    uv run python -m figures.lesions [--out <dir>]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Polygon

from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, image_map
from figures.style import GUIDE_TEXT, MM, MODEL, OTHER, RULE, TEXT_MM, ZERO, save
from layer.atlas import ATLAS_OUTLINE, GRID
from layer.cells import inaoe_pairs
from lesions import law
from lesions.build import RISE, stored_cells, stored_reads
from lesions.placement import TOE_ZONES, lesion_center

NAMES = dict(pre_ulcer='Pre-ulcerative\ninflammation', deep_injury='Deep tissue\ninjury', ulcer='Open\nulcer', infection='Infection', osteomyelitis='Osteomyelitis', charcot='Charcot\nfoot')
CHANGE_C = (-1, 3)
CHANGE = LinearSegmentedColormap.from_list('change', [(0, '#2c6fb0'), (1 / 4, '#f4f3ef'), (1 / 2, '#f0a35e'), (3 / 4, '#c8452a'), (1, '#7f1410')])    # zero at a quarter of CHANGE_C
WARMTH_C = 3.0                # the thermograms are drawn this far to either side of the foot's mean
FOOT_MM_PER_CM, FOOT_CM = 1.5, (9.4, 21.5)      # the print scale and the canvas of every foot
LENGTH_CM = (18, 21)          # of the feet drawn
WIDTHS_CM = np.arange(0, 12.1, 0.5)
SHARE_CM, MIDDLE_FEET = 4.0, 20     # the side of the square whose area is a share of 1
HEIGHT_MM, LEFT_MM, RIGHT_MM = 146, 9, 10
COLUMN_MM = (TEXT_MM - LEFT_MM - RIGHT_MM) / len(NAMES)
TOPS_MM = dict(sites=11, thermogram=46, change=81, width=119)      # of each row, below the figure's top


def width_at_skin(lesions):
    """The diameter of the disc with the area of each lesion's half-peak zone on the cells."""
    cell_cm2 = inaoe_pairs()[1].prod(1)
    return 2 * np.sqrt(lesions.zone_cells * cell_cm2[lesions.foot] / np.pi)


def typical_lesion(lesions, condition):
    """Off the toes of a foot of LENGTH_CM, at one of the condition's common sites, with a wound and a warming of the whole foot where most of
    its lesions have them, the lesion whose width and whose share of the whole foot are nearest to the condition's medians."""
    most = lambda values: (values > 0) == ((values > 0).mean() > 0.5)
    shares = {zone: share for zone, share in law.sites(condition).items() if zone not in TOE_ZONES}
    common = lesions.zone.isin([zone for zone, share in shares.items() if share >= 0.5 * max(shares.values())])
    length = GRID[0] * inaoe_pairs()[1][lesions.foot, 0]
    apart = lambda values: ((values - values.median()) / max(values.std(), 1e-6)) ** 2
    drawn = common & most(lesions.wound_cm) & most(lesions.whole_foot) & (length >= LENGTH_CM[0]) & (length <= LENGTH_CM[1])
    return lesions.loc[(apart(width_at_skin(lesions)) + apart(lesions.whole_foot))[drawn].idxmin()]


def foot_axes(fig, column, row):
    width, height = (side * FOOT_MM_PER_CM for side in FOOT_CM)
    left = LEFT_MM + column * COLUMN_MM + (COLUMN_MM - width) / 2
    ax = fig.add_axes([left / TEXT_MM, 1 - (TOPS_MM[row] + height) / HEIGHT_MM, width / TEXT_MM, height / HEIGHT_MM])
    ax.axis('off')
    return ax


def centered(ax, rows_cm, cols_cm):
    """Sets an axis of FOOT_CM around the middle of an image of that size."""
    ax.set(xlim=(cols_cm / 2 - FOOT_CM[0] / 2, cols_cm / 2 + FOOT_CM[0] / 2), ylim=(rows_cm / 2 + FOOT_CM[1] / 2, rows_cm / 2 - FOOT_CM[1] / 2))


def zone_middles(lesions):
    """{zone: the (column, row) on the cells around which its lesions lie}, the mean over MIDDLE_FEET feet."""
    centers = {zone: [] for zone in lesions.zone.unique()}
    for foot, of_foot in list(lesions.groupby('foot'))[:MIDDLE_FEET]:
        zones = stored_cells(BUILD, foot)['zone']
        for zone, row in zip(of_foot.zone, of_foot.cache_row):
            centers[zone].append(lesion_center(zones[row]))
    return {zone: np.mean(cells, 0)[::-1] + 0.5 for zone, cells in centers.items()}


def sites_panel(ax, condition, middles, cm):
    """Circles with the area of each zone's share of the condition's lesions, where its lesions lie on the mean sole."""
    length, width = GRID[0] * cm[0], GRID[1] * cm[1]
    ax.add_patch(Polygon((np.load(ATLAS_OUTLINE) * [length, width])[:, ::-1], fc='#f1efea', ec=ZERO, lw=0.5))
    for zone, share in law.sites(condition).items():
        ax.add_patch(Circle(middles[zone] * cm[::-1], SHARE_CM * np.sqrt(share / np.pi), fc=RULE, ec='white', lw=0.4, alpha=0.85))
    centered(ax, length, width)


def width_panel(fig, column, condition, lesions):
    ax = fig.add_axes([(LEFT_MM + column * COLUMN_MM + 2) / TEXT_MM, 10 / HEIGHT_MM, (COLUMN_MM - 4) / TEXT_MM, (HEIGHT_MM - TOPS_MM['width'] - 10) / HEIGHT_MM])
    share, _ = np.histogram(width_at_skin(lesions), WIDTHS_CM, weights=lesions.weight / lesions.weight.sum())
    ax.stairs(share, WIDTHS_CM, fill=True, color=OTHER)
    published = law.CONDITIONS[condition].get('published_widths_cm', dict(widths=[]))['widths']
    ax.plot(published, np.full(len(published), 0.24), 'v', color=MODEL, ms=3.2, clip_on=False)
    ax.set(xlim=(0, 12), ylim=(0, 0.25), xticks=[0, 4, 8, 12], yticks=[], xlabel='Width (cm)')
    ax.spines['left'].set_visible(False)
    if column == 0:
        ax.text(published[-1] + 0.7, 0.24, 'published', va='center')
        ax.text(5.6, 0.07, 'planted', color=GUIDE_TEXT, va='center')


def color_bar(fig, image, row, ticks):
    height = 0.6 * FOOT_CM[1] * FOOT_MM_PER_CM
    top = TOPS_MM[row] + 0.2 * FOOT_CM[1] * FOOT_MM_PER_CM
    bar = fig.colorbar(image, cax=fig.add_axes([(TEXT_MM - RIGHT_MM + 1.5) / TEXT_MM, 1 - (top + height) / HEIGHT_MM, 1.8 / TEXT_MM, height / HEIGHT_MM]), ticks=ticks)
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=1.5, pad=1.5)
    bar.ax.set_yticklabels([f'{tick:+d}'.replace('-', '\N{MINUS SIGN}') if tick else '0' for tick in ticks])


def lesions(out):
    rows = stored_reads(BUILD)
    planted = rows[(rows.dataset == 'INAOE') & (rows.rise_c == RISE)]
    cm, middles = np.median(inaoe_pairs()[1], 0), zone_middles(planted)
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    for column, (condition, name) in enumerate(NAMES.items()):
        of_condition = planted[planted.condition == condition]
        fig.text((LEFT_MM + (column + 0.5) * COLUMN_MM) / TEXT_MM, 1 - 8 / HEIGHT_MM, name, ha='center', va='baseline', fontweight='bold', linespacing=1.1)
        sites_panel(foot_axes(fig, column, 'sites'), condition, middles, cm)
        temp, change, outline, _ = planted_thermogram(typical_lesion(of_condition, condition))
        warmth, changed = foot_axes(fig, column, 'thermogram'), foot_axes(fig, column, 'change')
        mean = (temp - change)[outline].mean()
        images = dict(thermogram=image_map(warmth, temp - mean, outline, cmap='inferno', vmin=-WARMTH_C, vmax=WARMTH_C),
                      change=image_map(changed, change, outline, cmap=CHANGE, vmin=CHANGE_C[0], vmax=CHANGE_C[1]))
        for ax in (warmth, changed):
            centered(ax, *(side * PIXEL_CM for side in temp.shape))
        width_panel(fig, column, condition, of_condition)
    color_bar(fig, images['thermogram'], 'thermogram', [-3, 0, 3])
    color_bar(fig, images['change'], 'change', [-1, 0, 1, 2, 3])
    for (row, top), letter, title in zip(TOPS_MM.items(), 'abcd', ('Sites', 'One foot (\N{DEGREE SIGN}C from its mean)', 'Planted change (\N{DEGREE SIGN}C)', 'Width')):
        fig.text(2.5 / TEXT_MM, 1 - (top + (16 if row != 'width' else 8)) / HEIGHT_MM, f'({letter}) {title}', rotation=90, ha='center', va='center', fontweight='bold')
    save(fig, out, 'fig2_lesions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    lesions(parser.parse_args().out)
