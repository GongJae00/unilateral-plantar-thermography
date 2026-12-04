"""Figure 2: the planted lesions of six conditions at RISE. For each, where on the sole it is planted, one typical lesion on a person's
thermogram and the change it makes there, and how wide the warmth of all of them is beside the widths on published thermograms. The
lesions are planted again on the native pixels, so the figure needs the reported run and INAOE's thermograms.

    uv run python -m figures.lesions [--out <dir>]
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from comparison.located import width_at_skin
from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, cell_xy, credit_circle, image_map, mean_sole, round_sided
from figures.style import GUIDE_TEXT, MM, MODEL, NAMES, OTHER, RULE, TEXT_MM, ZERO, axes_at, percent, save
from layer.atlas import GRID
from layer.cells import inaoe_pairs
from lesions import law
from lesions.build import RISE, stored_cells, stored_reads
from lesions.placement import TOE_ZONES, lesion_center

WARMTH = dict(cmap='RdBu_r', vmin=-3, vmax=3)     # of the thermograms, from the foot's mean, and of the change, so that a lesion is seen beside what feet vary by
FOOT_MM_PER_CM, FOOT_CM = 1.45, (13.0, 21.5)      # the print scale and the canvas of every foot
LENGTH_CM = (18, 21)          # of the feet drawn
WIDTHS_CM = np.arange(0, 12.1, 0.5)
SHARE_CM, MIDDLE_FEET = 3.6, 20     # the side of the square whose area is a share of 1
HEIGHT_MM, LEFT_MM, RIGHT_MM = 147, 8, 13
COLUMN_MM = (TEXT_MM - LEFT_MM - RIGHT_MM) / len(NAMES)
TOPS_MM = dict(sites=12, thermogram=48.5, change=84.5, width=122)      # of each row, below the figure's top
ROWS = dict(sites='(a) Sites planted', thermogram='(b) One foot with its lesion, minus the foot’s mean', change='(c) Change planted on that foot', width='(d) Width at the skin')


def typical_lesion(lesions, condition):
    """Off the toes of a round_sided foot of LENGTH_CM, at one of the condition's common sites, with a wound and a warming of the whole foot where
    most of its lesions have them, the lesion whose width and whose share of the whole foot are nearest to the condition's medians."""
    most = lambda values: (values > 0) == ((values > 0).mean() > 0.5)
    shares = {zone: share for zone, share in law.sites(condition).items() if zone not in TOE_ZONES}
    common = lesions.zone.isin([zone for zone, share in shares.items() if share >= 0.5 * max(shares.values())])
    length = GRID[0] * inaoe_pairs()[1][lesions.foot, 0]
    apart = lambda values: ((values - values.median()) / max(values.std(), 1e-6)) ** 2
    drawn = common & most(lesions.wound_cm) & most(lesions.whole_foot) & (length >= LENGTH_CM[0]) & (length <= LENGTH_CM[1])
    nearest = (apart(width_at_skin(lesions)) + apart(lesions.whole_foot))[drawn].sort_values(kind='stable').index
    return next(lesion for lesion in map(lesions.loc.__getitem__, nearest) if round_sided(lesion.unit, lesion.side))


def foot_axes(fig, column, row):
    width, height = (side * FOOT_MM_PER_CM for side in FOOT_CM)
    ax = axes_at(fig, LEFT_MM + column * COLUMN_MM + (COLUMN_MM - width) / 2, TOPS_MM[row], width, height)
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


def share_disc(ax, middle, share):
    """A disc with the area of a share of the condition's lesions."""
    ax.add_patch(Circle(middle, SHARE_CM * np.sqrt(share / np.pi), fc=RULE, ec='white', lw=0.4, alpha=0.85))


def sites_panel(ax, condition, middles, cm):
    mean_sole(ax, cm, fc='#f1efea', ec=ZERO, lw=0.5)
    for zone, share in law.sites(condition).items():
        share_disc(ax, middles[zone] * cm[::-1], share)
    centered(ax, *np.array(GRID) * cm)


def width_panel(fig, column, condition, lesions):
    ax = axes_at(fig, LEFT_MM + column * COLUMN_MM + 2, TOPS_MM['width'], COLUMN_MM - 4, HEIGHT_MM - TOPS_MM['width'] - 9)
    share, _ = np.histogram(width_at_skin(lesions), WIDTHS_CM, weights=lesions.weight / lesions.weight.sum())
    ax.stairs(share, WIDTHS_CM, fill=True, color=OTHER)
    published = law.CONDITIONS[condition].get('published_widths_cm', dict(widths=[]))['widths']
    ax.plot(published, np.full(len(published), 0.24), 'v', color=MODEL, ms=3.2, clip_on=False)
    ax.set(xlim=(0, 12), ylim=(0, 0.25), xticks=[0, 4, 8, 12], yticks=[])
    if column:
        ax.spines['left'].set_visible(False)
    else:
        ax.set(yticks=[0, 0.1, 0.2], ylabel='Lesions (%)')
        percent(ax.yaxis)
        ax.text(5.6, 0.07, 'planted', color=GUIDE_TEXT, va='center')
    if column == 0 or not published:
        ax.text(published[-1] + 0.7 if published else 6, 0.24, 'published' if published else 'none published', ha='left' if published else 'center', va='center')


def sites_key(fig):
    """The discs of two shares, beside the row of sites."""
    ax = axes_at(fig, TEXT_MM - RIGHT_MM, TOPS_MM['sites'], RIGHT_MM, FOOT_CM[1] * FOOT_MM_PER_CM)
    ax.axis('off')
    for middle, share in (9, 0.4), (12.5, 0.1):
        share_disc(ax, (2.2, middle), share)
        ax.text(4.1, middle, f'{100 * share:.0f}%', va='center', fontsize=plt.rcParams['legend.fontsize'])
    ax.set(xlim=(0, RIGHT_MM / FOOT_MM_PER_CM), ylim=(FOOT_CM[1], 0))


def lesions(out):
    rows = stored_reads(BUILD)
    planted = rows[(rows.dataset == 'INAOE') & (rows.rise_c == RISE)]
    cm, middles = np.median(inaoe_pairs()[1], 0), zone_middles(planted)
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    for column, (condition, name) in enumerate(NAMES.items()):
        of_condition = planted[planted.condition == condition]
        fig.text((LEFT_MM + (column + 0.5) * COLUMN_MM) / TEXT_MM, 1 - 4 / HEIGHT_MM, name.replace(' inf', '\ninf'), ha='center', va='center', fontweight='bold', linespacing=1.1)
        sites_panel(foot_axes(fig, column, 'sites'), condition, middles, cm)
        temp, change, outline, center = planted_thermogram(typical_lesion(of_condition, condition))
        for row, shown in (('thermogram', temp - (temp - change)[outline].mean()), ('change', change)):
            ax = foot_axes(fig, column, row)
            warmth = image_map(ax, shown, outline, **WARMTH)
            credit_circle(ax, cell_xy(center, (PIXEL_CM, PIXEL_CM)))
            centered(ax, *(side * PIXEL_CM for side in temp.shape))
        width_panel(fig, column, condition, of_condition)
    sites_key(fig)
    middle = (TOPS_MM['thermogram'] + TOPS_MM['change'] + FOOT_CM[1] * FOOT_MM_PER_CM) / 2
    bar = fig.colorbar(warmth, cax=axes_at(fig, TEXT_MM - RIGHT_MM + 2, middle - 18, 1.8, 36), extend='both', extendfrac=0.04, ticks=[-2, 0, 2])
    bar.ax.set_yticklabels(['\N{MINUS SIGN}2', '0', '+2'])
    bar.ax.set_title('\N{DEGREE SIGN}C', fontsize=plt.rcParams['legend.fontsize'], pad=4)
    for row, name in ROWS.items():
        fig.text(0, 1 - (TOPS_MM[row] - 1.5) / HEIGHT_MM, name, va='bottom', fontweight='bold')
    fig.text((LEFT_MM + len(NAMES) * COLUMN_MM / 2) / TEXT_MM, 0.5 / HEIGHT_MM, 'Width (cm)', ha='center', va='bottom')
    save(fig, out, 'fig2_lesions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    lesions(parser.parse_args().out)
