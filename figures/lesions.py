"""Figure 3: one planted lesion of each of the six conditions at RISE: how far it warms the tissue, on a section across the foot through its center, how far
it warms the skin, and the thermogram with it. The lesions are planted again on the native pixels, so the figure needs the reported run and INAOE's
thermograms.

    uv run python -m figures.lesions [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Rectangle

from comparison.located import width_at_skin
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, close_to_foot, pixel_grid, point_at, round_sided, thermogram
from figures.style import NAMES, TEXT_MM, THERMAL, axes_at, canvas, color_bar, letter_at, save, text_at, tile_at
from figures.tissue import ACROSS_MM, DEPTHS_MM, section
from layer.atlas import GRID
from layer.cells import inaoe_pairs
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_reads
from lesions.placement import TOE_ZONES, foot_frame

WARMING, OVER_MEAN = dict(low=0, high=3), dict(low=-5, high=6)                # degC, what the lesion adds and the foot over its mean
SKIN_MM, FAT_MM = 2.1, dict(forefoot=12.1, heel=19.1)      # how deep the skin and the fat reach
LAYERS, BONE_MM = dict(Skin=1.0, Fat=7, Muscle=18), 21.6   # the names of the tissue and how deep they are written beside the last section, and the bone's in the heel's
SECTION = (64, 24)                                         # the width and the depth in mm of a section
LENGTH_CM = (18, 21)                                       # of the feet drawn
LEFT_MM, PITCH_MM, PANEL_MM = 12, 25.4, 23.4
TOPS_MM, HEIGHTS_MM = (8, 38, 70), (20, 30, 30)


def typical_lesion(lesions, condition, drawn_people):
    """Off the toes of a round_sided foot of LENGTH_CM, at one of the condition's common sites, with a wound and a warming of
    the whole foot where most of its lesions have them, the lesion whose width and whose share of the whole foot are nearest to the condition's medians,
    of a person not drawn yet."""
    most = lambda values: (values > 0) == ((values > 0).mean() > 0.5)
    shares = {zone: share for zone, share in law.sites(condition).items() if zone not in TOE_ZONES}
    common = lesions.zone.isin([zone for zone, share in shares.items() if share >= 0.5 * max(shares.values())])
    length = GRID[0] * inaoe_pairs()[1][lesions.foot, 0]
    apart = lambda values: ((values - values.median()) / max(values.std(), 1e-6)) ** 2
    drawn = common & ~lesions.unit.isin(drawn_people) & most(lesions.wound_cm) & most(lesions.whole_foot) & (length >= LENGTH_CM[0]) & (length <= LENGTH_CM[1])
    nearest = (apart(width_at_skin(lesions)) + apart(lesions.whole_foot))[drawn].sort_values(kind='stable').index
    return next(lesion for lesion in map(lesions.loc.__getitem__, nearest) if round_sided(lesion.unit, lesion.side))


def section_panel(ax, row):
    """The tissue under a lesion, cut across the foot through its center: its warming, with a contour every 0.5 degC, the lower borders of the skin
    and the fat, the inflamed tissue, and the callus or the wound."""
    temp, _ = load_foot(row.unit, row.side)
    _, lesion, _ = planted_lesion(row.condition, row.zone, int(row.k), SEEDS['INAOE'], row.foot, temp, temp > 0, foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL), MM_PER_CSV_PIXEL)
    warming, inflamed = section(lesion, float(temp[temp > 0].mean()), RISE)
    across, depths = ACROSS_MM, DEPTHS_MM - lesion['callus_mm']      # below the skin
    callus, wound = lesion['callus_mm'] * np.clip(2.5 * (1 - (2 * across / max(10 * lesion['callus_cm'], 1)) ** 2), 0, 1), 10 * lesion['wound_cm']
    crater = np.where(abs(across) < wound / 2, 2 * (1 - (2 * across / max(wound, 1)) ** 4), 0)
    shown = ax.imshow(warming, extent=(across[0], across[-1], depths[-1], depths[0]), interpolation='bicubic', aspect='auto', cmap=THERMAL, vmin=WARMING['low'], vmax=WARMING['high'])
    ax.contour(across, depths, warming, levels=np.arange(0.5, 3, 0.5), colors='white', linewidths=0.35)
    for depth in (SKIN_MM, FAT_MM[lesion['sole']]):
        ax.axhline(depth, color='white', lw=0.6, ls=(0, (4, 2)))
    width, middle = np.ptp(across[inflamed > 0.5 * inflamed.max()]), lesion['depth_mm']
    ax.add_patch(Rectangle((-width / 2, middle - lesion['thick_mm'] / 2), width, lesion['thick_mm'], fc='none', ec='white', lw=0.9))
    ax.fill_between(across, crater, -5, color='white', lw=0, zorder=2)
    ax.fill_between(across, -callus, 0, color='#8c8c8c', lw=0, zorder=3)
    ax.plot(across, crater - callus, color='black', lw=0.6, zorder=4)
    if lesion['sole'] == 'heel':
        ax.text(-SECTION[0] / 2 + 6, BONE_MM, 'Bone', color='white', va='center')
    ax.set(xlim=(-SECTION[0] / 2, SECTION[0] / 2), ylim=(SECTION[1], -2.5), xticks=[-20, 0, 20], yticks=[0, 10, 20])
    ax.tick_params(top=False, right=False, color='white')
    ax.spines['top'].set_visible(False)
    return shown


def foot_tile(ax, image, outline, center, low, high, edge=False):
    points, extent = pixel_grid(image.shape)
    shown, foot = thermogram(ax, image, outline, points, extent, low, high, edge)
    close_to_foot(ax, foot, extent)
    point_at(ax, (np.array(center[::-1]) + 0.5) * PIXEL_CM)
    return shown


def lesions(out):
    rows = stored_reads(BUILD)
    planted, people = rows[(rows.dataset == 'INAOE') & (rows.rise_c == RISE)], []
    fig = canvas(TEXT_MM, TOPS_MM[-1] + HEIGHTS_MM[-1])
    for column, (condition, name) in enumerate(NAMES.items()):
        lesion, left = typical_lesion(planted[planted.condition == condition], condition, people), LEFT_MM + column * PITCH_MM
        people.append(lesion.unit)
        for k, line in enumerate(reversed(name.replace('tive inf', 'tive\ninf').split('\n'))):
            text_at(fig, left + PANEL_MM / 2, TOPS_MM[0] - 1.6 - 3.1 * k, line, ha='center')
        ax = axes_at(fig, left, TOPS_MM[0], PANEL_MM, HEIGHTS_MM[0])
        warming = section_panel(ax, lesion)
        if column == 0:
            ax.set_ylabel('Depth (mm)')
        else:
            ax.set_yticklabels([])
        image, change, outline, center = planted_thermogram(lesion)
        skin, whole = (tile_at(fig, left, top, PANEL_MM, height) for top, height in zip(TOPS_MM[1:], HEIGHTS_MM[1:]))
        foot_tile(skin, change, outline, center, **WARMING, edge=True)
        over_mean = foot_tile(whole, image - (image - change)[outline].mean(), outline, center, **OVER_MEAN)
    for layer, depth in LAYERS.items():
        ax.text(SECTION[0] / 2 + 2, depth, layer, va='center')
    text_at(fig, LEFT_MM + (5 * PITCH_MM + PANEL_MM) / 2, TOPS_MM[0] + HEIGHTS_MM[0] + 7.2, 'Distance across the foot (mm)', ha='center')
    right = left + PANEL_MM + 1.4
    color_bar(fig, warming, right, TOPS_MM[1], HEIGHTS_MM[1], [0, 1, 2, 3], '°C')
    color_bar(fig, over_mean, right, TOPS_MM[2], HEIGHTS_MM[2], [-4, -2, 0, 2, 4], '°C')
    for top, letter in zip(TOPS_MM, 'abc'):
        letter_at(fig, 0, top + 2.6, letter)
    save(fig, out, 'fig3_lesions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    lesions(parser.parse_args().out)
