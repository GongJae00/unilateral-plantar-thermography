"""Figure 3: what one planted lesion of each of the six conditions at RISE adds to the temperature of the tissue and of the skin, and where on
the sole each condition's lesions are planted. The lesions are planted again on the native pixels, so the figure needs the reported run and
INAOE's thermograms.

    uv run python -m figures.lesions [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch

from comparison.located import width_at_skin
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, cell_xy, credit_circle, image_map, mean_sole, round_sided
from figures.style import INK, NAMES, SLATE, TEXT_MM, axes_at, canvas, color_bar, save, text_at
from figures.tissue import ACROSS_MM, DEPTHS_MM, section
from layer.atlas import GRID
from layer.cells import inaoe_pairs
from lesions import law
from lesions.build import RISE, SEEDS, planted_lesion, stored_cells, stored_reads
from lesions.placement import TOE_ZONES, foot_frame, lesion_center

WARMING = dict(cmap=LinearSegmentedColormap.from_list('warming', ['#fffaf2', '#fbd9a8', '#f08c4b', '#c8442b', '#6d1420']), vmin=0, vmax=3)
CALLUS = '#c9a66b'
SKIN_CM, FAT_CM, SECTION_CM = 0.21, dict(forefoot=1.21, heel=1.91), (6.6, 2.4)      # how deep the skin and the fat reach; a section's width and depth
LAYERS = dict(skin=0.1, fat=0.7, muscle=1.8)      # the names of the tissue and how deep they are written beside the first section
LENGTH_CM = (18, 21)          # of the feet drawn
SHARE_CM, SMALLEST_CM, MIDDLE_FEET = 3.8, 0.3, 20     # the side of the square whose area is a share of 1, the smallest disc's radius
KEY = (0.1, 0.4)              # the shares of the discs beside the sites
LEFT_MM, PITCH_MM, PANEL_MM = 17, 24.6, 23
FOOT_CM = (13.6, 21.6)        # what every foot's panel shows
TOPS_MM, HEIGHTS_MM = dict(tissue=9.5, skin=31.5, sites=70.5), dict(tissue=19.2, skin=36.5, sites=28)
HEIGHT_MM = 99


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
    """The tissue under a lesion, cut across the foot through its center: its warming, the inflamed tissue, the lower borders of the skin and the
    fat, and the callus or the wound on it. Depth is drawn twice as large as width."""
    temp, _ = load_foot(row.unit, row.side)
    _, lesion, _ = planted_lesion(row.condition, row.zone, int(row.k), SEEDS['INAOE'], row.foot, temp, temp > 0, foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL), MM_PER_CSV_PIXEL)
    warming, inflamed = section(lesion, float(temp[temp > 0].mean()), RISE)
    across, half = ACROSS_MM / 10, SECTION_CM[0] / 2
    callus, wound = lesion['callus_mm'] / 10 * np.clip(2.5 * (1 - (2 * across / max(lesion['callus_cm'], 0.1)) ** 2), 0, 1), lesion['wound_cm']
    crater = np.where(abs(across) < wound / 2, 0.2 * (1 - (2 * across / max(wound, 0.1)) ** 4), 0)
    shown = ax.imshow(warming, extent=(across[0], across[-1], DEPTHS_MM[-1] / 10, -lesion['callus_mm'] / 10), interpolation='bicubic', aspect='auto', **WARMING)
    ax.fill_between(across, crater, -1, color='white', lw=0, zorder=2)
    ax.fill_between(across, -callus, 0, color=CALLUS, lw=0, zorder=3)
    for depth in (SKIN_CM, FAT_CM[lesion['sole']]):
        ax.plot(across, np.maximum(depth + 0 * across, crater), color=INK, lw=0.6, ls=(0, (4, 2)), zorder=1)
    width, middle = np.ptp(across[inflamed > 0.5 * inflamed.max()]), lesion['depth_mm'] / 10
    ax.add_patch(FancyBboxPatch((-width / 2, middle - lesion['thick_mm'] / 20), width, lesion['thick_mm'] / 10, boxstyle='round,pad=0,rounding_size=0.14',
                                mutation_aspect=0.9, fc='none', ec=INK, lw=1.0, zorder=1.5))
    ax.plot(across, crater - callus, color=INK, lw=1.2, zorder=4)
    ax.set(xlim=(-half, half), ylim=(SECTION_CM[1], -0.22))
    ax.set_axis_off()
    return shown


def beside_sections(fig):
    """The names of the tissue beside the first section."""
    for name, depth in LAYERS.items():
        text_at(fig, LEFT_MM - 1, TOPS_MM['tissue'] + HEIGHTS_MM['tissue'] * (depth + 0.22) / (SECTION_CM[1] + 0.22), name, ha='right', va='center')


def shares_key(fig, left, cm):
    """Two discs of sites_panel with their shares."""
    per_cm = HEIGHTS_MM['sites'] / (GRID[0] * cm[0] + 0.6)
    for k, share in enumerate(KEY):
        radius = per_cm * SHARE_CM * np.sqrt(share / np.pi)
        ax = axes_at(fig, left - 2.4, TOPS_MM['sites'] + 8 + 7 * k, 5, 5, frame=False)
        ax.add_patch(Circle((2.5, 2.5), radius, fc=SLATE, lw=0))
        ax.set(xlim=(0, 5), ylim=(0, 5))
        text_at(fig, left + 3.2, TOPS_MM['sites'] + 10.5 + 7 * k, f'{100 * share:.0f}%', va='center')


def zone_middles(lesions):
    """{zone: the (column, row) on the cells around which its lesions lie}, the mean over MIDDLE_FEET feet."""
    centers = {zone: [] for zone in lesions.zone.unique()}
    for foot, of_foot in list(lesions.groupby('foot'))[:MIDDLE_FEET]:
        zones = stored_cells(BUILD, foot)['zone']
        for zone, row in zip(of_foot.zone, of_foot.cache_row):
            centers[zone].append(lesion_center(zones[row]))
    return {zone: np.mean(cells, 0)[::-1] + 0.5 for zone, cells in centers.items()}


def sites_panel(ax, condition, middles, cm):
    """Discs on the mean sole whose areas are the shares of the condition's lesions planted there."""
    mean_sole(ax, cm, fc='#f3efe8', ec='none')
    for zone, share in sorted(law.sites(condition).items(), key=lambda site: -site[1]):
        ax.add_patch(Circle(middles[zone] * cm[::-1], max(SHARE_CM * np.sqrt(share / np.pi), SMALLEST_CM), fc=SLATE, ec='white', lw=0.6))
    mean_sole(ax, cm, fc='none', ec=INK, lw=0.7, zorder=3)
    rows, cols = np.array(GRID) * cm
    ax.set(xlim=(-0.3, cols + 0.3), ylim=(rows + 0.3, -0.3), aspect='equal')


def lesions(out):
    rows = stored_reads(BUILD)
    planted = rows[(rows.dataset == 'INAOE') & (rows.rise_c == RISE)]
    cm, middles = np.median(inaoe_pairs()[1], 0), zone_middles(planted)
    fig, people = canvas(TEXT_MM, HEIGHT_MM), []
    for column, (condition, name) in enumerate(NAMES.items()):
        of_condition, left = planted[planted.condition == condition], LEFT_MM + column * PITCH_MM
        at = lambda row: axes_at(fig, left, TOPS_MM[row], PANEL_MM, HEIGHTS_MM[row], frame=False)
        for k, line in enumerate(reversed(name.replace('tive inf', 'tive\ninf').replace('tissue inj', 'tissue\ninj').split('\n'))):
            text_at(fig, left + PANEL_MM / 2, 6.5 - 3.3 * k, line, ha='center', fontweight='bold')
        lesion = typical_lesion(of_condition, condition, people)
        people.append(lesion.unit)
        section_panel(at('tissue'), lesion)
        if condition == 'deep_injury':
            fig.axes[-1].text(-SECTION_CM[0] / 2 + 0.15, 2.17, 'bone', va='center')
        _, change, outline, center = planted_thermogram(lesion)
        ax, (height, width) = at('skin'), (side * PIXEL_CM for side in change.shape)
        warming = image_map(ax, change, outline, **WARMING)
        credit_circle(ax, cell_xy(center, (PIXEL_CM, PIXEL_CM)))
        ax.set(xlim=(width / 2 - FOOT_CM[0] / 2, width / 2 + FOOT_CM[0] / 2), ylim=(height / 2 + FOOT_CM[1] / 2, height / 2 - FOOT_CM[1] / 2))
        sites_panel(at('sites'), condition, middles, cm)
    beside_sections(fig)
    for row, letter, name in (('tissue', 'a', 'Tissue'), ('skin', 'b', 'Skin'), ('sites', 'c', 'Sites')):
        text_at(fig, 3.3, TOPS_MM[row] + HEIGHTS_MM[row] / 2, f'({letter}) {name}', rotation=90, ha='center', va='center', fontweight='bold')
    right = LEFT_MM + 6 * PITCH_MM + 1
    color_bar(fig, warming, right, TOPS_MM['tissue'] + 14, 30, [0, 1, 2, 3], '°C', extend='max')
    shares_key(fig, right - 1.7, cm)
    save(fig, out, 'fig3_lesions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    lesions(parser.parse_args().out)
