"""Figure 6: planted 2 °C pre-ulcerative lesions on eight people's feet, and what the best one-foot rule and the model read of them with one foot
(shown_lesions). The weights read the lesions' cells again and the lesions are planted again on the native pixels, so the figure needs the reported run
and INAOE's thermograms. What the other figures need of a case is here too.

    uv run python -m figures.article.example [--out <dir>]
"""
import argparse
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patheffects import withStroke

from alarm.net import READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets
from comparison import criteria as C
from comparison.performance.rivals import scored_reads
from data.layer.atlas import cell_points
from data.layer.cells import INAOE_FIT_PIXEL_MM, person_folds, reading_region, trimmed_outline
from data.sets.inaoe import MM_PER_CSV_PIXEL, REPORTED, load_foot
from detectors.rules import foot_sites
from figures.feet import cell_xy, cells_grid, close_to_foot, computed, lesion_ring, round_sided, thermogram
from figures.style import MM, TEXT_MM, canvas, color_bar, save, text_at, tile_at
from lesions.planting.build import SEEDS, planted_lesion, stored_cells
from lesions.planting.placement import foot_frame, lesion_center
from lesions.simulation import law

BUILD = REPORTED / 'test'
PLACES = dict(hallux='Hallux', MTH1='1st head', MTH3_4='3rd–4th head', MTH5='5th head', midfoot_lateral='Midfoot', heel='Heel')
OTHER_PLACES = dict(toes2_5='Lesser toes', MTH2='2nd head', MTH1='1st head', MTH3_4='3rd–4th head', MTH5='5th head', midfoot_central='Midfoot')      # of a lesion that the model does not locate
NOT_LOCATED, MISSED = 'Not localized', 2      # the heading of the lesions that the model does not locate and how many are drawn, beside one located at every place
GROUPS = {'Localized by the model': (0, 6), NOT_LOCATED: (6, 8)}      # the first tile under each heading and the one after the last
EXAMPLE = 'DM055_F'
# People with diabetes whose outlines show the toes.
TOES_SHOWN = {5, 8, 12, 13, 23, 24, 25, 30, 32, 34, 36, 41, 43, 56, 57, 78, 91, 93, 95, 102, 104, 105, 110, 114, 118, 121}
ROWS = dict(thermogram='Thermogram', one_itr='Best unilateral rule', one_foot='Model')
OVER_MEAN = dict(low=-5, high=5)                  # degC, of a thermogram over the foot's mean, as in every figure
FULL = 1.5                                        # thresholds, the bright end of a detector's map
ALARM = dict(marker='+', ls='none', ms=4.4, mew=0.9, color='black', path_effects=[withStroke(linewidth=1.9, foreground='white')])
LEFT_MM, TOP_MM, TILE_MM, GAP_MM, GROUP_MM = 4.5, 9.4, (19.1, 29), 0.4, 1.6


def case_cells(lesion):
    """A lesion's cells as the build holds them."""
    return {name: values[0] for name, values in stored_cells(BUILD, lesion.foot, reads=[lesion.cache_row]).items()}


def case_planes(lesion, cells, reading='one_foot'):
    """What the model reads of a lesion's cells, and the nets that read it, those of the fold that holds its person out."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    fold = person_folds()[lesion.foot]
    return foot_planes(cells['temp'][None], cells['mask'][None], cells['ref_temp'], cells['ref_mask'], cells['cm'], populations[fold], READINGS[reading]), nets[fold]


def six_sites(lesion, cells):
    """The cells of the six sites on a lesion's foot: how far each lies above the coolest of those inside the part that is read, and 0 at one outside it."""
    lesion_free_temp, _ = load_foot(lesion.unit, lesion.side)
    sites = tuple(np.transpose(list(foot_sites(lesion_free_temp, lesion_free_temp > 0, MM_PER_CSV_PIXEL, INAOE_FIT_PIXEL_MM).values())))
    out = np.full(cells['mask'].shape, np.nan)
    read, temps = reading_region(cells['mask'])[sites], cells['temp'][sites]
    out[sites] = np.where(read, temps - temps[read].min(), 0)
    return out


def model_map(lesion, cells):
    planes, nets = case_planes(lesion, cells)
    return alarm_map(nets, planes)[0]


MAPS = dict(one_itr=six_sites, one_foot=model_map)


def planted_thermogram(lesion):
    """The thermogram of a foot of the build with a row's lesion planted as lesions.planting.build plants it, its temperature change there, the
    foot's outline and the planted center."""
    temp, _ = load_foot(lesion.unit, lesion.side)
    frame = foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL)
    center, _, solution = planted_lesion(lesion.condition, lesion.zone, int(lesion.k), SEEDS['INAOE'], lesion.foot, temp, temp > 0, frame, MM_PER_CSV_PIXEL)
    own, of_foot = law.at_rise(solution, lesion.rise_c)
    change = solution['cooling'] + own + of_foot
    return temp + change, change, trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL), center


def shown_lesions(table):
    """{place: lesions}: of the lesions that the model locates there, the one whose output lies nearest to their median, and of all the lesions that it
    does not locate, the two nearest to theirs, each on a foot that shows its toes and is not cut by its image, of a person not drawn yet."""
    lesions, free = C.lesion_reads(table), C.free_units(table)
    located, drawn, people = C.located_by(free, lesions, ['one_foot'])['one_foot'], {}, set()
    for place, of_place in [*((name, located & (lesions.zone == zone)) for zone, name in PLACES.items()), (NOT_LOCATED, ~located)]:
        shown, drawn[place] = lesions[of_place], []
        for at in (shown.one_foot - shown.one_foot.median()).abs().sort_values(kind='stable').index:
            lesion = shown.loc[at]
            if len(drawn[place]) < (MISSED if place == NOT_LOCATED else 1) and int(lesion.unit[2:5]) in TOES_SHOWN and lesion.unit not in people and round_sided(lesion.unit, lesion.side):
                drawn[place].append(lesion)
                people.add(lesion.unit)
    return drawn


def example_lesion(table):
    """The lesion of the figures that show one: of EXAMPLE's at its metatarsal heads that the model locates with one foot, the one whose output lies
    nearest to the median of all located there."""
    lesions = C.lesion_reads(table)
    located = C.located_by(C.free_units(table), lesions, ['one_foot'])['one_foot'] & lesions.zone.isin(['MTH1', 'MTH3_4', 'MTH5'])
    return lesions.loc[(lesions.one_foot - lesions.one_foot[located].median()).abs()[located & (lesions.unit == EXAMPLE)].idxmin()]


def thermogram_tile(ax, lesion, cells, limits=OVER_MEAN):
    """A planted lesion's thermogram over the foot's mean, with the circle around the lesion; returns the drawn image, the foot and its extent."""
    image, _, outline, _ = planted_thermogram(lesion)
    points, extent = cells_grid(cell_points(outline, INAOE_FIT_PIXEL_MM), cells['cm'])
    shown, foot = thermogram(ax, image - image[outline].mean(), outline, points, extent, **limits)
    close_to_foot(ax, foot, extent)
    lesion_ring(ax, np.array(cell_xy(lesion_center(cells['zone']), cells['cm'])))
    return shown, foot, extent


def detector_tile(ax, detector, values, thresholds, cells, foot, extent):
    """A detector's map of the whole foot in units of its threshold, with a cross where it alarms in the part that is read; returns the drawn image."""
    values = values / thresholds[detector]
    if detector == 'one_itr':
        shown = computed(ax, np.where(cells['mask'], 0.0, np.nan), foot, extent, FULL)
        sites = np.argwhere(np.isfinite(values))
        ax.scatter(*cell_xy(sites.T, cells['cm']), c=values[tuple(sites.T)], s=32, cmap=shown.cmap, norm=shown.norm, ec='#8c8c8c', lw=0.5)
    else:
        shown = computed(ax, np.where(cells['mask'], values, np.nan), foot, extent, FULL)
    read = np.where(scored_region(cells['mask'], cells['ref_mask'], detector == 'two_foot') & np.isfinite(values), values, -np.inf)
    highest = np.unravel_index(read.argmax(), read.shape)
    if read[highest] >= 1:
        ax.plot(*cell_xy(highest, cells['cm']), **ALARM)
    close_to_foot(ax, foot, extent)
    return shown


def example(out):
    table = scored_reads(BUILD, BUILD / 'scores')
    free, shown = C.free_units(table), {}
    thresholds = {detector: C.detector_thresholds(free, detector)[detector] for detector in MAPS}
    width, height = TILE_MM
    fig = canvas(TEXT_MM, TOP_MM + len(ROWS) * (height + GAP_MM) + 1)
    right = LEFT_MM
    for place, lesions in shown_lesions(table).items():
        left = right + (place == NOT_LOCATED) * GROUP_MM
        for lesion in lesions:
            text_at(fig, left + width / 2, TOP_MM - 1.4, place if place != NOT_LOCATED else {**PLACES, **OTHER_PLACES}[lesion.zone], ha='center')
            left += width + GAP_MM
            cells = case_cells(lesion)
            tiles = {row: tile_at(fig, right + (place == NOT_LOCATED) * GROUP_MM, TOP_MM + r * (height + GAP_MM), width, height) for r, row in enumerate(ROWS)}
            shown['thermogram'], foot, extent = thermogram_tile(tiles['thermogram'], lesion, cells)
            for detector, read in MAPS.items():
                shown[detector] = detector_tile(tiles[detector], detector, read(lesion, cells), thresholds, cells, foot, extent)
                lesion_ring(tiles[detector], np.array(cell_xy(lesion_center(cells['zone']), cells['cm'])))
            right += width + GAP_MM
    for name, (first, after) in GROUPS.items():
        start, end = (LEFT_MM + tile * (width + GAP_MM) + (name == NOT_LOCATED) * GROUP_MM + inwards for tile, inwards in ((first, 1), (after, -1 - GAP_MM)))
        text_at(fig, (start + end) / 2, 3, name, ha='center')
        fig.add_artist(Line2D([start / TEXT_MM, end / TEXT_MM], [1 - 4 * MM / fig.get_figheight()] * 2, color='black', lw=0.5))
    for r, name in enumerate(ROWS.values()):
        text_at(fig, LEFT_MM - 1.3, TOP_MM + r * (height + GAP_MM) + height / 2, name, ha='right', va='center', rotation=90)
    right += GROUP_MM + 1
    color_bar(fig, shown['thermogram'], right, TOP_MM + 1.5, height - 3, [-4, -2, 0, 2, 4], '°C', apart=5.6)
    color_bar(fig, shown['one_foot'], right, TOP_MM + height + GAP_MM + 1.5, 2 * height + GAP_MM - 3, [0, 0.5, 1, 1.5], 'Output / threshold', apart=5.6)
    save(fig, out, 'fig6_example')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    example(parser.parse_args().out)
