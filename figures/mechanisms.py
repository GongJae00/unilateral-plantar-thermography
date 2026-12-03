"""Figure 6: lesions drawn after six conditions that warm the feet of people with diabetes: the temperature change each one
plants, on a typical lesion, and the model's located sensitivity beside its best rule's, from results/mechanisms.json. The
lesions are planted again on the native pixels, so the figure needs the reported run's rows and INAOE's thermograms.

    uv run python -m figures.mechanisms [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

from comparison import criteria as C
from comparison.mechanisms import RESULTS
from data.inaoe import MM_PER_CSV_PIXEL, REPORTED, load_foot
from figures.style import MM, MODEL, OTHER, RULE, TEXT_MM, ZERO, difference_marks, group_heading, percent, save
from lesions.build import LAWS, RISE, planted_lesion, stored_reads
from lesions.mechanisms import LAW
from lesions.placement import foot_frame

MECHANISMS = LAW['mechanisms']
NAMES = dict(pre_ulcer=('Pre-ulcerative inflammation', 'some under callus'), deep_injury=('Deep tissue injury', 'next to the bone'),
             ulcer=('Open ulcer', 'warm rim, cooler bed'), infection=('Infection', 'cooler bed, whole foot warmer'),
             osteomyelitis=('Osteomyelitis', 'cooler bed, whole foot warmer'), charcot=('Charcot changes', 'whole foot warmer'))
CHANGE = LinearSegmentedColormap.from_list('change', [(0, '#2c6fb0'), (1 / 3, '#f4f3ef'), (2 / 3, '#f0a35e'), (1, '#b2301d')])    # zero at a third of -1 to 2 degC
HEIGHT_MM = 118
PIXEL_CM = MM_PER_CSV_PIXEL / 10


def typical_lesions():
    """{mechanism: one of its lesions}: off the toes, at one of the mechanism's common sites, with the wound bed and the warming of
    the whole foot that most of its lesions have, and without callus or a broader warm area, the one nearest to its laws' median
    diameters, on a foot without a pixel inside it that takes no heat."""
    lesions = stored_reads(REPORTED / 'mechanisms').query('read == "lesion" and amplitude == @RISE and callus_mm == 0 and field_ratio == 0')
    off_median = lambda diameters, law: abs(np.log(diameters / law['median'])) / np.log(law['gsd'])
    chosen = {}
    for mechanism, law in MECHANISMS.items():
        common = [zone for zone, share in law['zones'].items() if share >= max(law['zones'].values()) / 2 and zone not in ('hallux', 'toes2_5')]
        of_mechanism = lesions[(lesions.mechanism == mechanism) & lesions.zone.isin(common) & ((lesions.co_ratio > 0) | (law['co_warming']['p'] < 0.5))]
        distance = off_median(of_mechanism.diameter_cm, law['diameter_cm'])
        if 'wound_bed' in law:
            of_mechanism = of_mechanism[of_mechanism.bed_diameter_cm > 0]
            distance = distance + off_median(of_mechanism.bed_diameter_cm, law['wound_bed']['diameter_cm'])
        chosen[mechanism] = next(row for row in of_mechanism.loc[distance.dropna().sort_values().index].itertuples() if heats_whole(row))
    return chosen


def heats_whole(lesion):
    temp, _ = load_foot(lesion.unit, lesion.side)
    tissue = foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL)['tissue']
    return (ndimage.binary_fill_holes(tissue) == tissue).all()


def planted_change(lesion):
    """The temperature change the lesion plants at RISE, toes left and the medial side up as INAOE stores both feet, NaN off the
    tissue that takes its heat, and that tissue, both with a margin."""
    temp, _ = load_foot(lesion.unit, lesion.side)
    frame = foot_frame(temp, temp > 0, MM_PER_CSV_PIXEL)
    _, warming, cooling = planted_lesion(LAWS['mechanisms'], lesion.foot, lesion.zone, int(lesion.k), temp, temp > 0, MM_PER_CSV_PIXEL, frame)
    tissue = frame['tissue']
    change = np.where(tissue, cooling + RISE * warming, np.nan)
    rows, cols = np.nonzero(tissue)
    crop = np.s_[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return [np.pad(image[crop], 3, constant_values=off).T for image, off in ((change, np.nan), (tissue, False))]


def conditions(out):
    record = json.loads(RESULTS.read_text())['located']
    lesions = typical_lesions()
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    top, bottom = 13, 15
    row_mm = (HEIGHT_MM - top - bottom) / len(NAMES)
    box = lambda left, width, low, height: fig.add_axes([left / TEXT_MM, low / HEIGHT_MM, width / TEXT_MM, height / HEIGHT_MM])
    y = np.arange(len(NAMES))[::-1] + 0.5

    for row, (mechanism, (name, form)) in enumerate(NAMES.items()):
        low = HEIGHT_MM - top - (row + 1) * row_mm
        law = MECHANISMS[mechanism]
        diameter = law['wound_bed']['diameter_cm']['median'] + np.mean(law['wound_bed']['rim_width_cm']) if law['kind'] == 'ring' else law['diameter_cm']['median']
        middle = (low + row_mm / 2) / HEIGHT_MM
        fig.text(0, middle + 3.4 / HEIGHT_MM, name, va='center')
        fig.text(0, middle - 1.9 / HEIGHT_MM, f'{diameter:.1f} cm across\n{form}', va='center', fontsize=7, linespacing=1.25)
        change, tissue = planted_change(lesions[mechanism])
        ax = box(36, 31, low + 0.5, row_mm - 1)
        extent = (0, tissue.shape[1] * PIXEL_CM, tissue.shape[0] * PIXEL_CM, 0)
        shown = ax.imshow(change, cmap=CHANGE, vmin=-1, vmax=2, extent=extent, interpolation='antialiased')
        ax.contour(ndimage.gaussian_filter(tissue.astype(float), 1), levels=[0.5], colors=ZERO, linewidths=0.5, extent=extent, origin='upper')
        ax.set_axis_off()

    heads = []
    for left, reading, rule_label in ((76, 'two_foot', 'best form of the rule'), (128, 'one_foot', 'best one-foot rule')):
        sensitivity, difference = box(left, 25, bottom, HEIGHT_MM - top - bottom), box(left + 27.5, 18, bottom, HEIGHT_MM - top - bottom)
        values = {k: np.array([record[reading][m][k] for m in NAMES]) for k in ('method', 'best', 'gap', 'low', 'high')}
        sensitivity.plot(values['best'], y, 's', color=RULE, mfc='white', ms=3.6, zorder=2, label=rule_label)
        sensitivity.plot(values['method'], y, 'o', color=MODEL, ms=3.6, zorder=3, label='model')
        sensitivity.set(xlim=(0, 0.8), xticks=[0, 0.2, 0.4, 0.6, 0.8], xlabel='Located\nsensitivity (%)')
        difference.axvline(0, color=ZERO, lw=0.8)
        difference_marks(difference, values['gap'], y, values['low'], values['high'], vertical=False)
        difference.set(xlim=(-0.1, 0.5), xticks=[0, 0.2, 0.4], xlabel='Difference\n(points)')
        percent(sensitivity.xaxis, difference.xaxis)
        for ax in (sensitivity, difference):
            ax.set(ylim=(0, len(NAMES)), yticks=[])
            ax.axhline(3, color=OTHER, lw=0.5)
        difference.spines['left'].set_visible(False)
        sensitivity.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.2, columnspacing=1.2, borderaxespad=0.2)
        heads.append((sensitivity, difference))
    for (first, second), heading in zip(heads, ('(b) Both feet', '(c) Other foot hidden')):
        group_heading(fig, first, second, heading, above_mm=6.5)
    fig.add_artist(plt.Line2D([0, 67 / TEXT_MM], [(bottom + 3 * row_mm) / HEIGHT_MM] * 2, color=OTHER, lw=0.5))
    y_head = fig.axes[-1].get_position().y1 + 6.5 / HEIGHT_MM
    fig.add_artist(plt.Line2D([0, 67 / TEXT_MM], [y_head - 0.8 / HEIGHT_MM] * 2, color=MODEL, lw=0.6))
    fig.text(33.5 / TEXT_MM, y_head, f'(a) Planted lesions at {RISE:g} °C', ha='center', va='bottom', fontweight='bold')
    bar = fig.colorbar(shown, cax=box(39, 25, bottom - 4.4, 1.8), orientation='horizontal', ticks=[-1, 0, 1, 2])
    bar.set_label('Temperature change (°C)')
    save(fig, out, 'fig6_by_condition')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    conditions(parser.parse_args().out)
