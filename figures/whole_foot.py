"""Figure 7: a foot that is warm as a whole, read alone. A lesion-free foot and a Charcot foot of another person with the same mean temperature
(typical_pair); how warm each lesion-free foot is against what its own pattern leads one to expect, and where the same feet lie with a Charcot lesion at
the site where the condition occurs most, with the thresholds of this reading alone and inside the method; and the share of feet that each reading of the whole foot alarms on by itself, by condition and peak rise. From
results/conditions.json, results/alarm.json and the reported run's lesions.

    uv run python -m figures.whole_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from comparison import conditions, criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.example import BUILD, planted_thermogram
from figures.feet import PIXEL_CM, image_map, under
from figures.style import MM, MODEL, NAMES, OTHER, RULE, TEXT_MM, axes_at, percent, save
from layer.cells import trimmed_outline
from lesions.build import stored_cells

SHOWN_C, AS_EXPECTED_C = 3.0, 0.5      # the Charcot feet's peak rise, and how near to its own pattern the lesion-free foot drawn lies
HEIGHT_MM, TOP_MM, PANEL_MM = 62, 10.5, 37
FOOT_MM, LEVELS_MM, SHARES_MM, SHARE_MM, GAP_MM = 19, (59, 32), 103.5, 20.8, 2.4      # the panels' left edges and widths


def foot_means(reads):
    return np.array([(cells['temp'][0] * cells['mask'][0]).sum() / cells['mask'][0].sum() for cells in (stored_cells(BUILD, foot, reads=[row]) for foot, row in zip(reads.foot, reads.cache_row))])


def typical_pair(free, charcot):
    """The Charcot foot whose rise above its own pattern is nearest to the median, and the lesion-free foot of another person, as warm as its
    pattern leads one to expect, with the nearest mean."""
    warm = charcot.loc[(charcot.one_foot_whole_c - charcot.one_foot_whole_c.median()).abs().idxmin()]
    others = free[(free.unit != warm.unit) & (free.one_foot_whole_c.abs() < AS_EXPECTED_C)]
    return others.loc[(others['mean'] - warm['mean']).abs().idxmin()], warm


def named(fig, name, left):
    fig.text(left / TEXT_MM, 1 - 4.5 / HEIGHT_MM, name, fontweight='bold', fontsize=plt.rcParams['axes.titlesize'])


def pair_panels(fig, free, charcot):
    natural, warm = typical_pair(free, charcot)
    images = []
    for read, name in ((natural, 'Lesion-free'), (warm, NAMES['charcot'].replace('\n', ' '))):
        if name == 'Lesion-free':
            temp, _ = load_foot(read.unit, read.side)
            outline = trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)
        else:
            temp, _, outline, _ = planted_thermogram(read)
        images.append((name, read, temp, outline))
    low, high = np.percentile(np.concatenate([temp[outline] for *_, temp, outline in images]), [1, 99.5])
    for k, (name, read, temp, outline) in enumerate(images):
        ax = axes_at(fig, 2 + k * FOOT_MM, TOP_MM + 2, FOOT_MM - 1, PANEL_MM - 2)
        shown = image_map(ax, temp, outline, cmap='inferno', vmin=low, vmax=high)
        (top, bottom), (left, right) = ((np.flatnonzero(outline.any(axis))[[0, -1]] + [-2, 3]) * PIXEL_CM for axis in (1, 0))
        ax.set(xlim=(left, right), ylim=(bottom, top))
        ax.set_axis_off()
        ax.set_title(name, fontsize=plt.rcParams['legend.fontsize'], pad=2)
        under(ax, f"mean {read['mean']:.1f} °C\nexpected {read['mean'] - read.one_foot_whole_c:.1f} °C")
    bar = fig.colorbar(shown, cax=axes_at(fig, 3 + 2 * FOOT_MM, TOP_MM + 9, 1.6, PANEL_MM - 18), extend='both', extendfrac=0.04)
    bar.ax.set_title('°C', fontsize=plt.rcParams['legend.fontsize'], pad=3)
    named(fig, '(a) Two equally warm feet', 2)


def levels_panel(fig, free, charcot):
    """Every foot's mean over the mean that its own pattern leads one to expect."""
    alone = json.loads(conditions.RESULTS.read_text())['whole_foot_alone']['one_foot_whole_c']['threshold_c']
    in_method = json.loads(C.RESULTS.read_text())['thresholds']['one_foot']['one_foot_whole_c']
    left, width = LEVELS_MM
    ax = axes_at(fig, left, TOP_MM, width, PANEL_MM)
    for reads, color, label in ((free, OTHER, 'lesion-free'), (charcot, RULE, 'Charcot')):
        ax.plot(reads['mean'] - reads.one_foot_whole_c, reads['mean'], 'o', ms=2.2, mew=0, color=color, alpha=0.8, label=label)
    points = ax.legend(loc='lower right', handletextpad=0.1, borderaxespad=0, borderpad=0, markerscale=1.5)
    ends = np.array([20, 37])
    lines = [ax.plot(ends, ends + above, color=MODEL, lw=0.8, ls=style, label=label)[0] for above, style, label in ((in_method, ':', 'alarm in the method'), (alone, '--', 'alarm alone'), (0, '-', 'as expected'))]
    ax.legend(handles=lines, loc='upper left', handlelength=1.8, handletextpad=0.4, borderaxespad=0.4, borderpad=0)
    ax.add_artist(points)
    ax.set(xlim=(24, 36), ylim=(20, 43), xticks=[24, 28, 32, 36], yticks=[20, 24, 28, 32, 36], xlabel='Expected from the pattern (°C)', ylabel='Mean of the foot (°C)')
    named(fig, '(b) Level and pattern', left)


def shares_panels(fig):
    """The share of feet that each reading of the whole foot alarms on by itself, at the rule's alarm rate."""
    record = json.loads(conditions.RESULTS.read_text())['whole_foot']
    for k, (condition, rises) in enumerate(record.items()):
        ax, at = axes_at(fig, SHARES_MM + k * (SHARE_MM + GAP_MM), TOP_MM, SHARE_MM, PANEL_MM), [float(rise) for rise in rises]
        ax.plot(at, [lead['two_foot']['method'] for lead in rises.values()], color=MODEL, lw=1.0, ls=':', label='above the other foot')
        ax.plot(at, [lead['one_foot']['method'] for lead in rises.values()], '-o', color=MODEL, ms=3, lw=1.2, label='above its own pattern')
        ax.plot(at, [lead['one_foot']['best'] for lead in rises.values()], '--s', color=RULE, mfc='white', ms=3, lw=1.0, label='median of six sites')
        ax.set(ylim=(0, 1), xticks=[1, 2, 3, 4], xlabel='Peak rise (°C)' if k == 1 else '')
        ax.set_title(NAMES[condition].replace('\n', ' '), fontsize=plt.rcParams['legend.fontsize'], pad=2)
        percent(ax.yaxis)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel('Feet alarmed on (%)')
    named(fig, '(c) Alarms on the whole foot', SHARES_MM)
    fig.legend(*ax.get_legend_handles_labels(), loc='lower right', bbox_to_anchor=((SHARES_MM + 3 * SHARE_MM + 2 * GAP_MM + 1) / TEXT_MM, 0), ncol=3, handlelength=1.8, columnspacing=1.0, handletextpad=0.4, borderpad=0, borderaxespad=0.1)


def whole_foot(out):
    table = C.tables(BUILD)
    table = table[table.dataset == 'INAOE']
    free, charcot = table[table.read == 'free'].reset_index(drop=True), C.lesion_reads(table, SHOWN_C, condition='charcot')
    charcot = charcot.sort_values('weight', ascending=False, kind='stable').drop_duplicates('foot').reset_index(drop=True)      # the site where most Charcot feet are affected
    free, charcot = (reads.assign(mean=foot_means(reads)) for reads in (free, charcot))
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    pair_panels(fig, free, charcot)
    levels_panel(fig, free, charcot)
    shares_panels(fig)
    save(fig, out, 'fig7_whole_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    whole_foot(parser.parse_args().out)
