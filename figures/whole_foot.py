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
from figures.feet import PIXEL_CM, image_map, round_sided, under
from figures.style import MM, MODEL, NAMES, OTHER, OTHER_READING, RULE, TEXT_MM, axes_at, percent, save
from layer.cells import trimmed_outline
from lesions.build import stored_cells

SHOWN_C, AS_EXPECTED_C = 3.0, 0.5      # the Charcot feet's peak rise, and how near to its own pattern the lesion-free foot drawn lies
HEIGHT_MM, TOP_MM, PANEL_MM = 57, 10.5, 37
FOOT_MM, LEVELS_MM, SHARES_MM, SHARE_MM, GAP_MM = 20, (61, 28), 115, 17.8, 2      # the panels' left edges and widths


def foot_means(reads):
    return np.array([(cells['temp'][0] * cells['mask'][0]).sum() / cells['mask'][0].sum() for cells in (stored_cells(BUILD, foot, reads=[row]) for foot, row in zip(reads.foot, reads.cache_row))])


def typical_pair(free, charcot):
    """The Charcot foot whose rise above its own pattern is nearest to the median, and the lesion-free foot of another person, as warm as its
    pattern leads one to expect, with the nearest mean; both of them round_sided."""
    nearest = lambda reads, apart: next(read for read in map(reads.loc.__getitem__, apart.abs().sort_values(kind='stable').index) if round_sided(read.unit, read.side))
    warm = nearest(charcot, charcot.one_foot_whole_c - charcot.one_foot_whole_c.median())
    others = free[(free.unit != warm.unit) & (free.one_foot_whole_c.abs() < AS_EXPECTED_C)]
    return nearest(others, others['mean'] - warm['mean']), warm


def named(fig, name, left):
    fig.text(left / TEXT_MM, 1 - 4.5 / HEIGHT_MM, name, fontweight='bold', fontsize=plt.rcParams['axes.titlesize'])


def pair_panels(fig, pair):
    images = []
    for read, name in zip(pair, ('Lesion-free', NAMES['charcot'])):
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


def levels_panel(fig, free, charcot, pair):
    """Every foot's mean over the mean that its own pattern leads one to expect, the pair of (a) as larger discs."""
    alone = json.loads(conditions.RESULTS.read_text())['whole_foot_alone']['one_foot_whole_c']['threshold_c']
    in_method = json.loads(C.RESULTS.read_text())['thresholds']['one_foot']['one_foot_whole_c']
    left, width = LEVELS_MM
    ax = axes_at(fig, left, TOP_MM, width, PANEL_MM)
    for reads, color, label in ((free, OTHER, 'lesion-free'), (charcot, RULE, 'Charcot')):
        ax.plot(reads['mean'] - reads.one_foot_whole_c, reads['mean'], 'o', ms=2.2, mew=0, color=color, alpha=0.8, label=label)
    for read, color in zip(pair, (OTHER, RULE)):
        ax.plot(read['mean'] - read.one_foot_whole_c, read['mean'], 'o', ms=4.6, mew=0.9, mfc=color, mec=MODEL, zorder=4)
    ax.legend(loc='lower right', handletextpad=0.1, borderaxespad=0, borderpad=0, markerscale=1.5)
    ends = np.array([24, 34])
    for above, style, name in ((in_method, '-.', 'method’s alarm'), (alone, '--', 'alarm alone'), (0, '-', 'as expected')):
        ax.plot(ends, ends + above, color=MODEL, lw=0.8, ls=style)
        ax.annotate(name, (ends[1], ends[1] + above), xytext=(2, 0), textcoords='offset points', va='center', fontsize=plt.rcParams['legend.fontsize'], annotation_clip=False)
    ax.set(xlim=(24, 34), ylim=(20, 38), xticks=[24, 28, 32], yticks=[20, 24, 28, 32, 36], xlabel='Expected from its pattern (°C)', ylabel='Mean of the foot (°C)')
    named(fig, '(b) Level and pattern', left)


def shares_panels(fig):
    """The share of feet that each reading of the whole foot alarms on by itself, at the rule's alarm rate."""
    record = json.loads(conditions.RESULTS.read_text())['whole_foot']
    for k, (condition, rises) in enumerate(record.items()):
        ax, at = axes_at(fig, SHARES_MM + k * (SHARE_MM + GAP_MM), TOP_MM, SHARE_MM, PANEL_MM), [float(rise) for rise in rises]
        for reading, whose, name, line in (('two_foot', 'method', 'other foot', dict(color=MODEL, **OTHER_READING)), ('one_foot', 'method', 'own pattern', dict(color=MODEL, marker='o', ms=3, lw=1.2)),
                                           ('one_foot', 'best', 'six sites', dict(color=RULE, ls='--', marker='s', mfc='white', ms=3, lw=1.0))):
            ax.plot(at, [lead[reading][whose] for lead in rises.values()], label=name, **line)
        ax.set(ylim=(0, 1), xticks=[1, 2, 3, 4], xlabel='Peak rise (°C)' if k == 1 else '')
        ax.set_title(NAMES[condition], fontsize=plt.rcParams['legend.fontsize'], pad=2)
        percent(ax.yaxis)
        if k:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel('Feet alarmed on (%)')
            ax.legend(loc='lower right', handlelength=1.4, handletextpad=0.4, borderaxespad=0, borderpad=0.1)
    named(fig, '(c) Alarms on the whole foot', SHARES_MM)


def whole_foot(out):
    table = C.tables(BUILD)
    table = table[table.dataset == 'INAOE']
    free, charcot = table[table.read == 'free'].reset_index(drop=True), C.lesion_reads(table, SHOWN_C, condition='charcot')
    charcot = charcot.sort_values('weight', ascending=False, kind='stable').drop_duplicates('foot').reset_index(drop=True)      # the site where most Charcot feet are affected
    free, charcot = (reads.assign(mean=foot_means(reads)) for reads in (free, charcot))
    fig = plt.figure(figsize=(TEXT_MM * MM, HEIGHT_MM * MM), layout='none')
    pair = typical_pair(free, charcot)
    pair_panels(fig, pair)
    levels_panel(fig, free, charcot, pair)
    shares_panels(fig)
    save(fig, out, 'fig7_whole_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    whole_foot(parser.parse_args().out)
