"""Figure 4: what the model locates with one foot beside the best one-foot rule, by the lesion's peak rise, by the alarm rate and by its place on
the sole, from results/located.json.

    uv run python -m figures.one_foot [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon

from comparison.criteria import ALARM_RATE
from comparison.located import RESULTS
from figures.feet import mean_sole
from figures.style import FEET, GUIDE, INK, MODEL, MODEL_LINE, RULE, RULE_LINE, TEXT_MM, axes_at, band, canvas, named, percent, save, text_at
from layer.atlas import GRID
from layer.cells import inaoe_pairs
from lesions.build import RISE

SHARES = {name: LinearSegmentedColormap.from_list(name, colors) for name, colors in dict(rule=['#f4f8fb', '#b7cee0', '#5f8fba', '#1f4868'], model=['#fdf7f2', '#f3c3a5', '#d9663f', '#8f2317']).items()}
FULL = 0.8                  # the share at the maps' dark end
# The regions of the sole, as (row, column) corners in shares of its length and width, cut by the mean sole's outline, and where each share is written.
REGIONS = dict(hallux=([(-0.1, -0.1), (-0.1, 0.43), (0.16, 0.43), (0.215, -0.1)], (0.105, 0.26)),
               lesser_toes=([(-0.1, 0.43), (-0.1, 1.1), (0.265, 1.1), (0.16, 0.43)], (0.125, 0.645)),
               heads=([(0.215, -0.1), (0.16, 0.43), (0.265, 1.1), (0.46, 1.1), (0.385, -0.1)], (0.30, 0.47)),
               midfoot=([(0.385, -0.1), (0.46, 1.1), (0.74, 1.1), (0.74, -0.1)], (0.57, 0.53)),
               heel=([(0.74, -0.1), (0.74, 1.1), (1.1, 1.1), (1.1, -0.1)], (0.87, 0.49)))
HEIGHT_MM, TOP_MM, PANEL_MM = 59, 7, 41
CURVES_MM = dict(rise=(13, 47), rate=(69, 47))      # the left edge and the width of the panels of curves
SOLES_MM = (128, 152)


def curves_panel(fig, place, x, leads, both_feet, labels, xlabel, at):
    """The located share of both by what the x axis holds, with the best rule of both feet as a thin line, and the main comparison's value as a vertical line."""
    ax = axes_at(fig, CURVES_MM[place][0], TOP_MM, CURVES_MM[place][1], PANEL_MM)
    ax.axvline(at, color=GUIDE, lw=0.9, zorder=0)
    for whose, color in (('method', MODEL), ('best', RULE)):
        band(ax, x, [lead[f'{whose}_ends'] for lead in leads], color)
    ax.plot(x, [lead['method'] for lead in leads], label='model', **MODEL_LINE)
    ax.plot(x, [lead['best'] for lead in leads], label='best one-foot rule', **RULE_LINE)
    ax.plot(x, [lead['best'] for lead in both_feet], label='best rule, both feet', color=RULE, lw=1.2, ls=':', zorder=2)
    ax.set(ylim=(0, 1), yticks=np.linspace(0, 1, 6), xlabel=xlabel)
    ax.set_xticks(x, labels)
    percent(ax.yaxis)
    return ax


def sole_panel(fig, left, cm, shares, name, color):
    """The located share of each region of the sole, written on it."""
    length, width = np.array(GRID) * cm
    ax = axes_at(fig, left, TOP_MM, PANEL_MM * width / length, PANEL_MM, frame=False)
    sole = mean_sole(ax, cm, fc='none', ec=INK, lw=1.1, zorder=3, clip_on=False)
    for region, (corners, (row, col)) in REGIONS.items():
        patch = ax.add_patch(Polygon([(c * width, r * length) for r, c in corners], fc=SHARES[name](shares[region] / FULL), ec=INK, lw=0.7))
        patch.set_clip_path(sole)
        ax.text(col * width, row * length, f'{100 * shares[region]:.0f}', ha='center', va='center', color='white' if shares[region] > 0.4 else INK, zorder=4)
    ax.set(xlim=(0, width), ylim=(length, 0))
    text_at(fig, left + PANEL_MM * width / length / 2, TOP_MM + PANEL_MM + 4.2, name, ha='center', color=color, fontweight='bold')
    return ax


def one_foot(out):
    located, cm = json.loads(RESULTS.read_text()), np.median(inaoe_pairs()[1], 0)
    (rises, rises_both), (rates, rates_both) = ([{float(at): of[reading]['all'] for at, of in located[by].items()} for reading in FEET] for by in ('by_rise', 'by_alarm_rate'))
    fig = canvas(TEXT_MM, HEIGHT_MM)
    ax = curves_panel(fig, 'rise', list(rises), rises.values(), rises_both.values(), [f'{rise:g}' for rise in rises], 'Peak rise of the lesion (°C)', RISE)
    ax.set_ylabel('Lesions located (%)')
    ax = curves_panel(fig, 'rate', list(rates), rates.values(), rates_both.values(), [f'{100 * rate:.0f}' for rate in rates], 'Alarm rate (%)', ALARM_RATE)
    ax.tick_params(labelleft=False)
    ax.legend(loc='upper left', bbox_to_anchor=(0.02, 1.02), borderaxespad=0, handlelength=2.2, labelspacing=0.35)
    of_region = located['by_rise'][f'{RISE:g}']['one_foot']
    for left, whose, name, color in zip(SOLES_MM, ('best', 'method'), ('rule', 'model'), (RULE, MODEL)):
        sole_panel(fig, left, cm, {region: of_region[region][whose] for region in REGIONS}, name, color)
    for left, letter, name in ((0.5, 'a', 'By peak rise'), (CURVES_MM['rate'][0] - 2, 'b', 'By alarm rate'), (SOLES_MM[0] - 2, 'c', 'By region (%)')):
        named(fig, left, 3.5, letter, name)
    save(fig, out, 'fig4_one_foot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    one_foot(parser.parse_args().out)
