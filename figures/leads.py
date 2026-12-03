"""Figures 2 to 4: the model's located sensitivity and its difference from its best rule by peak rise, by alarm rate and by
region of the foot, from results/located.json.

    uv run python -m figures.leads [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from comparison.criteria import ALARM_RATE, RULES
from comparison.located import RESULTS
from detectors.rules import RULE_DEGC
from figures.style import GUIDE_TEXT, MM, MODEL, OTHER, RULE, SEPARATOR, TEXT_MM, ZERO, difference_marks, group_heading, percent, save
from lesions.build import RISE

LOCATED = json.loads(RESULTS.read_text())
MARGINS = LOCATED['margins']
REGIONS = {'toes': 'Toes', 'heads': 'Metatarsal heads', 'midfoot': 'Midfoot', 'heel': 'Heel', 'ulcer sites': 'Ulcer-weighted'}
GUIDELINE = '0.25'     # the six-site rule as the guideline reads it, between the other forms' gray and the best form
LEGEND = dict(frameon=True, framealpha=1, facecolor='white', edgecolor='none', handlelength=2.8, borderaxespad=0.2)    # opaque over a guide line


def curves(leads):
    """{quantity: its values over the given comparisons}."""
    return {k: np.array([lead['all'][k] for lead in leads]) for k in ('method', 'best', 'gap', 'low', 'high')}


def comparison_panels(fig, grid, column, x, lead, forms, title, rule_label, xlabel, tick_labels, guide, guide_label, form_label=None, guideline=None):
    """One comparison in a column of two axes: above, the located sensitivity of the model, of the best rule (the
    point estimate's rule at each x, dashed) and of every rule of the reading (thin gray, the best under the dashed
    line), keyed by marker and line style so that it reads in grayscale, with the guideline's own rule (guideline: its values
    and label) labeled under its end; below, the paired difference with its 95 % interval; on both, a guide at the
    comparison the paper states."""
    sensitivity, difference = fig.add_subplot(grid[0, column]), fig.add_subplot(grid[1, column])
    form_lines = [sensitivity.plot(x, form, color=OTHER, lw=0.6, zorder=1, label=form_label)[0] for form in forms]
    if guideline is not None:
        sensitivity.plot(x, guideline[0], '-^', color=GUIDELINE, mfc='white', ms=3, lw=0.8, zorder=2)
        sensitivity.annotate(guideline[1], (x[-1], guideline[0][-1]), xytext=(0, -20), textcoords='offset points', color=GUIDELINE,
                             fontsize=plt.rcParams['legend.fontsize'], ha='right', va='top')
    rule_line, = sensitivity.plot(x, lead['best'], '--s', color=RULE, mfc='white', ms=3.2, lw=1.0, zorder=2, label=rule_label)
    model_line, = sensitivity.plot(x, lead['method'], '-o', color=MODEL, ms=3.2, lw=1.2, zorder=3, label='model')
    key = sensitivity.legend(handles=[*form_lines[:1], rule_line, model_line], loc='upper left', **LEGEND)    # the top right holds the curves' ends
    sensitivity.set_ylim(0, 1)
    sensitivity.set_ylabel('Located sensitivity (%)' if column == 0 else '')
    sensitivity.set_title(title, loc='left', fontweight='bold')
    sensitivity.set_xticks(x)
    sensitivity.tick_params(labelbottom=False)

    difference.axhline(0, color=ZERO, lw=0.8, zorder=1)
    difference_marks(difference, lead['gap'], x, lead['low'], lead['high'], vertical=True)
    difference.set_ylim(-0.1, 0.45)
    difference.set_ylabel('Difference (points)' if column == 0 else '')
    difference.set_xlabel(xlabel)
    difference.set_xticks(x, tick_labels)
    percent(sensitivity.yaxis, difference.yaxis)

    fig.canvas.draw()
    box = key.get_window_extent().transformed(sensitivity.transAxes.inverted())
    guide_x = sensitivity.transLimits.transform((guide, 0))[0]
    sensitivity.axvline(guide, ymax=box.y0 - 0.02 if box.x0 <= guide_x <= box.x1 else 1, color=SEPARATOR, lw=0.6, ls=':', zorder=0)    # stops under the key
    difference.axvline(guide, color=SEPARATOR, lw=0.6, ls=':', zorder=0)
    right_side = guide_x < 0.7    # the label beside the guide, on the side with room, under the curves
    sensitivity.annotate(guide_label, (guide, 0.015), xytext=(4 if right_side else -4, 0), textcoords='offset points', color=GUIDE_TEXT,
                         fontsize=plt.rcParams['legend.fontsize'], ha='left' if right_side else 'right', va='bottom')
    return sensitivity


def by_rise(out):
    rises = LOCATED['by_rise']
    x = np.array([float(rise) for rise in rises])
    fig = plt.figure(figsize=(TEXT_MM * MM, 92 * MM))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.1, 1])
    for column, (reading, title, rule_label, form_label) in enumerate([('two_foot', '(a) Both feet', 'best form of the rule', 'each form of the rule'),
                                                                       ('one_foot', '(b) Other foot hidden', 'best one-foot rule', 'each one-foot rule')]):
        forms = [np.array([rises[rise]['located'][rule] for rise in rises]) for rule in RULES[reading]]
        guideline = ([rises[rise]['located']['literal'] for rise in rises], f'six-site rule at {RULE_DEGC} °C') if reading == 'two_foot' else None
        comparison_panels(fig, grid, column, x, curves([rises[rise][reading] for rise in rises]), forms, title, rule_label,
                          'Peak rise of the lesion (°C)', [f'{rise:g}' for rise in x], RISE, 'main comparison', form_label, guideline)
    fig.align_ylabels()
    save(fig, out, 'fig2_by_rise')


def by_alarm_rate(out):
    rates = LOCATED['by_alarm_rate']
    x = np.array([float(rate) for rate in rates])
    fig = plt.figure(figsize=(TEXT_MM * MM, 88 * MM))
    grid = fig.add_gridspec(2, 2, height_ratios=[2.1, 1])
    for column, (reading, title, rule_label) in enumerate([('two_foot', '(a) Both feet', 'best form of the rule'),
                                                           ('one_foot', '(b) Other foot hidden', 'best one-foot rule')]):
        sensitivity = comparison_panels(fig, grid, column, x, curves([rates[rate][reading] for rate in rates]), [], title, rule_label,
                                        'Alarm rate (%)', [f'{100 * rate:.0f}' for rate in x], ALARM_RATE, '2.2 °C rule\u2019s alarm rate')
        sensitivity.set_ylim(0, 0.7)    # headroom over the model's value at the rule's alarm rate (60 % two-foot)
        sensitivity.set_yticks([0, 0.2, 0.4, 0.6])
    fig.align_ylabels()
    save(fig, out, 'fig3_by_alarm_rate')


def by_region(out):
    """(a), (b): located by region with the paired difference, against the best rule of each region. (c), (d): each detector's
    value at the lesion beside lesion-free people's largest on the whole sole, as its margin over its threshold in
    lesion-free IQRs, the rule being the best over the whole sole."""
    at_rise = LOCATED['by_rise'][f'{RISE:g}']
    leads = {'(a) Lesions located': (at_rise['two_foot'], 'best form of the rule in the region'),
             '(b) Lesions located': (at_rise['one_foot'], 'best one-foot rule in the region')}
    margins = {'(c) Values at the lesion': (MARGINS['two_foot'], MARGINS['tolerant'], 'tolerant form'),
               '(d) Values at the lesion': (MARGINS['one_foot'], MARGINS['one_hottest'], 'foot\u2019s maximum')}
    height_mm = 122
    fig = plt.figure(figsize=(TEXT_MM * MM, height_mm * MM))
    fig.get_layout_engine().set(hspace=0.09, rect=(0, 0, 1, 1 - 7 / height_mm))    # a line between the rows; the top 7 mm for the heads
    grid = fig.add_gridspec(2, 5, width_ratios=[1.25, 0.8, 0.22, 1.25, 0.8], height_ratios=[1, 0.95])    # column 2 parts (a) from (b)
    legend_size = plt.rcParams['legend.fontsize']

    y = np.array([5.4, 4.4, 3.4, 2.4, 1.0])    # the ulcer-weighted summary set apart from the four regions
    heads = []
    above = dict(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, handlelength=1.8, columnspacing=1.6, frameon=False,
                 borderaxespad=0.2)    # a key line between title and axes
    title_pad = 16    # pt, the key line's room
    for column, (title, (lead, rule_label)) in zip((0, 3), leads.items()):
        sensitivity, difference = fig.add_subplot(grid[0, column]), fig.add_subplot(grid[0, column + 1])
        method = np.array([lead[g]['method'] for g in REGIONS])
        best = np.array([lead[g]['best'] for g in REGIONS])
        sensitivity.plot(best, y, 's', color=RULE, mfc='white', ms=3.6, zorder=2, label=rule_label)
        sensitivity.plot(method, y, 'o', color=MODEL, ms=3.6, zorder=3, label='model')
        sensitivity.legend(**above).set_in_layout(False)
        heads.append((sensitivity, difference))
        sensitivity.set_yticks(y, REGIONS.values() if column == 0 else [''] * len(REGIONS))
        sensitivity.set_ylim(0.4, 6.0)
        sensitivity.set_xlim(0, 0.8)
        sensitivity.set_xlabel('Located sensitivity (%)')
        sensitivity.set_title(title, loc='left', fontweight='bold', pad=title_pad)

        gap = np.array([lead[g]['gap'] for g in REGIONS])
        low, high = np.array([lead[g]['low'] for g in REGIONS]), np.array([lead[g]['high'] for g in REGIONS])
        difference.axvline(0, color=ZERO, lw=0.8)
        difference_marks(difference, gap, y, low, high, vertical=False)
        difference.set_yticks(y, [''] * len(REGIONS))
        difference.set_ylim(0.4, 6.0)
        difference.set_xlim(-0.1, 0.6)
        difference.set_xticks([0, 0.2, 0.4])
        difference.set_xlabel('Difference (points)')
        difference.spines['left'].set_visible(False)    # the zero line is the panel's vertical
        difference.tick_params(axis='y', length=0)
        percent(sensitivity.xaxis, difference.xaxis)
        for ax in (sensitivity, difference):
            ax.axhline(1.7, color=OTHER, lw=0.5)

    rows = {'Lesion-free, whole sole': None} | {name: key for key, name in REGIONS.items() if key != 'ulcer sites'}
    row_y = np.array([5.6, 4.0, 3.0, 2.0, 1.0])    # the lesion-free reference set apart from the lesions by region
    for column, (title, (model, rule, rule_label)) in zip((0, 3), margins.items()):
        ax = fig.add_subplot(grid[1, column:column + 2])
        handles = []
        for offset, detector, color, marker, alpha, label in ((0.15, rule, RULE, 's', 0.6, rule_label),
                                                               (-0.15, model, MODEL, 'o', 0.45, 'model')):
            bar_color = alpha * np.array(to_rgb(color)) + 1 - alpha    # the interquartile bar
            median = dict(mfc='white' if marker == 's' else color, mec=color)
            for yy, region in zip(row_y, rows.values()):
                q5, q25, q50, q75, q95 = (detector['lesion_free'] if region is None else detector['regions'][region])['quantiles']
                ax.hlines(yy + offset, q25, q75, color=bar_color, lw=2.2, zorder=1)
                ax.plot(q50, yy + offset, marker, ms=3.4, zorder=2, **median)
            handles.append(plt.Line2D([], [], color=bar_color, lw=2.2, marker=marker, ms=3.4, label=label, **median))
        ax.legend(handles=handles, **above).set_in_layout(False)
        ax.axvline(0, color=SEPARATOR, lw=0.6, ls=':', zorder=0)
        ax.axhline(4.8, color=OTHER, lw=0.5)
        ax.text(0.06, 6.25, 'threshold', color=GUIDE_TEXT, fontsize=legend_size, ha='left', va='center')
        ax.set_ylim(0.5, 6.5)
        ax.set_xlim(-1.5, 2.0)
        ax.set_xticks([-1, 0, 1, 2])
        ax.set_yticks(row_y, list(rows) if column == 0 else [''] * len(rows))
        ax.set_xlabel('Margin over the threshold (lesion-free IQR)')
        ax.set_title(title, loc='left', fontweight='bold', pad=title_pad)
    fig.canvas.draw()
    fig.set_layout_engine('none')    # the panels stay where the layout put them; the heads go in the space it left
    for (first, second), heading in zip(heads, ('Both feet', 'Other foot hidden')):
        group_heading(fig, first, second, heading, above_mm=11.2)
    save(fig, out, 'fig4_by_region')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    out = parser.parse_args().out
    by_rise(out)
    by_alarm_rate(out)
    by_region(out)
