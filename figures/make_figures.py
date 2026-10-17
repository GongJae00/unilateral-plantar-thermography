"""Paper figures. Numbers come from results/*.json; the method figure also reads one control foot and its stored
hotspot-free predictions. Captions live in the manuscript, so the images carry panel letters, axes and legends only.

    python -m figures.make_figures
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.patches import Ellipse
from scipy import ndimage
from scipy.interpolate import griddata

from data.inaoe import load
from detection import hotspots as H
from detection.alarms import EROSION_PX, S5, alarm_region, local_maxima, neighbours
from detection.insert import hotspot_profiles, site_centre
from detection.zmap import centre_table, fit_null, zscore
from detection.footprint import unit_shape
from mechanism.forward_filter import SEED, cache_dir
from mechanism.influence import RING_CM
from reference.crossfit import EXPERIMENTS
from reference.holes import REPO, holes, lattice

matplotlib.use('Agg')

OUT = REPO / 'figures'
RESULTS = {name: json.loads((REPO / f'results/{name}.json').read_text()) for name in ['detection', 'mechanism']}
CENSOR = max(S5['hotspots']['amplitude_degC'])

INK, MUTED, FAINT, GRID = '#1d1d1f', '#5f6368', '#b9bec5', '#e6e8eb'
C_D, C_C, C_REF, C_RULE, C_SITE, C_TOL, C_SINGLE = '#1b4f8f', '#6f9fd8', '#8c8c8c', '#b5352b', '#e08a4f', '#d9776b', '#7d6aa6'
C_LINEAR, C_FILTER = '#c08a2b', '#2e8b6e'
COLUMN, PAGE = 3.5, 7.2   # inches: column and text width of the two-column journal layout (252 and 522 pt)

WINDOWS_FONTS = Path('/mnt/c/Windows/Fonts')   # Arial is not shipped with WSL; register it where the host has it
for name in ['arial.ttf', 'arialbd.ttf']:
    if (WINDOWS_FONTS / name).exists():
        font_manager.fontManager.addfont(str(WINDOWS_FONTS / name))

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.linewidth': 0.7, 'lines.linewidth': 1.4, 'lines.markersize': 4, 'axes.spines.top': False,
    'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'axes.unicode_minus': True,
})


def value(v):
    """A stored MDA, with values above the largest amplitude drawn at that amplitude."""
    return CENSOR if isinstance(v, str) else v


def letter(ax, k, x=-0.02, y=1.02):
    ax.text(x, y, f'({"abcdefgh"[k]})', transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, fontweight='bold')


def save(fig, name):
    # No creation date in the PDF, so that a rerun reproduces the file byte for byte.
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=0.02, metadata={'CreationDate': None})
    fig.savefig(OUT / f'{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.02, facecolor='white')
    plt.close(fig)


def foot_image(ax, img, lo, hi, row_cm, col_cm, cmap='inferno', scale_bar=False):
    """A foot on the common grid with its per-foot aspect, no axes; optionally a 2 cm scale bar."""
    im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
    ax.set_aspect(row_cm / col_cm)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylim(140, -2), ax.set_xlim(-2, 50)
    if scale_bar:
        bar = 2.0 / col_cm
        ax.plot([0, bar], [132, 132], color=INK, lw=1.4, solid_capstyle='butt')
        ax.text(bar + 2, 132, '2 cm', ha='left', va='center', fontsize=7)
    return im


def horizontal_colorbar(fig, im, rect, label, ticks):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=ticks)
    cb.set_label(label, fontsize=7.5, labelpad=2)
    cb.ax.tick_params(labelsize=7.5, width=0.5, length=2, pad=1.5)
    cb.outline.set_linewidth(0.4)


def method_figure():
    """One control foot: target, registered contralateral, a hole and its context, an inserted hotspot with its
    detection zone, and the two-foot U-Net's hotspot-free z-map."""
    pairs, scale = load()
    null = dict(np.load(EXPERIMENTS / 's5/null_maps.npz'))
    at = centre_table(pairs, scale, null)
    fit = fit_null(null['target'], null, at, null['group'][null['foot']] == 'CG')
    i = np.where(pairs['group'] == 'CG')[0][3]
    row_cm, col_cm = scale[i]
    mask, ref_mask = pairs['mask'][i], pairs['ref_mask'][i]
    target = np.where(mask, pairs['temp'][i], np.nan)
    contralateral = np.where(ref_mask, pairs['ref_temp'][i], np.nan)
    lo, hi = np.nanpercentile(np.concatenate([target[mask], contralateral[ref_mask]]), [1, 99])
    hi += 1.0   # room for the inserted hotspot on the shared colour scale

    rows, cols = np.where(mask & ref_mask)
    points = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])
    target_point = (np.median(rows) - 20, np.median(cols))
    centre = tuple(int(v) for v in points[np.argmin(np.hypot(points[:, 0] - target_point[0], points[:, 1] - target_point[1]))])
    radius = 2.5
    rr, cc = np.mgrid[:128, :48]
    hole = holes(mask, [centre], radius, row_cm, col_cm)[0]

    profile = H.surface_profile(1.0, 3.0, 'forefoot')
    h = H.insert(np.zeros(mask.shape), centre, 1.0, profile, row_cm, col_cm) * mask
    with_hotspot = np.where(mask, pairs['temp'][i] + 2.0 * h, np.nan)
    half = H.fwhm_cm(profile) / 2

    k = np.where(null['foot'] == i)[0]
    sub = {key: v[k] for key, v in at.items()}
    z = zscore(fit, ('d', 'learned'), null['target'][k], {key: null[key][k] for key in ['d_mean', 'd_var', 'd_df']}, sub)
    top = pd.DataFrame(dict(row=null['row'][k], col=null['col'][k], z=z)).groupby(['row', 'col']).z.max().reset_index()
    region = alarm_region(mask, ref_mask, EROSION_PX)
    zmap = np.where(region, griddata(top[['row', 'col']].to_numpy(), top.z.to_numpy(), (rr, cc), method='linear'), np.nan)

    fig, axes = plt.subplots(1, 5, figsize=(PAGE, 3.0))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    titles = ['Target foot', 'Contralateral,\nregistered', 'Hole and\ncontext', 'Inserted\nhotspot', 'z map']
    im = foot_image(axes[0], target, lo, hi, row_cm, col_cm, scale_bar=True)
    foot_image(axes[1], contralateral, lo, hi, row_cm, col_cm)
    foot_image(axes[2], np.where(hole, np.nan, target), lo, hi, row_cm, col_cm)
    axes[2].add_patch(Ellipse((centre[1], centre[0]), 2 * radius / col_cm, 2 * radius / row_cm, fill=False, ec=C_C, lw=1.0))
    axes[2].plot(centre[1], centre[0], '+', color=C_C, ms=5, mew=1.0)
    foot_image(axes[3], with_hotspot, lo, hi, row_cm, col_cm)
    axes[3].add_patch(Ellipse((centre[1], centre[0]), 2 * half / col_cm, 2 * half / row_cm, fill=False, ec='white', lw=0.8, ls=(0, (2, 1.5))))
    axes[4].imshow(np.where(mask, 1.0, np.nan), cmap='Greys', vmin=0, vmax=8, interpolation='nearest')
    zm = foot_image(axes[4], zmap, -4, 4, row_cm, col_cm, cmap='RdBu_r')
    for n, (ax, title) in enumerate(zip(axes, titles)):
        ax.set_title(f'({"abcde"[n]}) {title}', fontsize=7.5, pad=3, va='bottom')
    x0, x1 = axes[0].get_position().x0, axes[3].get_position().x1
    horizontal_colorbar(fig, im, [x0 + 0.15 * (x1 - x0), 0.1, 0.7 * (x1 - x0), 0.03], 'Temperature (\u00b0C)', [26, 28, 30])
    p4 = axes[4].get_position()
    horizontal_colorbar(fig, zm, [p4.x0 + 0.1 * p4.width, 0.1, 0.8 * p4.width, 0.03], 'z', [-4, -2, 0, 2, 4])
    save(fig, 'fig_method')


def cross_section(ax, size, radius, title):
    """A hotspot from a source of the given size at 3 mm in cross-section through a hole of the given radius: the two
    0.5 cm rings outside the edge with the two-foot U-Net's influence on them, and the share of the hotspot the U-Net
    absorbs at the hole centre (measured, median over control feet and sites)."""
    mech = RESULTS['mechanism']
    rings = list(mech['influence']['d']['ring_profile'][f'{radius:g}'].values())
    absorbed = mech['kriging']['d']['absorbed'][f'{size}cm'][f'{radius:g}']['unet_measured']
    absorbed_pct = round(100 * absorbed)   # the two labels add to 100 %
    x = np.linspace(-4.5, 4.5, 721)
    profile = H.surface_profile(float(size), 3.0, 'forefoot')
    h = np.interp(np.abs(x), H.RADIUS_M * 100, profile / profile[0])
    ax.axvspan(-radius, radius, color=GRID, lw=0)
    ax.text(0, 1.2, 'hole', ha='center', va='center', fontsize=7, color=MUTED)
    for n, k in enumerate([int(round(radius / 0.5)), int(round(radius / 0.5)) + 1]):
        weight = rings[k]
        for side in [-1, 1]:
            lo, hi = sorted([side * 0.5 * k, side * 0.5 * (k + 1)])
            ax.axvspan(lo, hi, color=C_C if weight > 0 else C_TOL, alpha=0.28, lw=0)
        ax.text(0.5 * k + 0.25, 1.23 - 0.12 * n, f'{weight:+.2f}'.replace('-', '\u2212'), ha='left' if n else 'center',
                va='center', fontsize=7, color=C_D if weight > 0 else C_RULE)
    ax.plot(x, h, color=C_RULE, lw=1.4)
    ax.plot([-radius * 0.8, radius * 0.8], [absorbed, absorbed], color=C_D, lw=1.2, ls=(0, (3, 1.5)))
    ax.annotate('', xy=(0, absorbed), xytext=(0, 0), arrowprops=dict(arrowstyle='<->', color=C_D, lw=0.8, shrinkA=0, shrinkB=0))
    ax.annotate('', xy=(0, 1), xytext=(0, absorbed), arrowprops=dict(arrowstyle='<->', color=C_RULE, lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(4.4, 0.95, f'retained {100 - absorbed_pct}%', fontsize=7, color=C_RULE, va='center', ha='right')
    ax.text(4.4, 0.83, f'absorbed {absorbed_pct}%', fontsize=7, color=C_D, va='center', ha='right')
    ax.set_xlim(-4.5, 4.5), ax.set_ylim(0, 1.3), ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel('Distance from the hole centre (cm)')
    ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    ax.set_title(title, fontsize=7.5, pad=3, loc='left')


def geometry_figure():
    """(a, b) A 1 cm and a 3 cm source at 3 mm in cross-section through a 1.5 cm hole. (c) On the control foot of the
    method figure, the change of the two-foot U-Net's residual at every 2.5 cm hole per degree of a 3 cm hotspot at the
    second metatarsal head, s(p) - w.s, through the influence maps cached by mechanism.forward_filter."""
    pairs, scale = load()
    i = np.where(pairs['group'] == 'CG')[0][3]
    null = np.load(EXPERIMENTS / 's5/null_maps.npz')
    k = np.where(null['foot'] == i)[0]
    cached = np.load(cache_dir('d') / f'foot{i}.npz')
    centres, J = cached['centres'], cached['J']
    mask, ref_mask, (row_cm, col_cm) = pairs['mask'][i], pairs['ref_mask'][i], scale[i]
    region = alarm_region(mask, ref_mask, EROSION_PX)
    centre = site_centre('MTH2', region, row_cm, col_cm, np.random.default_rng([SEED, i, 2]))
    shape = unit_shape(centre, 3.0, 3.0, 'forefoot', row_cm, col_cm, mask, hotspot_profiles([3.0], [3.0], []))
    change = shape.ravel()[centres[:, 0] * mask.shape[1] + centres[:, 1]] - J @ shape.ravel()
    at = null['radius'][k] == 2.5
    rr, cc = np.mgrid[:mask.shape[0], :mask.shape[1]]
    field = np.where(region, griddata(centres[at], change[at], (rr, cc), method='linear'), np.nan)

    fig = plt.figure(figsize=(PAGE, 2.7))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.58], wspace=0.26, left=0.08, right=0.99, bottom=0.2, top=0.88)
    a, b = fig.add_subplot(grid[0]), fig.add_subplot(grid[1])
    cross_section(a, 1, 1.5, '(a) 1 cm source, 1.5 cm hole')
    cross_section(b, 3, 1.5, '(b) 3 cm source, 1.5 cm hole')
    a.set_ylabel('Hotspot height (peak = 1)')
    b.set_yticklabels([])
    ax = fig.add_subplot(grid[2])
    ax.imshow(np.where(mask, 1.0, np.nan), cmap='Greys', vmin=0, vmax=8, interpolation='nearest')
    im = foot_image(ax, field, -0.2, 0.2, row_cm, col_cm, cmap='RdBu_r', scale_bar=True)   # narrow scale: the falls around the hotspot are a tenth of its peak
    ax.contour(shape >= 0.5, levels=[0.5], colors=INK, linewidths=0.7, linestyles='dashed')
    ax.set_title('(c) Residual change,\n3 cm source', fontsize=7.5, pad=3)
    pos = ax.get_position()
    horizontal_colorbar(fig, im, [pos.x0 + 0.05 * pos.width, 0.08, 0.9 * pos.width, 0.03], 'Per \u00b0C of hotspot', [-0.2, 0, 0.2])
    save(fig, 'fig_geometry')


def interval_bar(ax, x, y, lo, hi, color, horizontal=False):
    """A 95% interval as a thin line; an arrow marks a bound cut at the largest amplitude tested."""
    if horizontal:
        ax.plot([lo, min(hi, CENSOR)], [y, y], color=color, lw=0.8, zorder=2)
        if hi >= CENSOR:
            ax.annotate('', xy=(CENSOR + 0.12, y), xytext=(CENSOR - 0.02, y), arrowprops=dict(arrowstyle='->', lw=0.8, color=color))
    else:
        ax.plot([x, x], [lo, min(hi, CENSOR)], color=color, lw=0.8, zorder=2)


DETECTORS = {'d_learned': ('Two-foot U-Net', C_D, 'o', '-'), 'd_adaptive': ('Two-foot U-Net, adaptive map', C_D, 'o', '--'),
             'c_learned': ('One-foot U-Net', C_C, 'o', '-'), 'c_adaptive': ('One-foot U-Net, adaptive map', C_C, 'o', '--'),
             'pixel_tol_best': ('Tolerant rule, best tolerance', C_TOL, 'D', '-'), 'pixel_fixed': ('Pixel rule, 2.2 \u00b0C', C_RULE, 's', '-'),
             'site_range_matched': ('Range rule', C_SINGLE, 'v', '-'), 'interpercentile_range_matched': ('Percentile rule', C_SINGLE, '^', '-')}


def detection_figure():
    """(a) MDA against source size at 0.5 false alarms per foot. (b) MDA of 1 cm sources against the false-alarm rate,
    with the rules at their own 2.2 degC threshold as stars at the rate they raise. (c) One-sided against bilateral
    lesions of 1 cm sources at 0.5 false alarms per foot."""
    det = RESULTS['detection']
    sizes = [1, 2, 3]
    fig = plt.figure(figsize=(PAGE, 5.0))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.62, wspace=0.34)
    ax = fig.add_subplot(grid[0, 0])
    keys = ['d_learned', 'c_learned', 'pixel_tol_best', 'pixel_fixed']
    for k, key in enumerate(keys):
        label, color, marker, line = DETECTORS[key]
        dx = (k - 1.5) * 0.06
        y = [value(det['primary']['mda'][key][f'{s}cm']['mda']) for s in sizes]
        for s, yy in zip(sizes, y):
            lo, hi = det['primary']['mda'][key][f'{s}cm']['interval']
            interval_bar(ax, s + dx, yy, lo, hi, color)
        ax.plot(np.array(sizes) + dx, y, ls=line, marker=marker, color=color, ms=3.8, mec='white', mew=0.5, label=label, zorder=3)
    ax.axhspan(CENSOR, CENSOR + 0.4, color=GRID, lw=0)
    ax.text(2, CENSOR + 0.2, 'single-foot rules; six-site rule at 2.2 \u00b0C', ha='center', va='center', fontsize=7, color=MUTED)
    ax.set_xlim(0.75, 3.25)
    ax.set_xticks(sizes, [f'{s} cm' for s in sizes]), ax.set_xlabel('Source size (FWHM)')
    ax.set_ylabel('MDA (\u00b0C)'), ax.set_ylim(1.4, CENSOR + 0.4), ax.set_yticks([1.5, 2, 2.5, 3, 3.5, 4], ['1.5', '2', '2.5', '3', '3.5', '\u22654'])
    ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    letter(ax, 0, x=-0.16)

    ax = fig.add_subplot(grid[0, 1])
    for key in ['d_learned', 'd_adaptive', 'c_learned', 'c_adaptive', 'pixel_tol_best', 'site_range_matched']:
        label, color, marker, line = DETECTORS[key]
        curve = det['level_curves'][key]['1cm']
        x = np.array([float(level) for level in curve if not (key.endswith('range_matched') and float(level) >= 1)])
        y = np.array([value(curve[f'{level:.4g}']) for level in x])
        ax.plot(x, y, ls=line, marker=marker, color=color, ms=3.5, mfc='white' if line == '--' else color, label=label, lw=1.1)
    rates = det['operating_point']['rules_at_2_2degC_per_control_foot']
    for key, rate, color in [('pixel_fixed', rates['pixel'], C_RULE), ('pixel_tol_fixed', rates['tolerant'], C_TOL), ('site_point_fixed', rates['six_site'], C_SITE)]:
        ax.plot(rate, value(det['primary']['mda'][key]['1cm']['mda']), marker='*', color=color, ms=8.5, ls='none', mec='white', mew=0.5)
    ax.set_xscale('log'), ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1.0], ['0.05', '0.1', '0.2', '0.5', '1']), ax.minorticks_off()
    ax.set_xlabel('False alarms per control foot'), ax.set_ylabel('MDA, 1 cm sources (\u00b0C)')
    ax.set_ylim(1.4, CENSOR + 0.15), ax.set_yticks([1.5, 2, 2.5, 3, 3.5, 4], ['1.5', '2', '2.5', '3', '3.5', '\u22654'])
    ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    letter(ax, 1, x=-0.16)
    entries = [(C_D, 'o', '-', 'Two-foot U-Net'), (C_C, 'o', '-', 'One-foot U-Net'), (C_TOL, 'D', '-', 'Tolerant rule, best tolerance'),
               (C_RULE, 's', '-', 'Pixel rule'), (C_SINGLE, 'v', '-', 'Single-foot rules'), (C_SITE, 's', '-', 'Six-site rule'),
               (MUTED, None, '--', 'U-Net, adaptive map'), (MUTED, '*', 'none', 'Rule at 2.2 \u00b0C')]
    handles = [plt.Line2D([], [], color=c, marker=m, ls=l, ms=8 if m == '*' else 3.8, lw=1.1) for c, m, l, _ in entries]
    fig.legend(handles, [label for *_, label in entries], loc='lower center', bbox_to_anchor=(0.5, 0.915), ncol=4, fontsize=7,
               handlelength=1.8, columnspacing=1.2)

    ax = fig.add_subplot(grid[1, :])
    rows = ['c_learned', 'c_adaptive', 'd_learned', 'd_adaptive', 'pixel_tol_best', 'pixel_fixed']
    y = np.arange(len(rows))[::-1]
    for yy, key in zip(y, rows):
        label, color, marker, _ = DETECTORS[key]
        for table, dy, face in [(det['primary']['mda'], 0.14, color), (det['bilateral'], -0.14, 'white')]:
            entry = table[key]['1cm']
            interval_bar(ax, None, yy + dy, *entry['interval'], color, horizontal=True)
            ax.plot(value(entry['mda']), yy + dy, marker, color=color, mfc=face, ms=4.5, mew=0.9, zorder=3)
    ax.set_yticks(y, [DETECTORS[k][0] for k in rows], fontsize=7)
    ax.tick_params(axis='y', length=0), ax.spines['left'].set_visible(False)
    ax.set_xlim(1.4, CENSOR + 0.25), ax.set_xticks([1.5, 2, 2.5, 3, 3.5, 4], ['1.5', '2', '2.5', '3', '3.5', '\u22654'])
    ax.set_xlabel('MDA, 1 cm sources (\u00b0C)')
    ax.xaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    ax.legend([plt.Line2D([], [], marker='o', color=INK, ls='none', ms=4.5), plt.Line2D([], [], marker='o', color=INK, mfc='white', ls='none', ms=4.5)],
              ['Lesion in one foot', 'Same lesion in both feet'], loc='upper right', bbox_to_anchor=(0.86, 1.0), fontsize=7, handlelength=1.0)
    letter(ax, 2, x=-0.28)
    save(fig, 'fig_detection')


def site_figure():
    """MDA of 1 cm sources at 3 mm by insertion site, with subject-bootstrap intervals. (a) At 0.5 false alarms per foot:
    the U-Nets with their learned map, the tolerant rule, the six-site rule at a matched threshold and the range rule.
    (b) At the six-site rule's own rate: the U-Nets with both maps and the six-site rule at 2.2 degC. The six-site and
    range rules read no site near the second metatarsal head."""
    det = RESULTS['detection']
    order = [('hallux', 'Hallux'), ('MTH1', 'MTH1'), ('MTH2', 'MTH2'), ('MTH5', 'MTH5'), ('heel', 'Heel')]
    six_site = ('Six-site rule', C_SITE, 's', '-')
    styles = {**DETECTORS, 'site_point_matched': six_site, 'site_point_fixed': ('Six-site rule, 2.2 \u00b0C', C_SITE, 's', '-')}
    panels = [
        ('0.5 false alarms per foot', [(det['primary']['by_site'][k], k) for k in
                                       ['c_learned', 'd_learned', 'pixel_tol_best', 'site_point_matched', 'site_range_matched']]),
        ('0.056 false alarms per foot', [({site: v['d_learned'] for site, v in det['six_site_level']['by_site']['d_learned'].items()}, 'd_learned'),
                                         ({site: v['d_adaptive'] for site, v in det['six_site_level']['by_site']['d_adaptive'].items()}, 'd_adaptive'),
                                         ({site: v['c_learned'] for site, v in det['six_site_level']['by_site']['c_learned'].items()}, 'c_learned'),
                                         ({site: v['site_point_fixed'] for site, v in det['six_site_level']['by_site']['d_learned'].items()},
                                          'site_point_fixed')])]
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 5.9), gridspec_kw=dict(hspace=1.0))
    y = np.arange(len(order))[::-1]
    for k, (ax, (title, rows)) in enumerate(zip(axes, panels)):
        for (table, key), dy in zip(rows, np.linspace(0.3, -0.3, len(rows))):
            label, color, marker, line = styles[key]
            for yy, (site, _) in zip(y, order):
                entry = table[site]
                interval_bar(ax, None, yy + dy, *entry['interval'], color, horizontal=True)
                ax.plot(value(entry['mda']), yy + dy, marker, color=color, mfc='white' if line == '--' else color, ms=3.6, mew=0.8, zorder=3)
            ax.plot([], [], marker=marker, color=color, mfc='white' if line == '--' else color, ms=3.6, lw=0.8, label=label)
        ax.set_yticks(y, [label for _, label in order], fontsize=8)
        ax.tick_params(axis='y', length=0), ax.spines['left'].set_visible(False)
        ax.tick_params(axis='x', labelsize=8)
        ax.set_xlim(0.9, CENSOR + 0.25), ax.set_xticks([1, 2, 3, 4], ['1', '2', '3', '\u22654'])
        ax.set_xlabel('MDA, 1 cm sources (\u00b0C)')
        ax.xaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8.5, loc='left', pad=4)
        ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.32), ncol=2, fontsize=7.5, handlelength=1.4, columnspacing=1.0)
        letter(ax, k, x=-0.12, y=1.04)
    save(fig, 'fig_sites')


def absorption_figure():
    """(a) MDA against source size for the two-foot U-Net with its adaptive map, with and without absorption, and for the
    tolerant rule. (b) Influence of the context on the prediction at the centre of a 2.5 cm hole, per 0.5 cm ring outside
    its edge. (c) Absorbed fraction of kriging against the U-Nets' measured absorbed fraction, per source size and hole
    radius. (d) Noise of the hotspot-free residual per hole radius, kriging against the U-Nets. Panels follow the order in
    which the text cites them."""
    mech, det = RESULTS['mechanism'], RESULTS['detection']
    krig = mech['kriging']
    fig, axes = plt.subplots(2, 2, figsize=(PAGE, 4.0), gridspec_kw=dict(wspace=0.3, hspace=0.55))

    ax = axes[0, 1]
    radius = 2.5
    outside = (RING_CM >= radius - 0.01) & (RING_CM < radius + 3.5)
    profiles = [('Two-foot U-Net', C_D, 'o', '-', list(mech['influence']['d']['ring_profile'][f'{radius:g}'].values())),
                ('Kriging, two feet', INK, None, '--', krig['d']['ring_profile'][f'{radius:g}']['kriging']),
                ('Linear U-Net', C_LINEAR, '^', '-', list(mech['influence']['l']['ring_profile'][f'{radius:g}'].values())),
                ('Contralateral reference', C_REF, 's', '-', list(mech['influence']['a']['ring_profile'][f'{radius:g}'].values()))]
    for label, color, marker, line, weights in profiles:
        ax.plot(RING_CM[outside] - radius + 0.25, np.array(weights)[outside], ls=line, marker=marker, color=color, ms=3.2, lw=1.1, label=label)
    ax.axhline(0, color=INK, lw=0.5)
    ax.set_xlim(0, 3.5), ax.set_xlabel('Distance outside the hole edge (cm)'), ax.set_ylabel('Influence weight per ring')
    ax.legend(loc='upper right', fontsize=7, handlelength=1.8)

    ax = axes[1, 0]
    for net, color, label in [('d', C_D, 'Two feet'), ('c', C_C, 'One foot')]:
        for size, marker in [('1cm', 'o'), ('2cm', 's'), ('3cm', 'D')]:
            pts = np.array([[v['unet_measured'], v['kriging']] for v in krig[net]['absorbed'][size].values()])
            ax.plot(pts[:, 0], pts[:, 1], marker, color=color, ms=3.8, mec='white', mew=0.4, ls='none')
        ax.plot([], [], 'o', color=color, ms=3.8, label=label)
    for size, marker in [('1 cm', 'o'), ('2 cm', 's'), ('3 cm', 'D')]:
        ax.plot([], [], marker, color=MUTED, ms=3.8, label=f'{size} source')
    ax.plot([0, 1], [0, 1], color=FAINT, lw=0.8, zorder=0)
    ax.set_xlim(0, 0.9), ax.set_ylim(0, 0.9), ax.set_aspect('equal')
    ax.set_xlabel('U-Net, absorbed fraction 1 \u2212 \u03c1'), ax.set_ylabel('Kriging, absorbed fraction')
    ax.legend(loc='center left', bbox_to_anchor=(1.03, 0.5), fontsize=7, handlelength=1.0, ncol=1)

    ax = axes[1, 1]
    radii = [1.5, 2.5, 3.5]
    for net, color, label in [('d', C_D, 'two feet'), ('c', C_C, 'one foot')]:
        noise = krig[net]['noise']
        ax.plot(radii, [noise[f'{r:g}']['unet'] for r in radii], '-o', color=color, label=f'U-Net, {label}')
        ax.plot(radii, [noise[f'{r:g}']['kriging'] for r in radii], '--o', color=color, mfc='white', label=f'Kriging, {label}')
    ax.set_xticks(radii, [f'{r:g} cm' for r in radii]), ax.set_xlabel('Hole radius')
    ax.set_ylabel('Residual SD (\u00b0C)'), ax.set_ylim(0, 1.15)
    ax.legend(loc='upper left', fontsize=7, handlelength=1.8, ncol=2, columnspacing=0.8)

    ax = axes[0, 0]
    sizes = [1, 2, 3]
    ax.plot(sizes, [mech['oracle']['d_adaptive'][f'{s}cm']['actual'] for s in sizes], '-o', color=C_D)
    ax.plot(sizes, [mech['oracle']['d_adaptive'][f'{s}cm']['oracle'] for s in sizes], '--o', color=C_D, mfc='white')
    ax.plot(sizes, [value(det['primary']['mda']['pixel_tol_best'][f'{s}cm']['mda']) for s in sizes], '-D', color=C_TOL)
    for x, y, label, color, va in [(2.95, 2.86, 'Two-foot U-Net, adaptive map', C_D, 'bottom'), (2.95, 1.0, 'no absorption', C_D, 'top'),
                                   (2.95, 2.05, 'Tolerant rule', C_TOL, 'top')]:
        ax.text(x, y, label, color=color, fontsize=7, ha='right', va=va)
    ax.set_xticks(sizes, [f'{s} cm' for s in sizes]), ax.set_xlabel('Source size (FWHM)')
    ax.set_ylabel('MDA (\u00b0C)'), ax.set_ylim(0.8, 3.2)
    for n, ax in enumerate(axes.flat):
        ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
        letter(ax, n, x=-0.36 if n == 2 else -0.2)   # panel (c) is square, so its axes are narrower
    save(fig, 'fig_absorption')


SHAPES = [('1cm_3mm', '1 cm, 3 mm'), ('3cm_3mm', '3 cm, 3 mm'), ('2cm_3mm', '2 cm, 3 mm'), ('1cm_10mm', '1 cm, 10 mm'),
          ('3cm_10mm', '3 cm, 10 mm'), ('gauss1.5_3mm', '1.5 cm source'), ('ring_3mm', 'Annular source'), ('elongated_3mm', 'Elongated source')]


def joint_test_figure():
    """(a) MDA of the pointwise statistic and the forward-model filter per inserted shape at 0.5 false alarms per foot,
    two-foot U-Net; the first two shapes are the templates. (b) Gain by source size: the ratio of the pointwise to the
    filter MDA for both U-Nets, and the Gaussian reference value d'_joint / d'_kriging under the fitted model."""
    mech = RESULTS['mechanism']
    table = mech['forward_filter']['d']['0.5']
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 5.4), gridspec_kw=dict(height_ratios=[1.2, 1], hspace=0.42))
    ax = axes[0]
    y = np.arange(len(SHAPES))[::-1]
    for yy, (key, _) in zip(y, SHAPES):
        point, filt = table[key]['pointwise']['mda'], table[key]['filter']['mda']
        ax.plot([filt, point], [yy, yy], color=FAINT, lw=1.6, zorder=1)
        ax.plot(point, yy, 'o', color=C_D, ms=4.5, zorder=2)
        ax.plot(filt, yy, 'o', color=C_FILTER, ms=4.5, zorder=2)
    ax.axhline(y[1] - 0.5, color=FAINT, lw=0.6, ls=':')
    ax.set_yticks(y, [label for _, label in SHAPES], fontsize=8, color=INK)
    ax.tick_params(axis='y', length=0), ax.spines['left'].set_visible(False)
    ax.tick_params(axis='x', labelsize=8)
    ax.set_xlabel('MDA (\u00b0C)'), ax.set_xlim(1.2, 3.0)
    ax.xaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    ax.legend([plt.Line2D([], [], marker='o', color=c, ls='none', ms=4.5) for c in [C_D, C_FILTER]], ['Pointwise statistic', 'Forward-model filter'],
              loc='upper right', fontsize=7.5, handlelength=1.0)

    ax = axes[1]
    sizes = [1, 2, 3]
    for net, color, label in [('d', C_D, 'Two-foot U-Net'), ('c', C_C, 'One-foot U-Net')]:
        t = mech['forward_filter'][net]['0.5']
        ax.plot(sizes, [t[f'{s}cm_3mm']['pointwise']['mda'] / t[f'{s}cm_3mm']['filter']['mda'] for s in sizes], '-o', color=color, label=f'{label}, measured')
        ax.plot(sizes, [mech['kriging'][net]['joint_bound'][f'{s}cm']['median_ratio'] for s in sizes], '--o', color=color, mfc='white',
                label=f'Gaussian benchmark, {label.split()[0].lower()}')
    ax.axhline(1, color=INK, lw=0.5)
    ax.set_xticks(sizes, [f'{s} cm' for s in sizes]), ax.set_xlabel('Source size (FWHM)')
    ax.set_ylabel('Pointwise MDA / filter MDA'), ax.set_ylim(0.95, 1.85)
    ax.tick_params(labelsize=8)
    ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=7.5, handlelength=1.8)
    letter(axes[0], 0, x=-0.38), letter(axes[1], 1, x=-0.38)
    save(fig, 'fig_joint')


def detector_figure():
    """The fused detector in both modes on the method figure's control foot, with a 1 cm source at MTH1 and a 3 cm source
    at the heel inserted together at 2 degC (detection.detector example), and the MDA of each part against source size
    on new positions a at 0.5 false alarms per foot. Each mode reads one residual with its footprint templates (the
    correlation with each template divided by its hotspot-free SD, the larger over the bank), keeps the larger of that
    evidence and the learned z at each lattice point, and alarms at peaks above the threshold set on hotspot-free
    control feet. Values beside the hotspots are each part's largest value in the hotspot's zone."""
    ex = np.load(EXPERIMENTS / 's5/detector_example_foot3.npz')
    det = RESULTS['detection']['detector']
    row_cm, col_cm = ex['scale']
    candidates, region, hotspot = ex['candidates'], ex['region'], ex['hotspot']
    rr, cc = np.mgrid[:128, :48]

    def lattice_image(values, points=candidates):
        return np.where(region, griddata(points, values, (rr, cc), method='linear'), np.nan)

    zone = ndimage.label(hotspot >= 0.5)[0][candidates[:, 0], candidates[:, 1]]
    near = neighbours(candidates[:, 0], candidates[:, 1], row_cm, col_cm)
    on_holes = ex['hole_radius'] == 2.5   # the forward template drawn on the middle hole radius
    heel = slice(84, 128)
    modes = [
        dict(name='Two-foot mode', y=3.5, residual=(ex['difference'], -1.5, 1.5, 'Left\u2013right\ndifference'),
             template=(ex['contrast_template'][heel], 'Local-contrast\ntemplates'), evidence=('contrast', 'Left\u2013right\nevidence'),
             learned=('d_learned', 'Learned z,\ntwo-foot U-Net'), threshold=float(ex['threshold_two_foot']), mda=det['two_foot']['new_positions_a']['0.5']['mda'],
             lines=[('pixel_tol_best', 'Tolerant rule', C_TOL, 'D', '--'), ('pooled_contrast_best', 'Left\u2013right evidence', C_FILTER, 's', '-'),
                    ('d_learned', 'Learned z', C_D, 'o', '-'), ('union_best', 'Fused', INK, 'o', '-')]),
        dict(name='One-foot mode', y=0.62, residual=(lattice_image(ex['c_template']), -4, 4, 'Residual,\none-foot U-Net'),
             template=(lattice_image(ex['forward_template'][on_holes], ex['hole_centres'][on_holes])[heel], 'Forward-model\ntemplates'),
             evidence=('onefoot_forward', 'Forward-model\nevidence'), learned=('c_learned', 'Learned z,\none-foot U-Net'),
             threshold=float(ex['threshold_one_foot']), mda=det['one_foot']['new_positions_a']['0.5']['mda'],
             lines=[('pixel_tol_best', 'Tolerant rule,\ntwo feet', C_TOL, 'D', '--'), ('onefoot_forward', 'Forward-model\nevidence', C_FILTER, 's', '-'),
                    ('c_learned', 'Learned z', C_C, 'o', '-'), ('onefoot_union', 'Fused', INK, 'o', '-')]),
    ]

    width, height, foot_w = PAGE, 5.7, 0.66
    foot_h = foot_w * 142 * row_cm / (52 * col_cm)
    fig = plt.figure(figsize=(width, height))

    def axes_at(x, y, w, h):
        return fig.add_axes([x / width, y / height, w / width, h / height])

    def arrow(start, end, **style):
        fig.add_artist(matplotlib.patches.FancyArrowPatch([start[0] / width, start[1] / height], [end[0] / width, end[1] / height],
                                                          transform=fig.transFigure, arrowstyle='-|>', mutation_scale=6, lw=0.7, color=INK, **style))

    def line(xs, ys):
        fig.add_artist(plt.Line2D(np.array(xs) / width, np.array(ys) / height, transform=fig.transFigure, lw=0.7, color=INK))

    def contour(ax, color):
        ax.contour(hotspot, [0.5], colors=color, linewidths=0.5, linestyles=[(0, (2, 1.5))])

    def zone_values(ax, values):
        for z, (row, col) in enumerate(ex['spot_centres'], start=1):
            ax.text(col + 9, row, f'{values[zone == z].max():.1f}', fontsize=6.5, ha='left', va='center', color=INK,
                    path_effects=[patheffects.withStroke(linewidth=1.6, foreground='white')])

    target_y = (modes[1]['y'] + modes[0]['y'] + foot_h) / 2 - foot_h / 2
    ax = axes_at(0.0, target_y, foot_w, foot_h)
    temp = np.where(ex['mask'], ex['temp'], np.nan)
    lo, hi = np.nanpercentile(temp, [1, 99.5])
    im = foot_image(ax, temp, lo, hi, row_cm, col_cm, scale_bar=True)
    contour(ax, 'white')
    for site, (row, col) in zip(ex['spot_sites'], ex['spot_centres']):
        ax.text(col + 9, row, {'MTH1': '1 cm', 'heel': '3 cm'}[site], fontsize=6.5, color=INK, ha='left', va='center',
                path_effects=[patheffects.withStroke(linewidth=1.6, foreground='white')])
    ax.set_title('(a) Target foot,\ntwo lesions at 2 \u00b0C', fontsize=7.5, pad=3, va='bottom')
    horizontal_colorbar(fig, im, [0.08 / width, (target_y - 0.25) / height, 0.54 / width, 0.05 / height], 'Temperature (\u00b0C)',
                        [round(lo + 0.5), round(hi - 0.5)])
    line([foot_w + 0.03, 0.88], [target_y + foot_h / 2] * 2)
    line([0.88, 0.88], [modes[1]['y'] + foot_h / 2, modes[0]['y'] + foot_h / 2])

    x = dict(residual=1.0, box=1.76, evidence=2.3, learned=3.2, node=4.03, fused=4.3, mda=5.45)
    letters = iter('bcdefghijk')
    for mode in modes:
        y, mid = mode['y'], mode['y'] + foot_h / 2
        fig.text(x['residual'] / width, (y + foot_h + 0.36) / height, mode['name'], fontsize=8.5, fontweight='bold', ha='left', va='bottom')
        arrow((0.88, mid), (x['residual'] - 0.02, mid))

        image, lo, hi, title = mode['residual']
        ax = axes_at(x['residual'], y, foot_w, foot_h)
        residual_im = foot_image(ax, image, lo, hi, row_cm, col_cm, cmap='RdBu_r')
        contour(ax, INK)
        ax.set_title(f'({next(letters)}) {title}', fontsize=7.5, pad=3, va='bottom')
        if hi < 4:   # the left-right difference is in degC, the z maps share the colour bar at the bottom
            horizontal_colorbar(fig, residual_im, [(x['residual'] + 0.1) / width, (y - 0.13) / height, 0.5 / width, 0.04 / height],
                                'Difference (\u00b0C)', [-1.5, 0, 1.5])
            fig.axes[-1].set_xticklabels(['\u22121.5', '0', '1.5'])

        # The footprint operator: the same in both modes; only the residual and the template bank differ.
        box_w, box_h = 0.48, 1.12
        box_y = mid - box_h / 2
        fig.add_artist(matplotlib.patches.FancyBboxPatch(((x['box'] - 0.02) / width, box_y / height), box_w / width, box_h / height,
                                                         boxstyle='round,pad=0,rounding_size=0.012', transform=fig.transFigure,
                                                         fc='#f4f5f7', ec=FAINT, lw=0.6, zorder=-1))
        template, kind = mode['template']
        bound = np.nanmax(np.abs(template))
        thumb = axes_at(x['box'] + 0.04, box_y + 0.36, 0.36, 0.36 * 44 * row_cm / (48 * col_cm))
        foot_image(thumb, template, -bound, bound, row_cm, col_cm, cmap='RdBu_r')
        thumb.set_ylim(44, 0), thumb.set_xlim(0, 47), thumb.patch.set_visible(False)
        fig.text((x['box'] + 0.22) / width, (box_y + box_h - 0.07) / height, kind, fontsize=6.3, ha='center', va='top', linespacing=1.1)
        fig.text((x['box'] + 0.22) / width, (box_y + 0.18) / height, r'$\mathrm{max}_k\,\langle T_k, r\rangle/\sigma_k$', fontsize=6.5, ha='center', va='center')
        arrow((x['residual'] + foot_w - 0.02, mid), (x['box'] - 0.03, mid))
        arrow((x['box'] + box_w - 0.01, mid), (x['evidence'] - 0.02, mid))

        for key, part in [('evidence', mode['evidence']), ('learned', mode['learned'])]:
            name, title = part
            ax = axes_at(x[key], y, foot_w, foot_h)
            z_im = foot_image(ax, lattice_image(ex[name]), -4, 4, row_cm, col_cm, cmap='RdBu_r')
            contour(ax, INK)
            zone_values(ax, ex[name])
            ax.set_title(f'({next(letters)}) {title}', fontsize=7.5, pad=3, va='bottom')

        # Fusion: the larger of the two parts at each lattice point, then peaks above the threshold.
        node_r = 0.14
        fig.add_artist(Ellipse((x['node'] / width, mid / height), 2 * node_r / width, 2 * node_r / height, transform=fig.transFigure,
                               fc='white', ec=INK, lw=0.7))
        fig.text(x['node'] / width, mid / height, 'max', fontsize=6.5, ha='center', va='center')
        arrow((x['learned'] + foot_w - 0.02, mid), (x['node'] - node_r, mid))
        below = y + 0.07
        line([x['evidence'] + foot_w / 2] * 2, [y + 0.2, below])
        line([x['evidence'] + foot_w / 2, x['node']], [below, below])
        arrow((x['node'], below), (x['node'], mid - node_r))
        arrow((x['node'] + node_r, mid), (x['fused'] - 0.02, mid))

        fused = np.maximum(ex[mode['evidence'][0]], ex[mode['learned'][0]])
        ax = axes_at(x['fused'], y, foot_w, foot_h)
        foot_image(ax, lattice_image(fused), -4, 4, row_cm, col_cm, cmap='RdBu_r')
        contour(ax, INK)
        alarms = local_maxima(fused, near) & (fused > mode['threshold'])
        ax.plot(candidates[alarms, 1], candidates[alarms, 0], 'o', ms=7, mfc='none', mec=INK, mew=0.9)
        ax.text(24, 136, f'threshold {mode["threshold"]:.2f}', fontsize=6.5, ha='center', va='center', color=MUTED)
        ax.set_title(f'({next(letters)}) Fused map,\nalarms', fontsize=7.5, pad=3, va='bottom')

        ax = axes_at(x['mda'], y + 0.3, 1.0, foot_h - 0.45)
        sizes = [1, 2, 3]
        ends = []
        for k, (key, label, color, marker, style) in enumerate(mode['lines']):
            dx = (k - 1.5) * 0.05
            values = [value(mode['mda'][key][str(s)]['mda']) for s in sizes]
            for s, v in zip(sizes, values):
                interval_bar(ax, s + dx, v, *mode['mda'][key][str(s)]['interval'], color)
            ax.plot(np.array(sizes) + dx, values, ls=style, marker=marker, color=color, ms=3.4, mfc='white' if style == '--' else color,
                    lw=1.8 if color == INK else 1.1, zorder=3)
            ends.append([values[-1], label, color])
        ends.sort()
        for n in range(1, len(ends)):   # direct labels, kept apart by their line counts (0.08 degC per half line)
            lines_between = ends[n][1].count('\n') + ends[n - 1][1].count('\n') + 2
            ends[n][0] = max(ends[n][0], ends[n - 1][0] + 0.08 * lines_between + 0.03)
        for v, label, color in ends:
            ax.text(3.22, v, label, fontsize=6.5, color=color, ha='left', va='center', linespacing=1.0)
        ax.set_xlim(0.8, 3.15), ax.set_xticks(sizes, [f'{s} cm' for s in sizes]), ax.set_xlabel('Source size (FWHM)')
        ax.set_ylim(1.3, 3.8), ax.set_yticks([1.5, 2, 2.5, 3, 3.5]), ax.set_ylabel('MDA (\u00b0C)')
        ax.yaxis.grid(True, color=GRID, lw=0.5), ax.set_axisbelow(True)
        ax.set_title(f'({next(letters)}) MDA by source size', fontsize=7.5, pad=3, va='bottom', loc='left')

    horizontal_colorbar(fig, z_im, [(x['residual'] + 0.4) / width, 0.3 / height, 2.4 / width, 0.05 / height], 'z', [-4, -2, 0, 2, 4])
    save(fig, 'fig_detector')


def graphical_abstract():
    """Left: a control foot with a 1.5 cm hole, the ring of context next to its edge that the two-foot U-Net reads most,
    and a 3 cm hotspot whose tail falls on that ring. Right: MDA against source size for the two U-Nets and the
    registration-tolerant left-right rule at 0.5 false alarms per foot."""
    pairs, scale = load()
    i = np.where(pairs['group'] == 'CG')[0][3]
    row_cm, col_cm = scale[i]
    mask, ref_mask = pairs['mask'][i], pairs['ref_mask'][i]
    points = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])
    rows, cols = np.where(mask & ref_mask)
    target_point = (np.median(rows) - 20, np.median(cols))
    centre = tuple(int(v) for v in points[np.argmin(np.hypot(points[:, 0] - target_point[0], points[:, 1] - target_point[1]))])
    radius = 1.5
    h = H.insert(np.zeros(mask.shape), centre, 1.0, H.surface_profile(3.0, 3.0, 'forefoot'), row_cm, col_cm) * mask
    temp = np.where(mask, pairs['temp'][i] + 2.0 * h, np.nan)
    lo, hi = np.nanpercentile(temp, [1, 99.5])

    fig = plt.figure(figsize=(5.3, 2.15))
    ax = fig.add_axes([0.06, 0.02, 0.26, 0.8])
    foot_image(ax, np.where(holes(mask, [centre], radius, row_cm, col_cm)[0], np.nan, temp), lo, hi, row_cm, col_cm)
    for r, style in [(radius, '-'), (radius + 0.5, (0, (2, 1.5)))]:
        ax.add_patch(Ellipse((centre[1], centre[0]), 2 * r / col_cm, 2 * r / row_cm, fill=False, ec='white', lw=0.9, ls=style))
    ax.plot(centre[1], centre[0], '+', color='white', ms=5, mew=1.0)
    ax.set_title('The reference reads a ring at the\nhole edge, where a lesion\'s tail lies', fontsize=7, pad=2)

    det = RESULTS['detection']['primary']['mda']
    ax = fig.add_axes([0.42, 0.2, 0.55, 0.66])
    sizes = [1, 2, 3]
    for key, label, color, marker, line in [('d_learned', 'Two-foot learned reference', C_D, 'o', '-'), ('c_learned', 'One-foot learned reference', C_C, 'o', '-'),
                                            ('pixel_tol_best', 'Left\u2013right rule, tolerant', C_TOL, 'D', '-')]:
        ax.plot(sizes, [value(det[key][f'{s}cm']['mda']) for s in sizes], ls=line, marker=marker, color=color, label=label, ms=4)
    ax.set_xticks(sizes, [f'{s} cm' for s in sizes]), ax.set_xlabel('Source size (FWHM)')
    ax.set_ylabel('Minimum detectable\namplitude (\u00b0C)'), ax.set_ylim(1.6, 3.6)
    ax.yaxis.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
    ax.legend(loc='upper left', fontsize=7)
    ax.set_title('The learned gain reverses as lesions widen\n(0.5 false alarms per foot)', fontsize=7, pad=3)
    fig.savefig(OUT / 'graphical_abstract.png', dpi=600, facecolor='white')
    fig.savefig(OUT / 'graphical_abstract.pdf', metadata={'CreationDate': None})
    plt.close(fig)


if __name__ == '__main__':
    for make in [method_figure, geometry_figure, detection_figure, absorption_figure, joint_test_figure, site_figure, detector_figure, graphical_abstract]:
        make()
        print('saved', make.__name__)
