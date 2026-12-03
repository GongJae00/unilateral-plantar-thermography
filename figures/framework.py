"""Figure 1: from a foot's outline to a located alarm, on the case of Figure 4 and one thermogram of another camera. The
image panels and the values their labels show are written here, each by the function of its panel, and composed by
framework.tex, whose panel (e) draws the model; every foot panel shares one print scale. Needs the reported run, INAOE's and
IAC-TecMed's thermograms, pdflatex and pdftoppm.

    uv run python -m figures.framework [--out <dir>]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from scipy import ndimage

from comparison.criteria import LOCATED_CM
from data.external import iac_capture
from data.inaoe import ANGIOSOMES, MM_PER_CSV_PIXEL
from figures.example import (UPSAMPLE, case_outcome, case_pixels, case_readings, cell_xy, credit_circle, margin_map, outline_on_cells, smooth_map,
                             smooth_outline, temperature_range, typical_case)
from figures.style import MM, MODEL, ZERO
from layer.atlas import GRID, cells_origin
from layer.cells import EDGE_MM, TOE_ROWS, inaoe_pairs, reliability
from lesions.placement import lesion_center

BUILD = Path('figures/.build')
PANELS = BUILD / 'panels'
WEIGHT = LinearSegmentedColormap.from_list('weight', ['#1f2d44', '#a9bdd8'])    # weight 0 dark, so the rim's ramp and the zeros between toes show on the sole
OUTLINE_GIVEN = '#7fd4e8'    # Fig. 1(a): the dataset's outline, from the visible image
INSET_DROP_MM = 3.0    # how far Fig. 1(b)'s inset starts below its panel's top
GRID_LINE = '#8c8c8c'    # Fig. 1(c): the layer's cells outside the foot; white on it
FOOT_MM_PER_CM = 1.7    # Fig. 1's print scale: millimeters on the page per centimeter of foot
FOOT_CANVAS_CM = (8.8, 22.0)    # every foot panel of Fig. 1: the case's native image with a margin on every side
ARTERIES = dict(LCA='lateral calcaneal', LPA='lateral plantar', MCA='medial calcaneal', MPA='medial plantar')    # of data.inaoe.ANGIOSOMES
ZOOM = 2.5    # Fig. 1(b)'s inset of the toes
CAPTURE = 'ESP006_T15'    # Fig. 1(a)'s IAC-TecMed capture: of the 72 kept, the one whose two outlines agree at the median Dice
CAPTURE_MARGIN_CM = 1.4    # what Fig. 1(a) shows of that frame around its two feet
PIXEL_CM = MM_PER_CSV_PIXEL / 10    # of the case's native images
DEVIATION_LIMIT, SPREAD_LIMIT = 2.5, 1.6    # degC, the ends of Fig. 1(d)'s two color bars


def image_map(ax, image, outline, **style):
    """A foot's native image drawn smooth, bilinear between pixel centers, and cut by its smooth outline."""
    rows, cols = image.shape
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in image.shape), indexing='ij'), -1)
    fine = ndimage.map_coordinates(image[tuple(nearest)], grid.reshape(-1, 2).T, order=1, mode='nearest').reshape(grid.shape[:2])
    foot = smooth_outline(outline, grid, grid.shape[:2])
    extent = (0, cols * PIXEL_CM, rows * PIXEL_CM, 0)
    ax.imshow(np.where(foot, fine, np.nan), extent=extent, interpolation='antialiased', **style)
    ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')


def foot_panel(name, draw_foot, left, top, zoom=1):
    """One foot drawn by draw_foot(ax) in cm, toes up, saved at Fig. 1's print scale times zoom with nothing around it,
    for the TikZ figure to place: the panel shows FOOT_CANVAS_CM / zoom from (left, top), so the stages share one scale."""
    width, height = FOOT_CANVAS_CM
    fig = plt.figure(figsize=(width * FOOT_MM_PER_CM * MM, height * FOOT_MM_PER_CM * MM))
    fig.set_layout_engine('none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    draw_foot(ax)
    ax.set_xlim(left, left + width / zoom)
    ax.set_ylim(top + height / zoom, top)
    fig.savefig(PANELS / f'{name}.png', dpi=600, transparent=True)
    plt.close(fig)


def centered(shape, cell_cm=(PIXEL_CM, PIXEL_CM)):
    """The (left, top) in cm that centers an image of shape rows x cols, its pixels or cells of cell_cm, on a foot panel."""
    return shape[1] * cell_cm[1] / 2 - FOOT_CANVAS_CM[0] / 2, shape[0] * cell_cm[0] / 2 - FOOT_CANVAS_CM[1] / 2


def color_strip(name, cmap, n=1200):
    """A color bar's gradient alone, left to right, for TikZ to label; returns the TikZ colors of its ends, with which
    an end beyond which values are clipped is drawn pointed."""
    plt.imsave(PANELS / f'{name}.png', np.linspace(0, 1, n)[None].repeat(32, 0), cmap=cmap)    # 32 rows: 600 ppi over the bar's 1.3 mm
    ends = plt.get_cmap(cmap)([0.0, 1.0])
    return ''.join(f'\\definecolor{{{name}_{end}}}{{HTML}}{{{to_hex(color)[1:].upper()}}}\n' for end, color in zip(('low', 'high'), ends))


def page(cm, origin, zoom=1):
    """A distance in cm on a foot panel as mm on the page from the panel's edge."""
    return (cm - origin) * FOOT_MM_PER_CM * zoom


def capture_panel():
    """Fig. 1(a)'s capture from another camera: the thermal frame around both feet, the outline its feet are read on and the
    dataset's outline from the visible image, dashed."""
    capture = iac_capture(CAPTURE)
    frame, cm = capture['images']['target'], capture['pixel_mm'] / 10
    read, given = (outline['target'] | outline['other'][:, ::-1] for outline in capture['outlines'].values())
    rows, cols = np.flatnonzero(read.any(1)), np.flatnonzero(read.any(0))
    left, top = cols[0] * cm - CAPTURE_MARGIN_CM, rows[0] * cm - CAPTURE_MARGIN_CM
    width, height = (cols[-1] + 1) * cm + CAPTURE_MARGIN_CM - left, (rows[-1] + 1) * cm + CAPTURE_MARGIN_CM - top
    height_mm = FOOT_CANVAS_CM[1] * FOOT_MM_PER_CM    # the foot panels' height
    width_mm = height_mm * width / height
    low, high = np.percentile(frame[read], [1, 99.5])
    extent = (0, frame.shape[1] * cm, frame.shape[0] * cm, 0)

    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.set_layout_engine('none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(frame, extent=extent, cmap='inferno', vmin=low, vmax=high, interpolation='bilinear')
    ax.contour(given, levels=[0.5], colors=MODEL, linewidths=1.5, extent=extent, origin='upper')    # a dark edge under the dashes
    ax.contour(given, levels=[0.5], colors=OUTLINE_GIVEN, linewidths=0.8, linestyles=[(0, (2.5, 1.5))], extent=extent, origin='upper')
    ax.contour(read, levels=[0.5], colors='white', linewidths=0.9, extent=extent, origin='upper')
    ax.set_xlim(left, left + width)
    ax.set_ylim(top + height, top)
    fig.savefig(PANELS / 'a_capture.png', dpi=600)
    plt.close(fig)
    return dict(capturew=width_mm, capturemin=low, capturemax=high)


def as_captured(image, side):
    """An image in left-foot geometry turned back as the camera saw it: the layer mirrors a right foot."""
    return image[:, ::-1] if side == 'R' else image


def foot_panels(pixels):
    """Fig. 1(a)'s two feet as captured, the target with its planted lesion, and (c)'s cells fitted to each foot, both feet as the
    layer reads them, the right one mirrored."""
    low, high = temperature_range(pixels)
    thermal = dict(cmap='inferno', vmin=low, vmax=high)
    sides = dict(target=pixels['side'], other='L' if pixels['side'] == 'R' else 'R')
    for name, image in pixels['images'].items():
        outline, cells, side = pixels['outlines'][name], pixels['cells'][name], sides[name]
        row, col = pixels['center']

        def thermogram(ax):
            image_map(ax, as_captured(image, side), as_captured(outline, side), **thermal)
            if name == 'target':
                credit_circle(ax, cell_xy((row, image.shape[1] - 1 - col if side == 'R' else col), (PIXEL_CM, PIXEL_CM)))
        foot_panel(f'a_{name}', thermogram, *centered(image.shape))

        def fitted_cells(ax):
            image_map(ax, image, outline, **thermal)
            span = np.linspace(0, 1, 400)
            lines = [(np.stack([np.full(400, u), span], 1), u) for u in np.linspace(0, 1, GRID[0] // 16 + 1)]
            lines += [(np.stack([span, np.full(400, v)], 1), v) for v in np.linspace(0, 1, GRID[1] // 8 + 1)]
            for line, at in lines:
                points = cells_origin(cells) + line @ cells[1]
                on_foot = smooth_outline(outline, points, 400)
                xy = (points + 0.5) * PIXEL_CM
                for where, color in ((~on_foot, GRID_LINE), (on_foot, 'white')):
                    ax.plot(np.where(where, xy[:, 1], np.nan), xy[:, 0], color=color, lw=0.5 if at in (0, 1) else 0.35)
            if name == 'target':
                credit_circle(ax, cell_xy((row, col), (PIXEL_CM, PIXEL_CM)))
        foot_panel(f'c_{name}', fitted_cells, *centered(image.shape))
    return dict(tempmin=low, tempmax=high)


def toe_inset(weight, outline):
    """Fig. 1(b)'s inset: the pixel box (rows, cols) over the zeros between the toes, that is the pixels inside the ramp cut as
    steep and cold, in the foot's upper 40 %; as wide as the inset panel shows at ZOOM, 1.5 times as tall."""
    rows = np.flatnonzero(outline.any(1))
    deep = ndimage.distance_transform_edt(outline) * PIXEL_CM * 10 > EDGE_MM
    upper = np.arange(outline.shape[0])[:, None] < rows[0] + 0.4 * len(rows)
    center_col = np.argwhere((weight == 0) & deep & upper)[:, 1].mean()
    width = int(0.9 * FOOT_CANVAS_CM[0] / ZOOM / PIXEL_CM)
    first_col, first_row = int(round(center_col + 0.5 - width / 2)), max(rows[0] - 1, 0)
    return slice(first_row, first_row + int(1.5 * width)), slice(first_col, first_col + width)


def weight_panels(pixels):
    """Fig. 1(b): the weights of the target's pixels, whole and its toes at ZOOM, and where the inset's box lies on both panels."""
    image, side = pixels['images']['target'], pixels['side']
    outline = as_captured(pixels['outlines']['target'], side)
    weight = as_captured(reliability(image, pixels['outlines']['target'], MM_PER_CSV_PIXEL), side) * outline
    rows, cols = toe_inset(weight, outline)
    grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in weight.shape), indexing='ij'), -1)
    foot = smooth_outline(outline, grid, grid.shape[:2])
    fine = np.where(foot, np.kron(weight, np.ones((UPSAMPLE, UPSAMPLE))), np.nan)

    def weights(ax, rows=slice(0, weight.shape[0]), cols=slice(0, weight.shape[1])):
        window = tuple(slice(s.start * UPSAMPLE, s.stop * UPSAMPLE) for s in (rows, cols))
        extent = (cols.start * PIXEL_CM, cols.stop * PIXEL_CM, rows.stop * PIXEL_CM, rows.start * PIXEL_CM)
        ax.imshow(fine[window], extent=extent, cmap=WEIGHT, vmin=0, vmax=1, interpolation='nearest')
        ax.contour(foot[window], levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    left, top = centered(weight.shape)
    foot_panel('b_target', weights, left, top)
    inset_left = (cols.start + cols.stop) / 2 * PIXEL_CM - FOOT_CANVAS_CM[0] / (2 * ZOOM)
    inset_top = rows.start * PIXEL_CM - INSET_DROP_MM / (FOOT_MM_PER_CM * ZOOM)
    foot_panel('b_toes', lambda ax: weights(ax, rows, cols), inset_left, inset_top, ZOOM)

    box = dict(l=(cols.start, left, inset_left), t=(rows.start, top, inset_top), r=(cols.stop, left, inset_left), b=(rows.stop, top, inset_top))
    return {f'zb{edge}': page(at * PIXEL_CM, whole) for edge, (at, whole, _) in box.items()} | \
           {f'zf{edge}': page(at * PIXEL_CM, inset, ZOOM) for edge, (at, _, inset) in box.items()}


def input_panels(cells, planes, feet):
    """Fig. 1(d): the model's inputs d, r and p (mean and SD) on the cells, from the planes of the two-foot reading."""
    cm = cells['cm']
    extent = (0, GRID[1] * cm[1], GRID[0] * cm[0], 0)
    deviation = dict(cmap='RdBu_r', vmin=-DEVIATION_LIMIT, vmax=DEVIATION_LIMIT)
    for name, plane, valid, foot, style in [('d', planes[0], cells['mask'], 'target', deviation), ('r', planes[2], planes[3] > 0, 'other', deviation),
                                            ('p_mean', planes[4], cells['mask'], 'target', deviation),
                                            ('p_sd', planes[5], cells['mask'], 'target', dict(cmap='Purples', vmin=0, vmax=SPREAD_LIMIT))]:
        def input_map(ax):
            smooth_map(ax, plane, valid, extent, feet[foot], **style)
            if name == 'd':
                credit_circle(ax, cell_xy(lesion_center(cells['zone']), cm))
        foot_panel(f'd_{name}', input_map, *centered(GRID, cm))


def output_panel(cells, outcome, foot, angiosomes):
    """Fig. 1(f): the output of the two-foot reading as margin over the threshold, where its labels point, and the artery of
    the territory its peak lies in."""
    cm = cells['cm']
    left, top = centered(GRID, cm)
    foot_panel('f_two_foot', lambda ax: margin_map(ax, outcome, cells, foot, toe_edge=True), left, top)
    (lesion_x, lesion_y), (peak_x, peak_y) = (cell_xy(cell, cm) for cell in (lesion_center(cells['zone']), outcome['peak']))
    artery = ARTERIES[ANGIOSOMES[[cells[outcome['peak']] for cells in angiosomes].index(True)]]
    return dict(lesionx=page(lesion_x, left), lesiony=page(lesion_y, top), peakx=page(peak_x, left), peaky=page(peak_y, top),
                toeline=page(TOE_ROWS * cm[0], top)), artery


def framework(out):
    PANELS.mkdir(parents=True, exist_ok=True)
    lesion = typical_case()
    pixels = case_pixels(lesion)
    cells, planes, readings = case_readings(lesion)
    feet = {foot: outline_on_cells(pixels['outlines'][foot], pixels['cells'][foot]) for foot in pixels['outlines']}

    width_cm, height_cm = FOOT_CANVAS_CM
    lengths = dict(footw=width_cm * FOOT_MM_PER_CM, footh=height_cm * FOOT_MM_PER_CM, creditradius=LOCATED_CM * FOOT_MM_PER_CM)
    lengths |= capture_panel() | foot_panels(pixels) | weight_panels(pixels)
    input_panels(cells, planes['two_foot'], feet)
    marks, artery = output_panel(cells, case_outcome('two_foot', readings['two_foot'], cells), feet['target'], inaoe_pairs()[0]['angio'][lesion.foot])
    lengths |= marks
    values = {name: f'{value:.2f}' for name, value in lengths.items()}
    values |= dict(deviationlimit=f'{DEVIATION_LIMIT:g}', sdmax=f'{SPREAD_LIMIT:g}', zoom=f'{ZOOM:g}', peakartery=artery)
    bars = dict(temperature='inferno', weight=WEIGHT, deviation='RdBu_r', sd='Purples', margin='cividis')
    bar_ends = [color_strip(f'bar_{name}', cmap) for name, cmap in bars.items()]
    (PANELS / 'values.tex').write_text(''.join([*bar_ends, *(f'\\def\\{name}{{{value}}}\n' for name, value in values.items())]))

    subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '../framework.tex'], cwd=BUILD, check=True, capture_output=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BUILD / 'framework.pdf', out / 'fig1_framework.pdf')
    subprocess.run(['pdftoppm', '-png', '-r', '300', '-singlefile', out / 'fig1_framework.pdf', out / 'fig1_framework'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    framework(parser.parse_args().out)
