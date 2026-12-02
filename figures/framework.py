"""Figure 1: from a foot's outline to a located alarm, on the case of Figure 4 and one thermogram of another camera. The
image panels and the values their labels show are written here and composed by framework.tex, whose panel (e) draws the
model; every foot panel shares one print scale. Needs pdflatex and pdftoppm.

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
from data.inaoe import GRID, MM_PER_CSV_PIXEL
from figures.example import (UPSAMPLE, case_outcome, case_pixels, case_planes, case_readings, cell_origin, credit_circle, margin_map, outline_on_cells,
                             smooth_map, smooth_outline, temperature_range, typical_case)
from figures.style import MM, MODEL, ZERO
from layer.cells import EDGE_MM, TOE_ROWS, reliability

BUILD = Path('figures/.build')
PANELS = BUILD / 'panels'
WEIGHT = LinearSegmentedColormap.from_list('weight', ['#1f2d44', '#a9bdd8'])    # weight 0 dark, so the rim's ramp and the zeros between toes show on the sole
OUTLINE_GIVEN = '#7fd4e8'    # Fig. 1(a): the dataset's outline, from the visible image
INSET_DROP_MM = 3.0    # how far Fig. 1(b)'s inset starts below its panel's top
GRID_LINE = '#8c8c8c'    # Fig. 1(c): the layer's cells outside the foot; white on it
FOOT_MM_PER_CM = 1.7    # Fig. 1's print scale: millimeters on the page per centimeter of foot
FOOT_CANVAS_CM = (8.8, 22.0)    # every foot panel of Fig. 1: the case's native image with a margin on every side
ZOOM = 2.5    # Fig. 1(b)'s inset of the toes
CAPTURE = 'ESP006_T15'    # Fig. 1(a)'s IAC-TecMed capture: of the 72 kept, the one whose two outlines agree at the median Dice
CAPTURE_MARGIN_CM = 1.4    # what Fig. 1(a) shows of that frame around its two feet


def image_map(ax, image, outline, pixel_cm, **style):
    """A foot's image drawn smooth, bilinear between pixel centers, and cut by its smooth outline."""
    rows, cols = image.shape
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in image.shape), indexing='ij'), -1)
    fine = ndimage.map_coordinates(image[tuple(nearest)], grid.reshape(-1, 2).T, order=1, mode='nearest').reshape(grid.shape[:2])
    foot = smooth_outline(outline, grid, grid.shape[:2])
    extent = (0, cols * pixel_cm, rows * pixel_cm, 0)
    shown = ax.imshow(np.where(foot, fine, np.nan), extent=extent, interpolation='antialiased', **style)
    ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    return shown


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


def centered(shape, cell_cm):
    """The (left, top) in cm that centers an image of shape rows x cols, cells of cell_cm, on a foot panel."""
    return shape[1] * cell_cm[1] / 2 - FOOT_CANVAS_CM[0] / 2, shape[0] * cell_cm[0] / 2 - FOOT_CANVAS_CM[1] / 2


def color_strip(name, cmap, n=1200):
    """A color bar's gradient alone, left to right, for TikZ to label; returns the TikZ colors of its ends, with which
    an end beyond which values are clipped is drawn pointed."""
    plt.imsave(PANELS / f'{name}.png', np.linspace(0, 1, n)[None].repeat(32, 0), cmap=cmap)    # 32 rows: 600 ppi over the bar's 1.3 mm
    ends = plt.get_cmap(cmap)([0.0, 1.0])
    return ''.join(f'\\definecolor{{{name}_{end}}}{{HTML}}{{{to_hex(color)[1:].upper()}}}\n' for end, color in zip(('low', 'high'), ends))


def toe_inset(weight, outline, pixel_cm):
    """Fig. 1(b)'s inset: the pixel box (rows, cols) over the zeros between the toes, that is the pixels inside the
    ramp cut as steep and cold, in the foot's upper 40 %; as wide as the inset panel shows at ZOOM, 1.5 times as tall."""
    rows = np.flatnonzero(outline.any(1))
    deep = ndimage.distance_transform_edt(outline) * pixel_cm * 10 > EDGE_MM
    upper = np.arange(outline.shape[0])[:, None] < rows[0] + 0.4 * len(rows)
    center_col = np.argwhere((weight == 0) & deep & upper)[:, 1].mean()
    width = int(0.9 * FOOT_CANVAS_CM[0] / ZOOM / pixel_cm)
    first_col, first_row = int(round(center_col + 0.5 - width / 2)), max(rows[0] - 1, 0)
    return slice(first_row, first_row + int(1.5 * width)), slice(first_col, first_col + width)


def capture_panel():
    """Fig. 1(a)'s capture from another camera: the thermal frame around both feet, the outline its feet are read on and
    the dataset's outline from the visible image, dashed. Returns the panel's width in mm, at the foot panels' height,
    and its temperature range."""
    capture = iac_capture(CAPTURE)
    frame = capture['feet']['L'][0]
    read = capture['feet']['L'][1] | capture['feet']['R'][1][:, ::-1]
    given = capture['given']['L'] | capture['given']['R'][:, ::-1]
    cm = capture['pixel_mm'] / 10
    rows, cols = np.flatnonzero(read.any(1)), np.flatnonzero(read.any(0))
    left, top = cols[0] * cm - CAPTURE_MARGIN_CM, rows[0] * cm - CAPTURE_MARGIN_CM
    width, height = (cols[-1] + 1) * cm + CAPTURE_MARGIN_CM - left, (rows[-1] + 1) * cm + CAPTURE_MARGIN_CM - top
    height_mm = FOOT_CANVAS_CM[1] * FOOT_MM_PER_CM
    width_mm = height_mm * width / height
    shown_range = np.percentile(frame[read], [1, 99.5])
    extent = (0, frame.shape[1] * cm, frame.shape[0] * cm, 0)

    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM))
    fig.set_layout_engine('none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(frame, extent=extent, cmap='inferno', vmin=shown_range[0], vmax=shown_range[1], interpolation='bilinear')
    ax.contour(given, levels=[0.5], colors=MODEL, linewidths=1.5, extent=extent, origin='upper')    # a dark edge under the dashes
    ax.contour(given, levels=[0.5], colors=OUTLINE_GIVEN, linewidths=0.8, linestyles=[(0, (2.5, 1.5))], extent=extent, origin='upper')
    ax.contour(read, levels=[0.5], colors='white', linewidths=0.9, extent=extent, origin='upper')
    ax.set_xlim(left, left + width)
    ax.set_ylim(top + height, top)
    fig.savefig(PANELS / 'a_capture.png', dpi=600)
    plt.close(fig)
    print(f'Fig. 1(a) {CAPTURE}: agreement {capture["agreement"]:.3f}, kept {bool(capture["kept"])}, scale {width_mm / width:.2f} mm per cm')
    return width_mm, shown_range


def framework(out):
    """The image panels, stage by stage: (a) the outlines, set on another camera's frame or given with INAOE's feet, here the
    case's, its right foot with the planted lesion;
    (b) the target's pixel weights, whole and its toes at ZOOM; (c) the layer's cells fitted to each foot, the right foot
    mirrored; (d) the inputs d, p and r on the cells; (f) the output of the two-foot reading as margin over the threshold.
    (e), the U-Net, is drawn in TikZ."""
    PANELS.mkdir(parents=True, exist_ok=True)
    lesion = typical_case()
    pixels = case_pixels(lesion)
    feet, readings = case_readings(lesion)
    pixel_cm = MM_PER_CSV_PIXEL / 10
    pixel = (pixel_cm, pixel_cm)
    as_captured = lambda image: image[:, ::-1] if pixels['side'] == 'R' else image    # load_foot mirrors a right foot
    native = {'target': pixels['target'], 'other': pixels['other']}
    temp_range = temperature_range(pixels)
    thermal = dict(cmap='inferno', vmin=temp_range[0], vmax=temp_range[1])
    capture_width, capture_range = capture_panel()

    for name, image in native.items():
        outline = pixels[f'{name}_outline']
        flip = as_captured if name == 'target' else (lambda i: i) if pixels['side'] == 'R' else (lambda i: i[:, ::-1])
        def thermogram(ax):
            image_map(ax, flip(image), flip(outline), pixel_cm, **thermal)
            if name == 'target':    # the planted lesion's center, with the 2 cm credit circle of (f)
                row, col = pixels['center']
                credit_circle(ax, (((image.shape[1] - 1 - col if pixels['side'] == 'R' else col) + 0.5) * pixel_cm, (row + 0.5) * pixel_cm))
        foot_panel(f'a_{name}', thermogram, *centered(image.shape, pixel))

        def fitted_cells(ax):
            image_map(ax, image, outline, pixel_cm, **thermal)
            origin, basis = cell_origin(pixels[f'{name}_cells']), pixels[f'{name}_cells'][1]
            span = np.linspace(0, 1, 400)
            lines = [(np.stack([np.full(400, u), span], 1), u) for u in np.linspace(0, 1, GRID[0] // 16 + 1)]
            lines += [(np.stack([span, np.full(400, v)], 1), v) for v in np.linspace(0, 1, GRID[1] // 8 + 1)]
            for line, at in lines:
                points = origin + line @ basis
                on_foot = smooth_outline(outline, points, 400)
                xy = (points + 0.5) * pixel_cm
                for where, color in ((~on_foot, GRID_LINE), (on_foot, 'white')):
                    ax.plot(np.where(where, xy[:, 1], np.nan), xy[:, 0], color=color, lw=0.5 if at in (0, 1) else 0.35)
            if name == 'target':
                credit_circle(ax, tuple((pixels['center'][::-1] + 0.5) * pixel_cm))
        foot_panel(f'c_{name}', fitted_cells, *centered(image.shape, pixel))    # both feet as the layer reads them: the right foot mirrored

    outline = as_captured(pixels['target_outline'])
    weight = as_captured(reliability(pixels['target'], pixels['target_outline'], MM_PER_CSV_PIXEL)) * outline
    rows, cols = toe_inset(weight, outline, pixel_cm)
    def weights(ax, rows=slice(None), cols=slice(None)):
        grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in weight.shape), indexing='ij'), -1)
        foot = smooth_outline(outline, grid, grid.shape[:2])
        fine = np.where(foot, np.kron(weight, np.ones((UPSAMPLE, UPSAMPLE))), np.nan)
        window = tuple(slice(s.start and s.start * UPSAMPLE, s.stop and s.stop * UPSAMPLE) for s in (rows, cols))
        first_row, first_col = rows.start or 0, cols.start or 0
        shape = np.array(fine[window].shape) / UPSAMPLE
        extent = (first_col * pixel_cm, (first_col + shape[1]) * pixel_cm, (first_row + shape[0]) * pixel_cm, first_row * pixel_cm)
        ax.imshow(fine[window], extent=extent, cmap=WEIGHT, vmin=0, vmax=1, interpolation='nearest')
        ax.contour(foot[window], levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    left, top = centered(weight.shape, pixel)
    foot_panel('b_target', weights, left, top)
    page = lambda cm, origin, zoom=1: (cm - origin) * FOOT_MM_PER_CM * zoom    # cm on a panel to mm from its corner
    box = [page(cols.start * pixel_cm, left), page(rows.start * pixel_cm, top), page(cols.stop * pixel_cm, left), page(rows.stop * pixel_cm, top)]
    inset_left = (cols.start + cols.stop) / 2 * pixel_cm - FOOT_CANVAS_CM[0] / (2 * ZOOM)
    inset_top = rows.start * pixel_cm - INSET_DROP_MM / (FOOT_MM_PER_CM * ZOOM)
    foot_panel('b_toes', lambda ax: weights(ax, rows, cols), inset_left, inset_top, ZOOM)
    frame = [page(cols.start * pixel_cm, inset_left, ZOOM), page(rows.start * pixel_cm, inset_top, ZOOM),
             page(cols.stop * pixel_cm, inset_left, ZOOM), page(rows.stop * pixel_cm, inset_top, ZOOM)]

    zone, cm = feet['zone'], feet['cm']
    extent = (0, zone.shape[1] * cm[1], zone.shape[0] * cm[0], 0)
    foot = {name: outline_on_cells(pixels[f'{name}_outline'], pixels[f'{name}_cells']) for name in native}
    planes = case_planes(lesion)[1]['two_foot'][1][0].numpy()
    deviation_limit, spread_limit = 2.5, 1.6
    for name, plane, valid, side, style in [('d', planes[0], feet['mask'], 'target', 'deviation'), ('r', planes[2], planes[3] > 0, 'other', 'deviation'),
                                            ('p_mean', planes[4], feet['mask'], 'target', 'deviation'), ('p_sd', planes[5], feet['mask'], 'target', 'spread')]:
        colors = dict(cmap='RdBu_r', vmin=-deviation_limit, vmax=deviation_limit) if style == 'deviation' else dict(cmap='Purples', vmin=0, vmax=spread_limit)
        def input_map(ax):
            smooth_map(ax, plane, valid, extent, foot[side], **colors)
            if name == 'd':
                credit_circle(ax, (np.argwhere(zone).mean(0) * cm)[::-1])
        foot_panel(f'd_{name}', input_map, *centered(zone.shape, cm))

    margins, peak, _, _ = case_outcome(lesion, readings['two_foot'], zone, cm, 'two_foot')
    map_left, map_top = centered(zone.shape, cm)
    foot_panel('f_two_foot', lambda ax: margin_map(ax, margins, feet['mask'], foot['target'], zone, cm, peak, toe_edge=True), map_left, map_top)
    lesion_row, lesion_col = np.argwhere(zone).mean(0) * cm

    bars = dict(temperature='inferno', weight=WEIGHT, deviation='RdBu_r', sd='Purples', margin='cividis')
    bar_ends = ''.join(color_strip(f'bar_{name}', cmap) for name, cmap in bars.items())
    width, height = (side * FOOT_MM_PER_CM for side in FOOT_CANVAS_CM)
    values = {'footw': f'{width:.2f}', 'footh': f'{height:.2f}', 'capturew': f'{capture_width:.2f}',
              'tempmin': f'{temp_range[0]:.2f}', 'tempmax': f'{temp_range[1]:.2f}',
              'capturemin': f'{capture_range[0]:.2f}', 'capturemax': f'{capture_range[1]:.2f}',
              'deviationlimit': f'{deviation_limit:g}', 'sdmax': f'{spread_limit:g}', 'zoom': f'{ZOOM:g}',
              'creditradius': f'{LOCATED_CM * FOOT_MM_PER_CM:.2f}',
              'lesionx': f'{page(lesion_col, map_left):.2f}', 'lesiony': f'{page(lesion_row, map_top):.2f}',
              'peakx': f'{page((peak[1] + 0.5) * cm[1], map_left):.2f}', 'peaky': f'{page((peak[0] + 0.5) * cm[0], map_top):.2f}',
              'toeline': f'{page(TOE_ROWS * cm[0], map_top):.2f}'}
    values |= {f'zb{side}': f'{value:.2f}' for side, value in zip('ltrb', box)} | {f'zf{side}': f'{value:.2f}' for side, value in zip('ltrb', frame)}
    (PANELS / 'values.tex').write_text(bar_ends + ''.join(f'\\def\\{name}{{{value}}}\n' for name, value in values.items()))
    subprocess.run(['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '../framework.tex'], cwd=BUILD, check=True, capture_output=True)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BUILD / 'framework.pdf', out / 'fig1_framework.pdf')
    subprocess.run(['pdftoppm', '-png', '-r', '300', '-singlefile', out / 'fig1_framework.pdf', out / 'fig1_framework'], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    framework(parser.parse_args().out)
