"""Figure 1: from a foot's outline to a located alarm on one foot, and where the other foot enters if it is imaged, on the case of
Figure 4 and one thermogram of another camera. The
image panels and the values their labels show are written here, each by the function of its panel, and composed by
framework.tex, whose panel (e) draws the model; every foot panel shares one print scale. Needs the reported run, INAOE's and
IAC-TecMed's thermograms, pdflatex and pdftoppm.

    uv run python -m figures.framework [--out <dir>]
"""
import argparse
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from scipy import ndimage

from comparison.criteria import LOCATED_CM, tables
from data.external import OUTLINES, iac_capture
from data.inaoe import MM_PER_CSV_PIXEL
from figures.example import BUILD as LESIONS
from figures.example import case_outcome, case_pixels, case_readings, margin_map, operating_points, temperature_range, typical_case
from figures.feet import PIXEL_CM, UPSAMPLE, as_captured, cell_xy, credit_circle, image_map, outline_on_cells, smooth_map, smooth_outline
from figures.style import MM, ZERO
from layer.atlas import GRID, cells_origin
from layer.cells import EDGE_MM, reliability
from lesions.placement import lesion_center

BUILD = Path('figures/.build')     # of LaTeX
PANELS = BUILD / 'panels'
WEIGHT = LinearSegmentedColormap.from_list('weight', ['#1f2d44', '#a9bdd8'])    # weight 0 dark, so the rim's ramp and the zeros between toes show on the sole
INSET_DROP_MM = 3.0    # how far Fig. 1(b)'s inset starts below its panel's top
GRID_LINE = '#8c8c8c'    # Fig. 1(c): the layer's cells outside the foot; white on it
FOOT_PANEL_MM = (16.2, 37.4)    # every foot panel of Fig. 1, width and height on the page
FOOT_MARGIN_CM = 0.3    # its room around the larger of the case's two feet, which sets the print scale
ZOOM = 2.5    # Fig. 1(b)'s inset of the toes
CAPTURE = 'ESP006_T15'    # Fig. 1(a)'s IAC-TecMed capture: of the captures whose two rough outlines agree, the one whose two rough outlines agree at the median Dice
CAPTURE_MARGIN_CM = 1.4    # what Fig. 1(a) shows of that frame around its two feet
LABEL_MM = 3.5    # a line of Fig. 1(f)'s labels
DEVIATION_LIMIT, SPREAD_LIMIT = 2.5, 1.6    # degC, the ends of Fig. 1(d)'s two color bars


class Canvas(NamedTuple):
    """What every foot panel shows, width and height in cm of foot, at one print scale."""
    width: float
    height: float
    mm_per_cm: float

    @classmethod
    def around(cls, images):
        rows, cols = (max(image.shape[axis] for image in images) * PIXEL_CM + 2 * FOOT_MARGIN_CM for axis in (0, 1))
        scale = min(FOOT_PANEL_MM[0] / cols, FOOT_PANEL_MM[1] / rows)
        return cls(FOOT_PANEL_MM[0] / scale, FOOT_PANEL_MM[1] / scale, scale)

    def centered(self, shape, cell_cm=(PIXEL_CM, PIXEL_CM)):
        """The (left, top) in cm that centers an image of shape rows x cols, its pixels or cells of cell_cm, on a foot panel."""
        return shape[1] * cell_cm[1] / 2 - self.width / 2, shape[0] * cell_cm[0] / 2 - self.height / 2

    def page(self, cm, origin, zoom=1):
        """A distance in cm on a foot panel as mm on the page from the panel's edge."""
        return (cm - origin) * self.mm_per_cm * zoom


def foot_panel(canvas, name, draw_foot, left, top, zoom=1):
    """One foot drawn by draw_foot(ax) in cm, toes up, saved at Fig. 1's print scale times zoom with nothing around it,
    for the TikZ figure to place: the panel shows the canvas / zoom from (left, top), so the stages share one scale."""
    fig = plt.figure(figsize=(FOOT_PANEL_MM[0] * MM, FOOT_PANEL_MM[1] * MM))
    fig.set_layout_engine('none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    draw_foot(ax)
    ax.set_xlim(left, left + canvas.width / zoom)
    ax.set_ylim(top + canvas.height / zoom, top)
    fig.savefig(PANELS / f'{name}.png', dpi=600, transparent=True)
    plt.close(fig)


def color_strip(name, cmap, n=1200):
    """A color bar's gradient alone, left to right, for TikZ to label; returns the TikZ colors of its ends, with which
    an end beyond which values are clipped is drawn pointed."""
    plt.imsave(PANELS / f'{name}.png', np.linspace(0, 1, n)[None].repeat(32, 0), cmap=cmap)    # 32 rows: 600 ppi over the bar's 1.3 mm
    ends = plt.get_cmap(cmap)([0.0, 1.0])
    return ''.join(f'\\definecolor{{{name}_{end}}}{{HTML}}{{{to_hex(color)[1:].upper()}}}\n' for end, color in zip(('low', 'high'), ends))


def degree_ticks(low, high):
    """The even degrees inside a color bar's range, for TikZ."""
    return ', '.join(str(degree) for degree in range(2 * int(np.ceil(low / 2)), int(high) + 1, 2))


def spread_labels(pointers):
    """The panel's labels beside it, in the order of what they point at: TikZ's x/y/height/text of each, in mm, the heights as near to
    their targets as LABEL_MM for every line lets them be."""
    pointers = sorted(pointers, key=lambda pointer: pointer[1])
    room = np.array([LABEL_MM * (1 + text.count('\\\\')) for _, _, text in pointers])
    offsets = np.cumsum(room) - room / 2
    start = np.mean([y for _, y, _ in pointers] - offsets)
    return ', '.join(f'{x:.2f}/{y:.2f}/{start + offset:.2f}/{{{text}}}' for (x, y, text), offset in zip(pointers, offsets))


def capture_panel():
    """Fig. 1(a)'s capture from another camera: the thermal frame around both feet and the outline that each is read on."""
    capture = iac_capture(CAPTURE)
    frame, cm = capture['temp'], capture['pixel_mm'] / 10
    outlines = np.load(OUTLINES / 'read_IAC' / f'{CAPTURE}.npz')
    read = outlines['image_left'] | outlines['image_right']
    rows, cols = np.flatnonzero(read.any(1)), np.flatnonzero(read.any(0))
    left, top = cols[0] * cm - CAPTURE_MARGIN_CM, rows[0] * cm - CAPTURE_MARGIN_CM
    width, height = (cols[-1] + 1) * cm + CAPTURE_MARGIN_CM - left, (rows[-1] + 1) * cm + CAPTURE_MARGIN_CM - top
    width_mm = FOOT_PANEL_MM[1] * width / height
    low, high = np.percentile(frame[read], [1, 99.5])
    extent = (0, frame.shape[1] * cm, frame.shape[0] * cm, 0)

    fig = plt.figure(figsize=(width_mm * MM, FOOT_PANEL_MM[1] * MM))
    fig.set_layout_engine('none')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.imshow(frame, extent=extent, cmap='inferno', vmin=low, vmax=high, interpolation='bilinear')
    for outline in outlines.values():
        ax.contour(outline, levels=[0.5], colors='white', linewidths=0.9, extent=extent, origin='upper')
    ax.set_xlim(left, left + width)
    ax.set_ylim(top + height, top)
    fig.savefig(PANELS / 'a_capture.png', dpi=600)
    plt.close(fig)
    centers = {f'capture{side}': (np.flatnonzero(outlines[image_side].any(0)).mean() * cm - left) / width * width_mm
               for side, image_side in dict(right='image_left', left='image_right').items()}
    return dict(capturew=width_mm, capturemin=low, capturemax=high) | centers, dict(captureticks=degree_ticks(low, high))


def foot_panels(canvas, pixels):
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
        foot_panel(canvas, f'a_{name}', thermogram, *canvas.centered(image.shape))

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
        foot_panel(canvas, f'c_{name}', fitted_cells, *canvas.centered(image.shape))
    return dict(tempmin=low, tempmax=high), dict(tempticks=degree_ticks(low, high))


def toe_inset(canvas, weight, outline):
    """Fig. 1(b)'s inset: the pixel box (rows, cols) over the zeros between the toes, that is the pixels inside the ramp cut as
    steep and cold, in the foot's upper 40 %, or over the middle of the toes where no such pixel is cut; as wide as the inset panel
    shows at ZOOM, 1.5 times as tall."""
    rows = np.flatnonzero(outline.any(1))
    deep = ndimage.distance_transform_edt(outline) * PIXEL_CM * 10 > EDGE_MM
    upper = np.arange(outline.shape[0])[:, None] < rows[0] + 0.4 * len(rows)
    between = (weight == 0) & deep & upper
    center_col = np.argwhere(between if between.any() else outline & upper)[:, 1].mean()
    width = int(0.9 * canvas.width / ZOOM / PIXEL_CM)
    first_col, first_row = int(round(center_col + 0.5 - width / 2)), max(rows[0] - 1, 0)
    return slice(first_row, first_row + int(1.5 * width)), slice(first_col, first_col + width)


def weight_panels(canvas, pixels):
    """Fig. 1(b): the weights of the target's pixels, whole and its toes at ZOOM, and where the inset's box lies on both panels."""
    image, side = pixels['images']['target'], pixels['side']
    outline = as_captured(pixels['outlines']['target'], side)
    weight = as_captured(reliability(image, pixels['outlines']['target'], MM_PER_CSV_PIXEL), side) * outline
    rows, cols = toe_inset(canvas, weight, outline)
    grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in weight.shape), indexing='ij'), -1)
    foot = smooth_outline(outline, grid, grid.shape[:2])
    fine = np.where(foot, np.kron(weight, np.ones((UPSAMPLE, UPSAMPLE))), np.nan)

    def weights(ax, rows=slice(0, weight.shape[0]), cols=slice(0, weight.shape[1])):
        window = tuple(slice(s.start * UPSAMPLE, s.stop * UPSAMPLE) for s in (rows, cols))
        extent = (cols.start * PIXEL_CM, cols.stop * PIXEL_CM, rows.stop * PIXEL_CM, rows.start * PIXEL_CM)
        ax.imshow(fine[window], extent=extent, cmap=WEIGHT, vmin=0, vmax=1, interpolation='nearest')
        ax.contour(foot[window], levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    left, top = canvas.centered(weight.shape)
    foot_panel(canvas, 'b_target', weights, left, top)
    inset_left = (cols.start + cols.stop) / 2 * PIXEL_CM - canvas.width / (2 * ZOOM)
    inset_top = rows.start * PIXEL_CM - INSET_DROP_MM / (canvas.mm_per_cm * ZOOM)
    foot_panel(canvas, 'b_toes', lambda ax: weights(ax, rows, cols), inset_left, inset_top, ZOOM)

    box = dict(l=(cols.start, left, inset_left), t=(rows.start, top, inset_top), r=(cols.stop, left, inset_left), b=(rows.stop, top, inset_top))
    return {f'zb{edge}': canvas.page(at * PIXEL_CM, whole) for edge, (at, whole, _) in box.items()} | \
           {f'zf{edge}': canvas.page(at * PIXEL_CM, inset, ZOOM) for edge, (at, _, inset) in box.items()}


def input_panels(canvas, cells, planes, feet):
    """Fig. 1(d): the model's inputs d, p (mean and SD) and r on the cells, from the planes of the two-foot reading, the only one with r."""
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
        foot_panel(canvas, f'd_{name}', input_map, *canvas.centered(GRID, cm))


def output_panel(canvas, cells, outcome, foot):
    """Fig. 1(f): the output of the one-foot reading as margin over the threshold, and its labels."""
    cm = cells['cm']
    left, top = canvas.centered(GRID, cm)
    foot_panel(canvas, 'f_one_foot', lambda ax: margin_map(ax, outcome, cells, foot), left, top)
    at = lambda cell: (canvas.page((cell[1] + 0.5) * cm[1], left), canvas.page((cell[0] + 0.5) * cm[0], top))
    (lesion_x, lesion_y), peak, read = at(lesion_center(cells['zone'])), at(outcome['mark']), ~np.isnan(outcome['margins'])
    credit = LOCATED_CM * canvas.mm_per_cm
    over = np.argwhere(np.nan_to_num(outcome['margins'], nan=-9) >= 0)
    edge_row = int(0.8 * GRID[0])
    rim = (np.flatnonzero(read[edge_row])[-1] + np.flatnonzero(cells['mask'][edge_row])[-1]) / 2 + 0.5
    pointers = [(*at(over[over[:, 1].argmax()]), 'threshold, $t$'), (peak[0] + 0.9, peak[1], 'mark'),
                (lesion_x + 0.8 * credit, lesion_y + 0.6 * credit, '2\\,cm around the\\\\[-0.3ex]lesion\'s center')]
    if (cells['mask'] & ~read).any():
        pointers.append((*at((edge_row, rim)), 'not read'))
    return dict(pointers=spread_labels(pointers))


def framework(out):
    PANELS.mkdir(parents=True, exist_ok=True)
    table = tables(LESIONS)
    points = operating_points(table)
    lesion = typical_case(table, points)
    pixels = case_pixels(lesion)
    cells, planes, readings = case_readings(lesion)
    feet = {foot: outline_on_cells(pixels['outlines'][foot], pixels['cells'][foot]) for foot in pixels['outlines']}

    canvas = Canvas.around(pixels['images'].values())
    (capture, capture_ticks), (foot, foot_ticks) = capture_panel(), foot_panels(canvas, pixels)
    lengths = dict(footw=FOOT_PANEL_MM[0], footh=FOOT_PANEL_MM[1]) | capture | foot | weight_panels(canvas, pixels)
    input_panels(canvas, cells, planes['two_foot'], feet)
    labels = output_panel(canvas, cells, case_outcome(readings['one_foot'], points['one_foot'], cells), feet['target'])
    values = {name: f'{value:.2f}' for name, value in lengths.items()} | capture_ticks | foot_ticks | labels
    values |= dict(deviationlimit=f'{DEVIATION_LIMIT:g}', sdmax=f'{SPREAD_LIMIT:g}', zoom=f'{ZOOM:g}')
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
