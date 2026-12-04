"""How the figures draw a foot: the feet fit to be drawn, a thermogram's pixels or the layer's cells as a smooth field inside the foot's smooth
outline, the mean sole, the labels beside and under a foot, the circle in which a mark is credited, and an image turned back as the camera
saw it."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Polygon
from scipy import ndimage

from comparison.criteria import LOCATED_CM
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.style import INK
from layer.atlas import ATLAS_OUTLINE, GRID, cells_origin
from layer.cells import trimmed_outline

UPSAMPLE = 8         # display pixels per cell side in the foot maps
PAD = 7              # empty cells around the layer's, so that a foot reaching past them is drawn whole (6.3 cells at most, the hallux of CG024)
UNREAD = '#dcdcdc'   # cells of the foot without a value: an input without enough skin, or a detector's unread rim
PIXEL_CM = MM_PER_CSV_PIXEL / 10    # of INAOE's thermograms
STRAIGHT_CM = 5.0    # the longest straight stretch along the side of a foot drawn as an example


def round_sided(unit, side):
    """Whether no side of an INAOE foot's outline stays within one pixel's width for more than STRAIGHT_CM, which would read as a foot cut
    by its image."""
    temp, _ = load_foot(unit, side)
    outline = trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)
    rows, stretch = np.flatnonzero(outline.any(1)), int(STRAIGHT_CM / PIXEL_CM) + 1
    sides = outline[rows].argmax(1), outline[rows, ::-1].argmax(1)
    return min(np.ptp(np.lib.stride_tricks.sliding_window_view(edge, stretch), axis=1).min() for edge in sides) > 1


def pixel_grid(shape):
    """An image's points (row, col) on UPSAMPLE display pixels per pixel."""
    return np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in shape), indexing='ij'), -1)


def cells_grid(cells):
    """The image's points (row, col) on UPSAMPLE display pixels per cell, the layer's cells with PAD more on every side."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    return cells_origin(cells) + np.stack(np.meshgrid(u, v, indexing='ij'), -1) @ cells[1]


def padded(extent):
    """The extent of the layer's cells with PAD more on every side."""
    left, right, bottom, top = extent
    x, y = PAD * (right - left) / GRID[1], PAD * (bottom - top) / GRID[0]
    return left - x, right + x, bottom + y, top - y


def smooth_outline(outline, points):
    """Whether image points lie inside a foot's pixel outline, its edge smoothed over one pixel: the one outline that every foot panel
    draws, on the image or on the layer's cells."""
    pad = 4
    field = ndimage.gaussian_filter(np.pad(outline, pad).astype(float), 1)
    return ndimage.map_coordinates(field, np.moveaxis(points, -1, 0) + pad, order=1) > 0.5


def draw_outline(ax, foot, extent):
    ax.contour(foot, levels=[0.5], colors=INK, linewidths=0.6, extent=extent, origin='upper')


def foot_image(ax, image, outline, points, extent, **style):
    """A foot's native image at a display grid's points, bilinear between pixel centers and cut by its smooth outline; returns the drawn
    image."""
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    fine = ndimage.map_coordinates(image[tuple(nearest)], np.moveaxis(points, -1, 0), order=1, mode='nearest')
    foot = smooth_outline(outline, points)
    drawn = ax.imshow(np.where(foot, fine, np.nan), extent=extent, interpolation='antialiased', **style)
    draw_outline(ax, foot, extent)
    return drawn


def image_map(ax, image, outline, pixel_cm=PIXEL_CM, **style):
    """A foot's native image on its own pixels, in cm."""
    rows, cols = image.shape
    return foot_image(ax, image, outline, pixel_grid(image.shape), (0, cols * pixel_cm, rows * pixel_cm, 0), **style)


def thermogram_on_cells(ax, image, outline, cells, extent, **style):
    """A foot's native image in smooth_map's frame."""
    return foot_image(ax, image, outline, cells_grid(cells), padded(extent), **style)


def outline_on_cells(outline, cells):
    """The foot's smooth outline in smooth_map's frame."""
    return smooth_outline(outline, cells_grid(cells))


def close_to_foot(ax, foot, extent, margin_cm=0.3):
    """Limits a panel in smooth_map's frame to the foot's own outline."""
    left, right, bottom, top = padded(extent)
    (rows, cols), (across, along) = (np.flatnonzero(foot.any(axis)) for axis in (1, 0)), ((right - left) / foot.shape[1], (bottom - top) / foot.shape[0])
    ax.set_xlim(left + cols[0] * across - margin_cm, left + (cols[-1] + 1) * across + margin_cm)
    ax.set_ylim(top + (rows[-1] + 1) * along + margin_cm, top + rows[0] * along - margin_cm)


def unread_foot(ax, foot, extent):
    """The foot's own outline (outline_on_cells) and its inside in light gray, under what a detector reads of it."""
    ax.imshow(np.where(foot, 0.0, np.nan), extent=padded(extent), cmap=ListedColormap([UNREAD]), interpolation='antialiased')
    draw_outline(ax, foot, padded(extent))


def filled(values, has_value):
    """A map of the cells where one without a value takes that of the nearest one that has one."""
    return values[tuple(ndimage.distance_transform_edt(~has_value, return_distances=False, return_indices=True))]


def smooth_map(ax, values, shown, extent, foot, **style):
    """Cell values drawn as a field rather than as blocks: bilinear between cell centers, cut by the shown cells' outline smoothed over three
    quarters of a cell, so that the cell blocks and the teeth where a slanted edge crosses the cell rows do not read as an outline. The
    unread_foot lies under the field, so a cell without a value is never the white of a zero.
    Returns the image, whose extent the fine field shares, and the fine field (NaN outside), for contours."""
    unread_foot(ax, foot, extent)
    extent = padded(extent)
    shown, values = np.pad(shown, PAD), np.pad(values, PAD, mode='edge')
    fine = ndimage.zoom(filled(values, shown), UPSAMPLE, order=1, mode='nearest', grid_mode=True)
    untoothed = ndimage.binary_opening(shown, structure=np.ones((3, 1), bool))    # a tooth is one cell row tall
    inside = ndimage.gaussian_filter(ndimage.zoom(untoothed.astype(float), UPSAMPLE, order=0, grid_mode=True), 0.75 * UPSAMPLE) > 0.5
    fine = np.where(inside & foot, fine, np.nan)
    return ax.imshow(fine, extent=extent, interpolation='antialiased', **style), fine


def cell_xy(cell, cm):
    """(x, y) in cm from the grid's corner of the center of a (row, col) cell, or of a point between cells."""
    return (cell[1] + 0.5) * cm[1], (cell[0] + 0.5) * cm[0]


def mean_sole(ax, cm, **style):
    """The mean sole's outline on the layer's cells of (row, col) size cm, toes up and the medial edge at the left; returns its patch."""
    size = np.array(GRID) * cm
    return ax.add_patch(Polygon((np.load(ATLAS_OUTLINE) * size)[:, ::-1], **style))


def under(ax, text):
    """A line under a foot panel."""
    ax.text(0.5, -0.03, text, transform=ax.transAxes, ha='center', va='top', fontsize=plt.rcParams['legend.fontsize'])


def label(ax, text, xy, start):
    """A label beside a foot panel, on the side of its start, a point beside the foot, with a line from there to the point that it names; the panel
    keeps its scale."""
    limits = ax.get_xlim(), ax.get_ylim()
    for color, width in (('white', 1.8), (INK, 0.7)):
        ax.plot(*zip(start, xy), color=color, lw=width, clip_on=False, zorder=3.5)
    ax.set(xlim=limits[0], ylim=limits[1])
    ha, gap = ('left', 0.25) if start[0] > xy[0] else ('right', -0.25)
    ax.text(start[0] + gap, start[1], text, ha=ha, va='center', linespacing=1.15, fontsize=plt.rcParams['legend.fontsize'])


def credit_circle(ax, center, width=0.9):
    """The 2 cm credit circle around the lesion's center, black dashes over a white line, so that it reads on every map."""
    ax.add_patch(Circle(center, LOCATED_CM, fill=False, ec='white', lw=2.1 * width, clip_on=False))
    ax.add_patch(Circle(center, LOCATED_CM, fill=False, ec=INK, lw=width, ls=(0, (3, 1.8)), clip_on=False))
