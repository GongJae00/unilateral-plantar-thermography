"""How the figures draw a foot: its thermogram on black, as a thermal camera shows it, and what a detector computes over its cells in gray inside
its outline. Both are drawn in cm from the corner of the atlas's cells, the toe tip up and the medial edge at the left, or on the image's own pixels."""
import numpy as np
from matplotlib.patches import Circle, Polygon
from matplotlib.patheffects import withStroke
from scipy import ndimage

from comparison.criteria import LOCATED_CM
from data.layer.atlas import ATLAS_OUTLINE, GRID, cells_origin
from data.layer.cells import trimmed_outline
from data.sets.inaoe import MM_PER_CSV_PIXEL, load_foot
from figures.style import COMPUTED, THERMAL

UPSAMPLE = 8         # display pixels per cell side, or per pixel of an image
PAD = 7              # empty cells around the atlas's, so that a foot reaching past them is drawn whole (6.3 cells at most, the hallux of CG024)
PIXEL_CM = MM_PER_CSV_PIXEL / 10    # of INAOE's thermograms
STRAIGHT_CM = 5.0    # the longest straight stretch along the side of a foot drawn as an example
EDGE = dict(levels=[0.5], colors='#8c8c8c', linewidths=0.5)      # a foot's outline around what is computed


def round_sided(unit, side):
    """Whether no side of an INAOE foot's outline stays within one pixel's width for more than STRAIGHT_CM and its heel ends in a curve, since a
    straight edge would read as a foot cut by its image."""
    temp, _ = load_foot(unit, side)
    outline = trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL)
    rows, stretch = np.flatnonzero(outline.any(1)), int(STRAIGHT_CM / PIXEL_CM) + 1
    sides = outline[rows].argmax(1), outline[rows, ::-1].argmax(1)
    heel_end = outline[rows[-1]].sum() < 0.25 * outline.sum(1).max()
    return heel_end and min(np.ptp(np.lib.stride_tricks.sliding_window_view(edge, stretch), axis=1).min() for edge in sides) > 1


def pixel_grid(shape, pixel_cm=PIXEL_CM):
    """An image's points (row, col) on UPSAMPLE display pixels per pixel, and their extent in cm."""
    points = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in shape), indexing='ij'), -1)
    return points, (0, shape[1] * pixel_cm, shape[0] * pixel_cm, 0)


def cells_grid(cells, cm):
    """An image's points (row, col) on UPSAMPLE display pixels per cell, the atlas's cells with PAD more on every side, and their extent in cm
    for cells of (row, col) size cm."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    points = cells_origin(cells) + np.stack(np.meshgrid(u, v, indexing='ij'), -1) @ cells[1]
    return points, (-PAD * cm[1], (GRID[1] + PAD) * cm[1], (GRID[0] + PAD) * cm[0], -PAD * cm[0])


def smooth_outline(outline, points):
    """Whether image points lie inside a foot's pixel outline, its edge smoothed over one pixel."""
    pad = 4
    field = ndimage.gaussian_filter(np.pad(outline, pad).astype(float), 1)
    return ndimage.map_coordinates(field, np.moveaxis(points, -1, 0) + pad, order=1) > 0.5


def thermogram(ax, image, outline, points, extent, low, high, edge=False):
    """A foot's own image at a display grid's points, bilinear between pixel centers, and nothing around it, with its outline where the
    foot itself is as dark; returns the drawn image and the foot on the grid."""
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    fine, foot = ndimage.map_coordinates(image[tuple(nearest)], np.moveaxis(points, -1, 0), order=1, mode='nearest'), smooth_outline(outline, points)
    if edge:
        ax.contour(foot, extent=extent, origin='upper', **EDGE)
    return ax.imshow(np.where(foot, fine, low), extent=extent, interpolation='antialiased', cmap=THERMAL, vmin=low, vmax=high), foot


def filled(values, has_value):
    """A map of the cells where one without a value takes that of the nearest one that has one."""
    return values[tuple(ndimage.distance_transform_edt(~has_value, return_distances=False, return_indices=True))]


def computed(ax, values, foot, extent, high, cmap=COMPUTED, low=0):
    """A map of the cells, NaN where it has no value, between low and high in a foot's outline on cells_grid's points; returns the drawn image."""
    has_value = np.pad(np.isfinite(values), PAD)      # a gap between toes that the cells close takes the value beside it
    fine = ndimage.zoom(filled(np.pad(values, PAD), has_value), UPSAMPLE, order=1, mode='nearest', grid_mode=True)
    inside = ndimage.gaussian_filter(ndimage.zoom(ndimage.binary_fill_holes(has_value).astype(float), UPSAMPLE, order=0, grid_mode=True), UPSAMPLE) > 0.5
    shown = ax.imshow(np.where(inside & foot, fine, low), extent=extent, interpolation='antialiased', cmap=cmap, vmin=low, vmax=high)
    ax.contour(foot, extent=extent, origin='upper', **EDGE)
    return shown


def crop_to_foot(ax, foot, extent):
    """Cuts an axis's images to the foot on them, so that none reaches the edge of its tile, where a viewer would round it to whole pixels."""
    left, right, bottom, top = extent
    rows, cols = (slice(max(np.flatnonzero(foot.any(axis))[0] - 2, 0), np.flatnonzero(foot.any(axis))[-1] + 3) for axis in (1, 0))
    across, down = left + (right - left) * np.arange(foot.shape[1] + 1) / foot.shape[1], top + (bottom - top) * np.arange(foot.shape[0] + 1) / foot.shape[0]
    for image in ax.images:
        image.set_data(image.get_array()[rows, cols])
        image.set_extent((across[cols.start], across[min(cols.stop, foot.shape[1])], down[min(rows.stop, foot.shape[0])], down[rows.start]))


def close_to_foot(ax, foot, extent, margin=0.04):
    """Centers a foot in its tile and scales it to the tile, a margin of the tile's height and width free around it."""
    crop_to_foot(ax, foot, extent)
    left, right, bottom, top = extent
    (first, last), (near, far) = ((np.flatnonzero(foot.any(axis))[[0, -1]] + [0, 1]) / foot.shape[1 - axis] * (end - start) + start
                                  for axis, start, end in ((1, top, bottom), (0, left, right)))
    box = ax.get_window_extent()
    per_cm = min(box.height / (last - first), box.width / (far - near)) * (1 - 2 * margin)
    ax.set(xlim=(near + far) / 2 + np.array([-0.5, 0.5]) * box.width / per_cm, ylim=(first + last) / 2 + np.array([0.5, -0.5]) * box.height / per_cm)


def cell_xy(cell, cm):
    """(x, y) in cm from the grid's corner of the center of a (row, col) cell, or of a point between cells."""
    return (cell[1] + 0.5) * cm[1], (cell[0] + 0.5) * cm[0]


def lesion_ring(ax, xy):
    """The circle around a lesion's center in cm within which a mark counts as located."""
    ax.add_patch(Circle(xy, LOCATED_CM, fc='none', ec='white', lw=0.7, path_effects=[withStroke(linewidth=1.5, foreground='black')]))


def mean_sole(ax, cm, **style):
    """The mean sole's outline on the atlas's cells of (row, col) size cm, toes up and the medial edge at the left; returns its patch."""
    return ax.add_patch(Polygon((np.load(ATLAS_OUTLINE) * np.array(GRID) * cm)[:, ::-1], **style))
