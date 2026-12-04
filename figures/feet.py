"""How the figures draw a foot: a thermogram's pixels or the layer's cells as a smooth field inside the foot's smooth outline, the
circle in which a mark is credited, and an image turned back as the camera saw it."""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle
from scipy import ndimage

from comparison.criteria import LOCATED_CM
from data.inaoe import MM_PER_CSV_PIXEL
from figures.style import MODEL, ZERO
from layer.atlas import GRID, cells_origin

UPSAMPLE = 8         # display pixels per cell side in the foot maps
PAD = 4              # empty cells around the layer's, so that a foot reaching past them is drawn whole
UNREAD = '#cfcfcf'   # cells of the foot without a value: an input without enough skin, or a detector's unread rim
PIXEL_CM = MM_PER_CSV_PIXEL / 10    # of INAOE's thermograms


def smooth_outline(outline, points, shape):
    """A foot's pixel outline, its edge smoothed over one pixel, at the image coordinates points of a display grid: the
    one outline every foot panel draws, on the image or on the layer's cells."""
    pad = 4
    field = ndimage.gaussian_filter(np.pad(outline, pad).astype(float), 1)
    return ndimage.map_coordinates(field, np.asarray(points).reshape(-1, 2).T + pad, order=1).reshape(shape) > 0.5


def cell_xy(cell, cm):
    """(x, y) in cm from the grid's corner of the center of a (row, col) cell, or of a point between cells."""
    return (cell[1] + 0.5) * cm[1], (cell[0] + 0.5) * cm[0]


def outline_on_cells(outline, cells):
    """smooth_outline on smooth_map's display grid, the layer's cells with PAD more on every side."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    grid = np.stack(np.meshgrid(u, v, indexing='ij'), -1)
    return smooth_outline(outline, cells_origin(cells) + grid @ cells[1], grid.shape[:2])


def smooth_map(ax, values, shown, extent, foot=None, **style):
    """Cell values drawn as a field rather than as blocks: bilinear between cell centers, cut by the shown cells'
    outline smoothed over three quarters of a cell, so that the cell blocks and the teeth where a slanted edge crosses
    the cell rows do not read as an outline. foot, the foot's own outline on the display grid (outline_on_cells), is
    drawn under the field in light gray, so a cell without a value is never the white of a zero. The grid gains PAD cells on
    every side. Returns the image, whose extent the fine field shares, and the fine field (NaN outside), for contours."""
    left, right, bottom, top = extent
    pad_x, pad_y = PAD * (right - left) / shown.shape[1], PAD * (bottom - top) / shown.shape[0]
    extent = (left - pad_x, right + pad_x, bottom + pad_y, top - pad_y)
    shown, values = np.pad(shown, PAD), np.pad(values, PAD, mode='edge')
    nearest = ndimage.distance_transform_edt(~shown, return_distances=False, return_indices=True)
    fine = ndimage.zoom(values[tuple(nearest)], UPSAMPLE, order=1, mode='nearest', grid_mode=True)
    untoothed = ndimage.binary_opening(shown, structure=np.ones((3, 1), bool))    # a tooth is one cell row tall
    outline = ndimage.gaussian_filter(ndimage.zoom(untoothed.astype(float), UPSAMPLE, order=0, grid_mode=True), 0.75 * UPSAMPLE) > 0.5
    fine = np.where(outline if foot is None else outline & foot, fine, np.nan)
    if foot is not None:
        ax.imshow(np.where(foot, 0.0, np.nan), extent=extent, cmap=ListedColormap([UNREAD]), interpolation='antialiased')
        ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    return ax.imshow(fine, extent=extent, interpolation='antialiased', **style), fine


def thermogram_on_cells(ax, image, outline, cells, extent, **style):
    """The whole foot's thermogram from its native pixels, bilinear between their centers, in smooth_map's frame. Returns the image."""
    u, v = (((np.arange((n + 2 * PAD) * UPSAMPLE) + 0.5) / UPSAMPLE - PAD) / n for n in GRID)
    points = cells_origin(cells) + np.stack(np.meshgrid(u, v, indexing='ij'), -1) @ cells[1]
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    fine = ndimage.map_coordinates(image[tuple(nearest)], points.reshape(-1, 2).T, order=1, mode='nearest').reshape(points.shape[:2])
    foot = smooth_outline(outline, points, points.shape[:2])
    left, right, bottom, top = extent
    pad_x, pad_y = PAD * (right - left) / GRID[1], PAD * (bottom - top) / GRID[0]
    extent = (left - pad_x, right + pad_x, bottom + pad_y, top - pad_y)
    drawn = ax.imshow(np.where(foot, fine, np.nan), extent=extent, interpolation='antialiased', **style)
    ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    return drawn


def credit_circle(ax, center):
    """The 2 cm credit circle around the lesion's center, black dashes over a white line, so that it reads on every map."""
    ax.add_patch(Circle(center, LOCATED_CM, fill=False, ec='white', lw=1.3))
    ax.add_patch(Circle(center, LOCATED_CM, fill=False, ec=MODEL, lw=0.7, ls=(0, (3, 2))))


def image_map(ax, image, outline, **style):
    """A foot's native image drawn smooth, bilinear between pixel centers, and cut by its smooth outline; returns the drawn image."""
    rows, cols = image.shape
    nearest = ndimage.distance_transform_edt(~outline, return_distances=False, return_indices=True)
    grid = np.stack(np.meshgrid(*((np.arange(n * UPSAMPLE) + 0.5) / UPSAMPLE - 0.5 for n in image.shape), indexing='ij'), -1)
    fine = ndimage.map_coordinates(image[tuple(nearest)], grid.reshape(-1, 2).T, order=1, mode='nearest').reshape(grid.shape[:2])
    foot = smooth_outline(outline, grid, grid.shape[:2])
    extent = (0, cols * PIXEL_CM, rows * PIXEL_CM, 0)
    drawn = ax.imshow(np.where(foot, fine, np.nan), extent=extent, interpolation='antialiased', **style)
    ax.contour(foot, levels=[0.5], colors=ZERO, linewidths=0.4, extent=extent, origin='upper')
    return drawn


def as_captured(image, side):
    """An image in left-foot geometry turned back as the camera saw it: the layer mirrors a right foot."""
    return image[:, ::-1] if side == 'R' else image
