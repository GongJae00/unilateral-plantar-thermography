"""How much warmer a foot is as a whole, with the other foot and without it.

With both feet it is the difference of their means. One foot's mean says little, because people's feet differ by about 3 degC. But a
foot that is naturally warm has warm toes as well and a cold foot has cold ones, so the foot's own pattern says how warm it would be.
The rise that all its places share beyond that is the generalized least squares estimate: with the mean m and the covariance S of the
temperatures t of other people's lesion-free feet at blocks of BLOCK x BLOCK cells,

    rise = 1' S^-1 (t - m) / 1' S^-1 1,

the unbiased linear estimate of least variance of a shift by the same degrees everywhere. It knows no lesion.
"""
import numpy as np

from data.layer.atlas import GRID
from data.layer.cells import mean_offset

BLOCK = 8            # cells, about 1.2 by 1.4 cm
MOST_FEET = 0.8      # a block is read where more than this share of the feet cover it
SHRINKAGE = 0.02     # of the covariance to its diagonal


def block_means(temp, mask):
    """The mean temperature of each block's valid cells, feet x blocks; NaN where they are fewer than half of it."""
    over_blocks = lambda v: v.reshape(len(v), GRID[0] // BLOCK, BLOCK, GRID[1] // BLOCK, BLOCK).sum((2, 4)).reshape(len(v), -1)
    cells = over_blocks(mask.astype(float))
    return np.where(cells >= BLOCK ** 2 / 2, over_blocks(temp.astype(float) * mask) / np.maximum(cells, 1), np.nan)


def pattern_reference(temp, mask):
    """The mean and the covariance of the blocks over lesion-free feet; the mean is NaN at a block that is not read."""
    blocks = block_means(temp, mask)
    mean = np.where(np.isfinite(blocks).mean(0) > MOST_FEET, np.nanmean(blocks, 0), np.nan)
    apart = np.nan_to_num(blocks - mean)
    covariance = apart.T @ apart / len(blocks)
    return mean, (1 - SHRINKAGE) * covariance + SHRINKAGE * np.diag(np.diag(covariance))


def above_pattern(temp, mask, reference):
    """How much warmer each of a stack of feet is as a whole than its own pattern leads one to expect, in degC."""
    (mean, covariance), rises = reference, []
    for foot in block_means(temp, mask):
        read = np.isfinite(foot - mean)
        weights = np.linalg.solve(covariance[np.ix_(read, read)], np.ones(read.sum()))
        rises.append(weights @ (foot - mean)[read] / weights.sum())
    return np.array(rises)


def above_other(cells):
    """How much warmer the foot is than the other foot, on average over the cells both cover, in every read of one foot's cells."""
    return np.array([mean_offset(temp, mask, cells['ref_temp'][ref], cells['ref_mask'][ref]) for temp, mask, ref in zip(cells['temp'], cells['mask'], cells['ref'])])
