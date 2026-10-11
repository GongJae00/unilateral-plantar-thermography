"""Non-learned references at a hole's centre: (a) offset-corrected contralateral, (b1) ipsilateral biharmonic
interpolation, (b2) biharmonic interpolation of the left-right difference."""

import numpy as np
from scipy import ndimage
from skimage.restoration import inpaint_biharmonic


def biharmonic_at(images, known, hole, centre):
    """Biharmonic inpainting of the hole from known pixels, read at the centre pixel.
    `images` is (H, W) or a stack (k, H, W) sharing the hole: the system matrix depends only on the hole, so the stack
    is solved as channels of one system. Pixels outside the known region and the hole take their nearest known value,
    and skimage clips the result to the range of the known values of the whole image."""
    images = np.asarray(images)
    stack = images.reshape(-1, *images.shape[-2:])
    idx = ndimage.distance_transform_edt(~(known & ~hole), return_distances=False, return_indices=True)
    filled = inpaint_biharmonic(np.moveaxis(stack[:, idx[0], idx[1]], 0, -1), hole, channel_axis=-1)
    return filled[centre[0], centre[1]].reshape(images.shape[:-2])


def nonlearned_at(temp, mask, ref_temp, ref_mask, hole, centre):
    """(a) offset-removed contralateral, (b1) same-foot biharmonic, (b2) difference biharmonic.
    temp and ref_temp may be stacks (k, H, W) sharing the hole. The solve runs in float64 whatever the input precision,
    so a hotspot-free map and an inserted one are computed alike."""
    temp, ref_temp = np.asarray(temp, np.float64), np.asarray(ref_temp, np.float64)
    shared = mask & ~hole & ref_mask
    offset = temp[..., shared].mean(-1) - ref_temp[..., shared].mean(-1)
    a = ref_temp[..., centre[0], centre[1]] + offset
    b1 = biharmonic_at(temp, mask, hole, centre)
    difference = np.where(ref_mask, temp - ref_temp, 0.0)
    b2 = ref_temp[..., centre[0], centre[1]] + biharmonic_at(difference, mask & ref_mask, hole, centre)
    return a, b1, b2
