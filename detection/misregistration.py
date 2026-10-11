"""Local misregistration between a hotspot-free control foot and its registered contralateral foot, which sets the
tolerance of the registration-tolerant pixel rule (records/tolerant_rule_spec.json).

At every lattice point inside the alarm region, a disc patch of the target is compared with the registered
contralateral shifted by every integer grid shift up to a search radius (0.9 cm in the record). The best shift minimises
the mean squared difference once the patch's mean difference is removed, so a whole-foot offset does not count as
misalignment. The tolerance is the median length of the best shift over the structured half of the patches (larger
target temperature SD), where a misalignment is measurable at all.

    python -m detection.misregistration                     # the record's tolerance
    python -m detection.misregistration --max-shift-cm 1.2  # how far the median follows the search radius
"""

import argparse

import numpy as np

from data.inaoe import load
from detection.alarms import EROSION_PX, S5, alarm_region
from reference.holes import lattice

PATCH_CM = 0.6


def disc_offsets(radius_cm, row_cm, col_cm):
    """Integer grid offsets (n, 2) within a physical radius."""
    hr, hc = int(radius_cm / row_cm), int(radius_cm / col_cm)
    rr, cc = np.mgrid[-hr:hr + 1, -hc:hc + 1]
    keep = np.hypot(rr * row_cm, cc * col_cm) <= radius_cm
    return np.stack([rr[keep], cc[keep]], 1)


def best_shifts(temp, mask, ref_temp, ref_mask, points, row_cm, col_cm, max_shift_cm):
    """Length (cm) of the best contralateral shift and the target temperature SD of the patch at each point.
    A shift is scored only where it keeps at least half of the patch inside both feet."""
    patch = disc_offsets(PATCH_CM, row_cm, col_cm)
    shifts = disc_offsets(max_shift_cm, row_cm, col_cm)
    shift_cm = np.hypot(shifts[:, 0] * row_cm, shifts[:, 1] * col_cm)
    height, width = temp.shape
    lengths, spreads = np.zeros(len(points)), np.zeros(len(points))
    for n, (r0, c0) in enumerate(points):
        rows, cols = r0 + patch[:, 0], c0 + patch[:, 1]
        on = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows, cols = rows[on], cols[on]
        rows, cols = rows[mask[rows, cols]], cols[mask[rows, cols]]
        target = temp[rows, cols]
        errors = np.full(len(shifts), np.inf)
        for k, (dr, dc) in enumerate(shifts):
            rr, cc = rows + dr, cols + dc
            ok = (rr >= 0) & (rr < height) & (cc >= 0) & (cc < width)
            ok[ok] = ref_mask[rr[ok], cc[ok]]
            if ok.sum() >= len(rows) / 2:
                difference = target[ok] - ref_temp[rr[ok], cc[ok]]
                errors[k] = ((difference - difference.mean()) ** 2).mean()
        lengths[n], spreads[n] = shift_cm[np.argmin(errors)], target.std()
    return lengths, spreads


def main(max_shift_cm):
    pairs, scale = load()
    lengths, spreads = [], []
    for i in np.where(pairs['group'] == 'CG')[0]:
        mask, ref_mask = pairs['mask'][i], pairs['ref_mask'][i]
        region = alarm_region(mask, ref_mask, EROSION_PX)
        points = lattice(mask, ref_mask, S5['lattice_stride_grid_px']['value'])
        points = points[region[points[:, 0], points[:, 1]]]
        length, spread = best_shifts(pairs['temp'][i].astype(np.float64), mask, pairs['ref_temp'][i].astype(np.float64), ref_mask, points, *scale[i], max_shift_cm)
        lengths.append(length)
        spreads.append(spread)
    lengths, spreads = np.concatenate(lengths), np.concatenate(spreads)
    structured = spreads > np.median(spreads)
    tolerance = np.round(np.median(lengths[structured]) / 0.05) * 0.05
    print(f'{len(lengths)} patches; best-shift length (cm), structured half: median {np.median(lengths[structured]):.3f}, '
          f'quartiles {np.percentile(lengths[structured], [25, 75]).round(3)}, 90th {np.percentile(lengths[structured], 90):.3f}; '
          f'all patches: median {np.median(lengths):.3f}')
    print(f'tolerance_cm {tolerance:.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-shift-cm', type=float, default=0.9,
                        help='search radius; the record uses 0.9, and 1.2 checks how far the median follows the search radius')
    main(parser.parse_args().max_shift_cm)
