"""Lesions planted on every foot of INAOE's people with diabetes and on one foot of each capture of two other cameras, read
by the measurement layer.

Each foot gets lesions_per_zone lesions in each of the nine zones of lesions/placement.py, drawn by one of four laws
(LAWS). A lesion has a random stream of its own, [*seed, foot, zone, k], which draws its center and then its
parameters. It is added to the native image at each amplitude (its peak surface rise in degC, callus cooling included)
and the image is read on the cells of the lesion-free foot, its outline trimmed again on the lesioned image, as the layer
reads any image. The lesion's zone on the cells is where its warming reaches half its cell peak. An INAOE foot is the
target against its other foot as layer/cells.py stored it.

With the focal law the captures of the two other cameras whose outlines agree (data/external.py) are read too. Both feet are
read without a lesion, each as the target against the other, on the consensus and on the visible-image ('given') outline,
and the target foot with the lesions on its consensus outline, drawn from the camera's own seed.

    OMP_NUM_THREADS=1 uv run python -m lesions.build --out <dir> [--law focal|kinds|second_generator|mechanisms] [--workers 16]
Outputs in <dir>: rows.csv, one row per read (read 'free' or 'lesion'; cache_row its row in the foot's cache), with the
lesion's zone, k, parameters, measures, center, cell peak and zone size; cache/<dataset>_<foot>.npz, the reads' cells
(temp, mask, zone, cm, ref) and the other feet they are read against (ref_temp, ref_mask); excluded.csv, the captures left
out. detectors/rules.py and alarm/score.py read them.
"""
import argparse
import json
from collections.abc import Callable
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import ndimage

from data.external import captures
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from layer.atlas import GRID, cell_points
from layer.cells import EXTERNAL_FIT_PIXEL_MM, INAOE_FIT_PIXEL_MM, cell_temperatures, foot_cells, inaoe_pairs, trimmed_outline
from lesions import field, mechanisms, second_generator
from lesions.placement import ZONES, draw, foot_frame

RISE = 2.0               # degC, the peak rise of the main comparison, one of the amplitudes built


class LesionLaw(NamedTuple):
    spec: Callable                 # (zone, rng) -> a lesion's parameters
    field: Callable                # its warming with peak 1, its cooling and its measures, in the form of lesions.field.lesion_field
    parameters: list               # the parameters rows.csv records
    amplitudes_c: list
    lesions_per_zone: int = field.CONFIG['lesions_per_zone']
    seed: list = field.CONFIG['seed']
    parameter_seed: list = None    # a stream apart for the parameters, so that the centers are the focal law's


LAWS = dict(
    focal=LesionLaw(field.lesion_spec, field.lesion_field, field.PARAMETERS, field.CONFIG['amplitudes_c']),
    kinds=LesionLaw(field.kind_spec, field.lesion_field, [*field.PARAMETERS, 'kind'], field.KINDS_CONFIG['amplitudes_c']),
    second_generator=LesionLaw(second_generator.lesion_spec, second_generator.lesion_field, second_generator.PARAMETERS,
                               second_generator.SETTINGS['amplitudes_c'], parameter_seed=second_generator.SETTINGS['seed']),
    mechanisms=LesionLaw(mechanisms.mechanism_spec, mechanisms.mechanism_field, mechanisms.PARAMETERS, mechanisms.LAW['amplitudes_c'],
                         mechanisms.LAW['lesions_per_zone'], mechanisms.LAW['seed']))


def planted_lesion(law, foot, zone, k, temp, mask, pixel_mm, frame):
    """Lesion k of a zone on a foot's native image, whose foot_frame is frame: (its center and the parameters and measures
    its rows record, its warming with peak 1 on the foot, its cooling in degC)."""
    stream = [foot, ZONES.index(zone), k]
    rng = np.random.default_rng([*law.seed, *stream])
    center = draw(frame, zone, rng)
    if law.parameter_seed is not None:
        rng = np.random.default_rng([*law.parameter_seed, *stream])
    spec = law.spec(zone, rng)
    site = 'heel' if zone == 'heel' else 'forefoot'
    warming, cooling, measures = law.field(spec, temp, mask, frame['tissue'], center, site, pixel_mm, rng)
    recorded = {name: spec[name] for name in law.parameters} | measures
    return dict(zone=zone, k=k, center_row=int(center[0]), center_col=int(center[1])) | recorded, warming, cooling


def lesioned_image(temp, warming, cooling, amplitude):
    return temp + cooling + amplitude * warming     # both are zero off the foot's tissue


def read_on_cells(temp, mask, pixel_mm, cells):
    """The layer's cells of one image on fixed cells; the outline is trimmed on this image."""
    return cell_temperatures(temp, trimmed_outline(temp, mask, pixel_mm), pixel_mm, cells)


def lesion_reads(law, foot, temp, mask, pixel_mm, cells, cm):
    """Every lesion of one foot at every amplitude, read on the cells of its lesion-free read: what its row records, and its
    (temp, mask, zone, cm)."""
    frame = foot_frame(temp, mask, pixel_mm)
    for zone in ZONES:
        for k in range(law.lesions_per_zone):
            lesion, warming, cooling = planted_lesion(law, foot, zone, k, temp, mask, pixel_mm, frame)
            on_cells = ndimage.map_coordinates(warming, cells[0].T, order=1).reshape(GRID)
            zone_cells = on_cells >= 0.5 * on_cells.max()
            lesion |= dict(cell_peak=float(on_cells.max()), zone_cells=int(zone_cells.sum()))
            for amplitude in law.amplitudes_c:
                cell_temp, cell_valid, _ = read_on_cells(lesioned_image(temp, warming, cooling, amplitude), mask, pixel_mm, cells)
                yield dict(read='lesion', amplitude=amplitude, **lesion), (cell_temp, cell_valid, zone_cells, cm)


def save(path, reads, refs):
    """reads: (temp, mask, zone, cm, index into refs) per cache row; refs: the other feet's (temp, mask) on the cells."""
    np.savez_compressed(path, temp=np.stack([r[0] for r in reads]).astype(np.float32), mask=np.stack([r[1] for r in reads]),
                        zone=np.stack([r[2] for r in reads]), cm=np.stack([r[3] for r in reads]), ref=np.array([r[4] for r in reads]),
                        ref_temp=np.stack([r[0] for r in refs]).astype(np.float32), ref_mask=np.stack([r[1] for r in refs]))


def inaoe_foot(foot, law, cache):
    """The lesion-free read and every lesion read of one foot, its row in the stored pairs, against its other foot."""
    pairs, cell_cm = inaoe_pairs()
    subject, side = str(pairs['subject'][foot]), str(pairs['side'][foot])
    temp, _ = load_foot(subject, side)
    mask = temp > 0
    cells = cell_points(trimmed_outline(temp, mask, MM_PER_CSV_PIXEL), INAOE_FIT_PIXEL_MM)

    base = dict(dataset='INAOE', unit=subject, name=subject, foot=foot, side=side, outline='given', target='target')
    cell_temp, cell_valid, _ = read_on_cells(temp, mask, MM_PER_CSV_PIXEL, cells)
    rows, reads = [dict(base, read='free', cache_row=0)], [(cell_temp, cell_valid, np.ones(GRID, bool), cell_cm[foot], 0)]
    for lesion, read in lesion_reads(law, foot, temp, mask, MM_PER_CSV_PIXEL, cells, cell_cm[foot]):
        rows.append(dict(base, cache_row=len(reads), **lesion))
        reads.append((*read, 0))
    save(cache / f'INAOE_{foot:03d}.npz', reads, [(pairs['ref_temp'][foot], pairs['ref_mask'][foot])])
    return rows


def external_capture(capture, law, cache):
    """The lesion-free reads of both feet of one capture of another camera, on its two outlines, and every lesion read of its
    target foot on the consensus outline."""
    base = dict(dataset=capture['dataset'], unit=capture['person'], name=capture['name'], foot=capture['foot'],
                agreement=capture['agreement'], toe_agreement=capture['toe_agreement'])
    if not capture['kept']:
        return [dict(base, read='excluded')]
    feet = [(outline, target) for outline in capture['outlines'] for target in capture['images']]
    free = [foot_cells(capture['images'][target], capture['outlines'][outline][target], capture['pixel_mm'], EXTERNAL_FIT_PIXEL_MM)
            for outline, target in feet]
    against = [feet.index((outline, 'other' if target == 'target' else 'target')) for outline, target in feet]
    rows = [dict(base, read='free', outline=outline, target=target, cache_row=row) for row, (outline, target) in enumerate(feet)]
    reads = [(temp, valid, np.ones(GRID, bool), cm, other) for (temp, valid, cm), other in zip(free, against)]

    planted = feet.index(('consensus', 'target'))
    temp, mask, pixel_mm = capture['images']['target'], capture['outlines']['consensus']['target'], capture['pixel_mm']
    cells = cell_points(trimmed_outline(temp, mask, pixel_mm), EXTERNAL_FIT_PIXEL_MM)
    camera_law = law._replace(seed=field.CONFIG['camera_seeds'][capture['dataset']])
    for lesion, read in lesion_reads(camera_law, capture['foot'], temp, mask, pixel_mm, cells, free[planted][2]):
        rows.append(dict(base, outline='consensus', target='target', cache_row=len(reads), **lesion))
        reads.append((*read, against[planted]))
    save(cache / f"{capture['dataset']}_{capture['foot']:03d}.npz", reads, [read[:2] for read in free])
    return rows


def feet_with_diabetes():
    """INAOE's feet that lesions are planted on, as rows of the stored pairs."""
    return np.flatnonzero(inaoe_pairs()[0]['group'] == 'DM').tolist()


def stored_reads(directory):
    """A build's lesion-free and lesion reads, one row each."""
    return pd.read_csv(directory / 'rows.csv', low_memory=False)


def stored_cells(directory, foot, dataset='INAOE'):
    """A foot's reads on the cells, as `save` stored them. Every read of an INAOE foot pairs with one other foot,
    ref_temp[0], and has one cell size."""
    return dict(np.load(directory / 'cache' / f'{dataset}_{foot:03d}.npz'))


def main_reads(rows):
    """{INAOE foot: the cache rows of its lesion-free read, the first, and its +RISE degC lesion reads}."""
    part = rows[(rows.dataset == 'INAOE') & ((rows.read == 'free') | (rows.amplitude == RISE))]
    return {int(foot): np.sort(reads.cache_row.to_numpy()) for foot, reads in part.groupby('foot')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--law', choices=list(LAWS), default='focal')
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    cache = args.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers, maxtasksperchild=8) as pool:
        rows = [row for foot in pool.imap(partial(inaoe_foot, law=LAWS[args.law], cache=cache), feet_with_diabetes()) for row in foot]
        if args.law == 'focal':
            rows += [row for capture in pool.imap(partial(external_capture, law=LAWS['focal'], cache=cache), captures()) for row in capture]
    table = pd.DataFrame(rows)
    table[table.read == 'excluded'].to_csv(args.out / 'excluded.csv', index=False)
    table[table.read != 'excluded'].to_csv(args.out / 'rows.csv', index=False)
    print('wrote', args.out)
