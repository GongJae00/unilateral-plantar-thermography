"""Lesions planted on feet and read by the measurement layer, in five builds.

  test               every foot of INAOE's people with diabetes with the six conditions of lesions/law.py, and one foot of each
                     capture of two other cameras (data/external.py) with the pre-ulcerative lesions
  standup            one foot of each capture of a third camera, STANDUP, with the pre-ulcerative lesions
  second_simulation  the same INAOE feet with the lesions of lesions/second_simulation.py in place of the pre-ulcerative ones
  development        the INAOE people on whom the model was chosen (layer.cells.development_feet), with the conditions again and
                     a seed of their own
  training           every INAOE foot with pre-ulcerative lesions anywhere on it, as the model is trained on them (training_foot)

A condition's lesions are drawn in each zone of lesions/placement.py where it occurs, lesions_per_site of them, and a row's
weight is the share of the condition's lesions that it stands for. A lesion has a random stream of its own, [*seed, foot,
condition, zone, k], which draws its center and then its parameters. It is added to the native image at each peak rise of
RISES that it reaches, and the image is read on the cells of the lesion-free foot, its outline trimmed again on the lesioned
image, as the layer reads any image. The lesion's zone on the cells is where its own warmth reaches half its cell peak. An
INAOE foot is the target against its other foot as layer/cells.py stored it. A capture of another camera is read on both feet
without a lesion, each as the target against the other, and on the target foot with its lesions.

    OMP_NUM_THREADS=1 uv run python -m lesions.build --build test|standup|second_simulation|development|training --out <dir> [--workers 6]
Outputs in <dir>: rows.csv, one row per read (read 'free' or 'lesion'; cache_row its row in the foot's cache), with the
lesion's condition, zone, k, weight, center, parameters, rise, greatest rise, cell peak and zone size; cache/<dataset>_<foot>.npz,
the reads' cells (temp, mask, zone, cm, ref) and the other feet they are read against (ref_temp, ref_mask). The training build
writes training.npz alone.
"""
import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.external import captures, outlined_feet
from data.inaoe import MM_PER_CSV_PIXEL, N_FOLDS, load_foot
from layer.atlas import GRID, cell_points
from layer.cells import EXTERNAL_FIT_PIXEL_MM, INAOE_FIT_PIXEL_MM, cell_temperatures, development_feet, foot_cells, inaoe_pairs, trimmed_outline
from lesions import law, second_simulation
from lesions.placement import ZONES, draw, foot_frame, nearest_zone

RISE = 2.0               # degC, the peak rise of the main comparison, one of RISES
RISES, SEEDS, TRAINING = law.CONFIG['rises_c'], law.CONFIG['seeds'], law.CONFIG['training']
CONDITIONS = list(law.CONDITIONS)


def planted_lesion(condition, zone, k, seed, foot, temp, mask, frame, pixel_mm):
    """A lesion's center on one foot, its parameters and its solution there, from the stream it is drawn from."""
    rng = np.random.default_rng([*seed, foot, CONDITIONS.index(condition), ZONES.index(zone), k])
    center = draw(frame, zone, rng)
    lesion = law.draw_lesion(condition, zone, rng)
    return center, lesion, law.solve(lesion, temp, mask, frame['tissue'], center, pixel_mm)


def condition_lesions(conditions, seed, foot, temp, mask, frame, pixel_mm):
    """Every lesion of one foot: (what its row records, its cooling, {rise: (its own warmth, the whole foot's)})."""
    for condition in conditions:
        per_site = law.CONDITIONS[condition]['lesions_per_site']
        for zone, share in law.sites(condition).items():
            for k in range(per_site):
                center, lesion, solution = planted_lesion(condition, zone, k, seed, foot, temp, mask, frame, pixel_mm)
                reached = {rise: law.at_rise(solution, rise) for rise in RISES if rise <= law.greatest_rise(solution)}
                row = dict(condition=condition, zone=zone, k=k, weight=share / per_site, center_row=center[0], center_col=center[1],
                           greatest_rise_c=law.greatest_rise(solution)) | {name: lesion[name] for name in law.PARAMETERS}
                yield row, solution['cooling'], {rise: (own, closed * solution['gap']) for rise, (own, closed, _) in reached.items()}


def second_lesions(foot, temp, mask, frame, pixel_mm):
    """The second simulation's lesions of one foot, in the form of condition_lesions."""
    per_site = second_simulation.SETTINGS['lesions_per_site']
    for zone, share in law.sites('pre_ulcer').items():
        for k in range(per_site):
            rng = np.random.default_rng([*SEEDS['second_simulation'], foot, ZONES.index(zone), k])
            center = draw(frame, zone, rng)
            lesion = second_simulation.draw_lesion(rng)
            warmth = second_simulation.warmth(lesion, frame['tissue'], center, pixel_mm)
            row = dict(condition='pre_ulcer', zone=zone, k=k, weight=share / per_site, center_row=center[0], center_col=center[1])
            yield row | {name: lesion[name] for name in second_simulation.PARAMETERS}, 0.0, {rise: (rise * warmth, 0.0) for rise in RISES}


def read_on_cells(temp, mask, pixel_mm, cells):
    """The layer's cells of one image on fixed cells; the outline is trimmed on this image."""
    return cell_temperatures(temp, trimmed_outline(temp, mask, pixel_mm), pixel_mm, cells)


def lesion_reads(lesions, temp, mask, pixel_mm, cells, cm):
    """Every lesion at every rise it reaches, read on the cells of the foot's lesion-free read: what its row records, and its (temp,
    mask, zone, cm)."""
    for lesion, cooling, warmth in lesions:
        for rise, (own, whole_foot) in warmth.items():
            on_cells = ndimage.map_coordinates(own, cells[0].T, order=1).reshape(GRID)
            zone_cells = on_cells >= 0.5 * on_cells.max()
            cell_temp, cell_valid, _ = read_on_cells(temp + cooling + own + whole_foot, mask, pixel_mm, cells)
            yield (dict(read='lesion', rise_c=rise, **lesion, cell_peak=on_cells.max(), zone_cells=zone_cells.sum()),
                   (cell_temp, cell_valid, zone_cells, cm))


def save(path, reads, refs):
    """reads: (temp, mask, zone, cm, index into refs) per cache row; refs: the other feet's (temp, mask) on the cells."""
    np.savez_compressed(path, temp=np.stack([r[0] for r in reads]).astype(np.float32), mask=np.stack([r[1] for r in reads]),
                        zone=np.stack([r[2] for r in reads]), cm=np.stack([r[3] for r in reads]), ref=np.array([r[4] for r in reads]),
                        ref_temp=np.stack([r[0] for r in refs]).astype(np.float32), ref_mask=np.stack([r[1] for r in refs]))


def inaoe_image(foot):
    """(subject, side, thermogram, outline, the cells' points) of an INAOE foot, its row in the stored pairs."""
    pairs, _ = inaoe_pairs()
    subject, side = str(pairs['subject'][foot]), str(pairs['side'][foot])
    temp, _ = load_foot(subject, side)
    return subject, side, temp, temp > 0, cell_points(trimmed_outline(temp, temp > 0, MM_PER_CSV_PIXEL), INAOE_FIT_PIXEL_MM)


def inaoe_foot(foot, lesions_of, cache):
    """The lesion-free read and every lesion read of one foot against its other foot."""
    pairs, cell_cm = inaoe_pairs()
    subject, side, temp, mask, cells = inaoe_image(foot)
    base = dict(dataset='INAOE', unit=subject, name=subject, foot=foot, side=side, target='target')
    cell_temp, cell_valid, _ = read_on_cells(temp, mask, MM_PER_CSV_PIXEL, cells)
    rows, reads = [dict(base, read='free', cache_row=0)], [(cell_temp, cell_valid, np.ones(GRID, bool), cell_cm[foot], 0)]
    lesions = lesions_of(foot=foot, temp=temp, mask=mask, frame=foot_frame(temp, mask, MM_PER_CSV_PIXEL), pixel_mm=MM_PER_CSV_PIXEL)
    for lesion, read in lesion_reads(lesions, temp, mask, MM_PER_CSV_PIXEL, cells, cell_cm[foot]):
        rows.append(dict(base, cache_row=len(reads), **lesion))
        reads.append((*read, 0))
    save(cache / f'INAOE_{foot:03d}.npz', reads, [(pairs['ref_temp'][foot], pairs['ref_mask'][foot])])
    return rows


def external_capture(capture, cache):
    """The lesion-free reads of both feet of one capture of another camera and every lesion read of its target foot."""
    base = dict(dataset=capture['dataset'], unit=capture['person'], name=capture['name'], foot=capture['foot'])
    images, pixel_mm = outlined_feet(capture), capture['pixel_mm']
    free = {foot: foot_cells(temp, outline, pixel_mm, EXTERNAL_FIT_PIXEL_MM) for foot, (temp, outline) in images.items()}
    rows = [dict(base, read='free', target=foot, cache_row=row) for row, foot in enumerate(free)]
    reads = [(*free[foot][:2], np.ones(GRID, bool), free[foot][2], other) for foot, other in (('target', 1), ('other', 0))]

    temp, outline = images['target']
    cells = cell_points(trimmed_outline(temp, outline, pixel_mm), EXTERNAL_FIT_PIXEL_MM)
    lesions = condition_lesions(['pre_ulcer'], SEEDS[capture['dataset']], capture['foot'], temp, outline, foot_frame(temp, outline, pixel_mm), pixel_mm)
    for lesion, read in lesion_reads(lesions, temp, outline, pixel_mm, cells, free['target'][2]):
        rows.append(dict(base, target='target', cache_row=len(reads), **lesion))
        reads.append((*read, 1))
    save(cache / f"{capture['dataset']}_{capture['foot']:03d}.npz", reads, [read[:2] for read in free.values()])
    return rows


def training_foot(foot):
    """TRAINING's lesions of one INAOE foot on its cells, (warmth, cooling) of each: half of them on the toes and the rest on the sole
    behind, at any reliable pixel, at a peak rise log-uniform over rise_c or the lesion's greatest if that is less."""
    _, _, temp, mask, cells = inaoe_image(foot)
    frame = foot_frame(temp, mask, MM_PER_CSV_PIXEL)
    pixels = np.argwhere(frame['reliable'])
    zones = nearest_zone(frame, pixels)
    toes = np.isin(zones, law.TOES)
    on_cells = lambda image: ndimage.map_coordinates(image, cells[0].T, order=1).reshape(GRID).astype(np.float16)
    lesions = []
    for k in range(TRAINING['lesions_per_foot']):
        rng = np.random.default_rng([*SEEDS['training'], foot, k])
        at = rng.choice(np.flatnonzero(toes == (rng.uniform() < TRAINING['toe_share'])))
        solution = law.solve(law.draw_lesion(TRAINING['condition'], zones[at], rng), temp, mask, frame['tissue'], pixels[at], MM_PER_CSV_PIXEL)
        warmth, _, _ = law.at_rise(solution, min(law.greatest_rise(solution), np.exp(rng.uniform(*np.log(TRAINING['rise_c'])))))
        lesions.append((on_cells(warmth), on_cells(solution['cooling'])))
    return [np.array(part) for part in zip(*lesions)]


def stored_reads(directory):
    """A build's lesion-free and lesion reads, one row each."""
    return pd.read_csv(directory / 'rows.csv', low_memory=False)


def stored_cells(directory, foot, dataset='INAOE'):
    """A foot's reads on the cells, as `save` stored them. Every read of an INAOE foot pairs with one other foot,
    ref_temp[0], and has one cell size."""
    return dict(np.load(directory / 'cache' / f'{dataset}_{foot:03d}.npz'))


def main_reads(rows):
    """{INAOE foot: the cache rows of its lesion-free read, the first, and its pre-ulcerative lesions at RISE}."""
    part = rows[(rows.dataset == 'INAOE') & ((rows.read == 'free') | (rows.rise_c == RISE) & (rows.condition == 'pre_ulcer'))]
    return {int(foot): np.sort(reads.cache_row.to_numpy()) for foot, reads in part.groupby('foot')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', choices=['test', 'standup', 'second_simulation', 'development', 'training'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    cache = args.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)

    with_diabetes = inaoe_pairs()[0]['group'] == 'DM'
    chosen_on = np.any([development_feet(fold) for fold in range(N_FOLDS)], 0)
    with Pool(args.workers, maxtasksperchild=8) as pool:
        if args.build == 'training':
            warmth, cooling = zip(*pool.imap(training_foot, range(len(with_diabetes))))
            np.savez_compressed(args.out / 'training.npz', warmth=warmth, cooling=cooling)
        else:
            feet = [] if args.build == 'standup' else np.flatnonzero(with_diabetes & chosen_on if args.build == 'development' else with_diabetes).tolist()
            seed = SEEDS['development' if args.build == 'development' else 'INAOE']
            lesions_of = second_lesions if args.build == 'second_simulation' else partial(condition_lesions, CONDITIONS, seed)
            rows = [row for foot in pool.imap(partial(inaoe_foot, lesions_of=lesions_of, cache=cache), feet) for row in foot]
            cameras = dict(test=['IAC', 'CINVESTAV'], standup=['STANDUP']).get(args.build, [])
            rows += [row for capture in pool.imap(partial(external_capture, cache=cache), captures(cameras)) for row in capture]
            pd.DataFrame(rows).to_csv(args.out / 'rows.csv', index=False)
    print('wrote', args.out)
