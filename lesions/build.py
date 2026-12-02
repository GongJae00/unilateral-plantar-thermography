"""Virtual lesions on every diabetic INAOE foot and every kept IAC and CINVESTAV capture, read by the measurement layer.

Each target foot gets lesions_per_zone lesions in each of the nine zones of lesions/placement.py, one random stream per
lesion, [seed, dataset code, foot, zone, k], which draws its center, its parameters and its lobes in that order. A
lesion is added to the native image at each amplitude (its peak surface rise in degC, callus cooling included) and the
image is read on the cells of the lesion-free foot, its outline trimmed again on the lesioned image, as the layer
reads any image. The lesion's zone on the cells is where its warming reaches half its cell peak.

In INAOE, each foot of a person with diabetes is the target against its other foot as layer/cells.py stored it, the stored
pair's cell size kept. On the other cameras, the foot on the image's right of each capture whose outlines agree
(data.external) is the target on its consensus outline. The lesion-free cells of both feet on the consensus and the given
outlines are kept too, each foot as a target against the other.

    OMP_NUM_THREADS=1 uv run python -m lesions.build --out <dir> [--workers 16] [--kinds configs/lesion_kinds.json]
Outputs in <dir>: rows.csv, one row per read (read 'free' or 'lesion'; cache_row its row in the foot's cache), with the
lesion's zone, k, draws used, parameters, dw_per_degc, valid_share, fine_edge_share, center, cell peak and zone size;
cache/<dataset>_<foot>.npz, the reads' cells (temp, mask, zone, cm, ref) and the other feet they are read against
(ref_temp, ref_mask); excluded.csv, the captures left out. detectors/rules.py and alarm/score.py read them.
"""
import argparse
import json
from itertools import groupby
from multiprocessing import Pool
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from data.external import captures
from data.inaoe import GRID, INAOE_FEET, MM_PER_CSV_PIXEL, load_foot
from layer.atlas import cell_points
from layer.cells import EXTERNAL_FIT_PIXEL_MM, INAOE_FIT_PIXEL_MM, cell_temperatures, inaoe_pairs, reliability, trimmed_outline
from lesions.field import CONFIG, lesion_field, lesion_spec
from lesions.placement import ZONES, draw, foot_frame

SPEC_FIELDS = ['diameter_cm', 'aspect', 'orientation', 'n_lobes', 'roughness', 'rough_scale_cm', 'depth_mm', 'thick_mm',
               'callus_mm', 'depth_class', 'callus_diameter_cm', 'field_ratio', 'field_diameter_cm']
RISE = 2.0               # degC, the peak rise of the main comparison, one of the amplitudes built
FOCAL_LAW = (lesion_spec, lesion_field, SPEC_FIELDS)    # a lesion law: its draw, its field, the draws its rows record


def read_on_cells(temp, mask, pixel_mm, cells):
    """The layer's cells of one image on fixed cells; the outline is trimmed on this image."""
    return cell_temperatures(temp, trimmed_outline(temp, mask, pixel_mm), pixel_mm, cells)


def lesion_reads(key, temp, mask, pixel_mm, cells, insert, base, law=FOCAL_LAW):
    """Every lesion of one target foot at every amplitude, read on the target's cells: (rows, reads). insert(h, cooling,
    a) is the native image with the lesion; mask is the outline the lesion is drawn in; law draws each lesion and its
    field (lesions/mechanisms.py has another). Heat may occupy the pixels inside it that the layer's gate keeps
    (reliability above 0); the rim is kept, so the lesion does not depend on the layer's 4 mm trust ramp."""
    frame = foot_frame(temp, mask, pixel_mm)
    valid = (reliability(temp, mask, pixel_mm) > 0) & mask
    spec_of, field_of, spec_fields = law
    rows, reads = [], []
    for z, zone in enumerate(ZONES):
        layer = 'heel' if zone == 'heel' else 'forefoot'
        for k in range(CONFIG['lesions_per_zone']):
            rng = np.random.default_rng([CONFIG['seed'], *key, z, k])
            center, tries = draw(frame, zone, rng)
            meta = dict(base, read='lesion', zone=zone, k=k, tries=tries, placed=center is not None)
            if center is None:
                rows.append(meta)
                continue
            spec = spec_of(zone, rng)
            h, dw_per_degc, cooling, valid_share, fine_edge_share = field_of(spec, temp, mask, valid, center, layer, pixel_mm, rng)

            on_cells = ndimage.map_coordinates(h, cells[0].T, order=1).reshape(GRID)
            zone_cells = on_cells >= 0.5 * on_cells.max() if on_cells.max() > 0 else np.zeros(GRID, bool)
            meta |= {f: spec[f] for f in spec_fields} | dict(
                dw_per_degc=dw_per_degc, valid_share=valid_share, fine_edge_share=fine_edge_share, center_row=int(center[0]),
                center_col=int(center[1]), cell_peak=float(on_cells.max()), zone_cells=int(zone_cells.sum()))
            for a in CONFIG['amplitudes_c']:
                cell_temp, cell_valid, cell_cm = read_on_cells(insert(h, cooling, a), mask, pixel_mm, cells)
                reads.append((cell_temp, cell_valid, zone_cells, cell_cm))
                rows.append(meta | dict(amplitude=a, cache_row=len(reads) - 1))
    return rows, reads


def save(path, reads, refs):
    """reads: (temp, mask, zone, cm, index into refs) per cache row; refs: the other feet's (temp, mask) on the cells."""
    np.savez_compressed(path, temp=np.stack([r[0] for r in reads]).astype(np.float32), mask=np.stack([r[1] for r in reads]),
                        zone=np.stack([r[2] for r in reads]), cm=np.stack([r[3] for r in reads]), ref=np.array([r[4] for r in reads]),
                        ref_temp=np.stack([r[0] for r in refs]).astype(np.float32), ref_mask=np.stack([r[1] for r in refs]))


def inaoe_foot(i, subject, side, ref, cell_cm, cache, law=FOCAL_LAW):
    """One foot of an INAOE person with diabetes, row i of the stored pairs, against its other foot ref = (temp, mask)."""
    temp, _ = load_foot(next(INAOE_FEET.glob(f'*/{subject}')), subject, side)
    mask = temp > 0
    outline = trimmed_outline(temp, mask, MM_PER_CSV_PIXEL)
    cells = cell_points(outline, INAOE_FIT_PIXEL_MM)
    free = cell_temperatures(temp, outline, MM_PER_CSV_PIXEL, cells)

    base = dict(dataset='INAOE', unit=subject, name=subject, foot=i, side=side, outline='given', target='target')
    rows, reads = lesion_reads((CONFIG['dataset_codes']['INAOE'], i), temp, mask, MM_PER_CSV_PIXEL, cells,
                               lambda h, cooling, a: np.where(mask, temp + cooling + a * h, 0), base, law)
    for r in rows:
        if 'cache_row' in r:
            r['cache_row'] += 1
    reads = [(free[0], free[1], np.ones(GRID, bool), cell_cm)] + [(t, m, z, cell_cm) for t, m, z, _ in reads]
    save(cache / f'INAOE_{i:03d}.npz', [(*r, 0) for r in reads], [ref])
    return [dict(base, read='free', cache_row=0)] + rows


def external_capture(foot, capture, cache):
    """One external capture, foot its index within its dataset. 'target' is the foot on the image's right (data.external
    names it L), 'other' the mirrored one; both are read on their consensus and their given outlines."""
    base = dict(dataset=capture['dataset'], unit=capture['person'], name=capture['name'], foot=foot,
                agreement=capture['agreement'], toe_agreement=capture['toe_agreement'])
    if not capture['kept']:
        return [dict(base, read='excluded')]
    pixel_mm = capture['pixel_mm']
    images = dict(target=capture['feet']['L'][0], other=capture['feet']['R'][0])
    outlines = dict(consensus=dict(target=capture['feet']['L'][1], other=capture['feet']['R'][1]),
                    given=dict(target=capture['given']['L'], other=capture['given']['R']))
    cells, free = {}, {}
    for outline in outlines:
        for side in images:
            trimmed = trimmed_outline(images[side], outlines[outline][side], pixel_mm)
            cells[outline, side] = cell_points(trimmed, EXTERNAL_FIT_PIXEL_MM)
            free[outline, side] = cell_temperatures(images[side], trimmed, pixel_mm, cells[outline, side])
    ref_index = {read: j for j, read in enumerate(free)}

    rows, reads = [], []
    for outline in outlines:
        for side, against in [('target', 'other'), ('other', 'target')]:
            cell_temp, cell_valid, cell_cm = free[outline, side]
            reads.append((cell_temp, cell_valid, np.ones(GRID, bool), cell_cm, ref_index[outline, against]))
            rows.append(dict(base, read='free', outline=outline, target=side, cache_row=len(reads) - 1))

    temp, mask = images['target'], outlines['consensus']['target']
    more, lesions = lesion_reads((CONFIG['dataset_codes'][capture['dataset']], foot), temp, mask, pixel_mm, cells['consensus', 'target'],
                                 lambda h, cooling, a: temp + cooling + a * h, dict(base, outline='consensus', target='target'))
    for r in more:
        if 'cache_row' in r:
            r['cache_row'] += len(reads)
    reads += [(*r, ref_index['consensus', 'other']) for r in lesions]
    save(cache / f"{capture['dataset']}_{foot:03d}.npz", reads, [free[read][:2] for read in free])
    return rows + more


def with_kinds(overlay):
    """configs/lesion_kinds.json laid over the configuration, in this process (the parent and each worker call it)."""
    CONFIG.update(overlay)
    if 'kinds' in overlay and 'kind' not in SPEC_FIELDS:
        SPEC_FIELDS.append('kind')


def stored_reads(directory):
    """A build's lesion-free and lesion reads, one row each."""
    rows = pd.read_csv(directory / 'rows.csv', keep_default_na=False, low_memory=False)
    rows = rows[rows.read.isin(['free', 'lesion'])].astype({'cache_row': int, 'foot': int})
    numeric = ['amplitude', 'diameter_cm', 'aspect', 'n_lobes']
    rows[numeric] = rows[numeric].apply(pd.to_numeric, errors='coerce')
    return rows


def stored_cells(directory, foot, dataset='INAOE'):
    """A foot's reads on the cells, as `save` stored them. Every read of an INAOE foot pairs with one other foot,
    ref_temp[0], and has one cell size."""
    return dict(np.load(directory / 'cache' / f'{dataset}_{foot:03d}.npz'))


def main_reads(rows):
    """{INAOE foot: the cache rows of its lesion-free read, the first, and its +RISE degC lesion reads}."""
    part = rows[(rows.dataset == 'INAOE') & ((rows.read == 'free') | (rows.amplitude == RISE))]
    return {int(foot): np.sort(reads.cache_row.to_numpy()) for foot, reads in part.groupby('foot')}


def job(item):
    return (inaoe_foot if item[0] == 'INAOE' else external_capture)(*item[1:])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--kinds', type=Path, help='configs/lesion_kinds.json: lesion kinds and their amplitudes over configs/lesions.json')
    a = parser.parse_args()
    overlay = json.loads(a.kinds.read_text()) if a.kinds else {}
    with_kinds(overlay)
    cache = a.out / 'cache'
    cache.mkdir(parents=True, exist_ok=True)

    pairs, scale = inaoe_pairs()
    inaoe = [('INAOE', int(i), pairs['subject'][i], pairs['side'][i], (pairs['ref_temp'][i], pairs['ref_mask'][i]), scale[i], cache)
             for i in np.where(pairs['group'] == 'DM')[0]]
    external = (('external', foot, capture, cache) for _, group in groupby(captures(), itemgetter('dataset'))
                for foot, capture in enumerate(group))
    with Pool(a.workers, maxtasksperchild=8, initializer=with_kinds, initargs=(overlay,)) as pool:
        table = pd.DataFrame([r for part in pool.imap_unordered(job, [*external, *inaoe]) for r in part])
    table[table.read == 'excluded'].to_csv(a.out / 'excluded.csv', index=False)
    table[table.read != 'excluded'].to_csv(a.out / 'rows.csv', index=False)
