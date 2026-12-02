"""The conditions against the runs that first read them: lesions.conditions rebuilds the mirrored-warmth builds of
runs/explore_2026-11-30/mirrored_warmth_N298 and the cut builds of runs/explore_2026-11-30/partial_amputation_N302
identically (rows.csv byte for byte, every cache array with its dtype), and each foot's lesion-free read under a
cooled territory equals runs/explore_2026-12-01/territory_augmentation_N313's (the same cooling, built there with
every lesion read). comparison.conditions on the stored mirrored and cut builds gives mirrored_warmth.json and
partial_amputation.json (its hallux and toes entries) value for value, on the stock pair's tables those runs read,
whose rules.csv drew the z-score rule's atlas from each build's own feet (before N379).
Share 0 is not compared: it is comparison.criteria.credits on the main tables, the located entry of
results/alarm.json, and N298 read it on a copy it scored again on cuda. The records hold full-precision floats, so
values are compared at 1e-9."""
import filecmp
import json

import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from comparison import conditions as K
from comparison import criteria as C
from lesions import conditions as L

MIRRORED = S.RUNS / 'explore_2026-11-30/mirrored_warmth_N298'
CUT = S.RUNS / 'explore_2026-11-30/partial_amputation_N302'
N313 = S.RUNS / 'explore_2026-12-01/territory_augmentation_N313/builds'
COOLED = {'one_foot': N313 / 'PT_a2', 'both_feet': N313 / 'PT_both_a2'}
STORED_BUILDS = {f'mirror_{share:g}': MIRRORED / f'mirror_{share:g}' for share in L.MIRROR_SHARES} | \
                {f'cut_{cut}': CUT / cut for cut in L.CUTS}
TOLERANCE = 1e-9


def values(record, prefix=()):
    if isinstance(record, dict):
        return {path: value for key, sub in record.items() for path, value in values(sub, prefix + (key,)).items()}
    return {prefix: record}


def test_builds_equal_the_stored_ones(tmp_path):
    for share in L.MIRROR_SHARES:
        L.mirrored_build(C.STOCK_TABLES, tmp_path / f'mirror_{share:g}', share)
    for cut in L.CUTS:
        L.cut_build(C.STOCK_TABLES, tmp_path / f'cut_{cut}', cut)
    for name, stored in STORED_BUILDS.items():
        assert filecmp.cmp(tmp_path / name / 'rows.csv', stored / 'rows.csv', shallow=False), name
        caches = sorted(p.name for p in (stored / 'cache').glob('*.npz'))
        assert sorted(p.name for p in (tmp_path / name / 'cache').glob('*.npz')) == caches
        for cache in caches:
            ours, theirs = dict(np.load(tmp_path / name / 'cache' / cache)), dict(np.load(stored / 'cache' / cache))
            assert set(ours) == set(theirs)
            for key in theirs:
                assert ours[key].dtype == theirs[key].dtype and np.array_equal(ours[key], theirs[key]), (name, cache, key)


def test_cooled_builds_equal_the_stored_lesion_free_reads(tmp_path):
    keys = ['dataset', 'unit', 'name', 'foot', 'read', 'side']
    for name, sides in L.COOLINGS.items():
        L.cooled_build(C.TABLES, tmp_path / name, sides)
        rows = pd.read_csv(tmp_path / name / 'rows.csv', keep_default_na=False, low_memory=False)
        stored = pd.read_csv(COOLED[name] / 'rows.csv', keep_default_na=False, low_memory=False)
        stored = stored[stored.read == 'free'].astype({'cache_row': int})
        assert rows[keys].sort_values('foot').reset_index(drop=True).equals(stored[keys].sort_values('foot').reset_index(drop=True))
        assert len(list((tmp_path / name / 'cache').glob('*.npz'))) == len(stored)
        for row in stored.itertuples():
            ours = np.load(tmp_path / name / 'cache' / f'INAOE_{row.foot:03d}.npz')
            theirs = np.load(COOLED[name] / 'cache' / f'INAOE_{row.foot:03d}.npz')
            assert len(ours['temp']) == 1 and all(ours[key].dtype == theirs[key].dtype for key in theirs.files)
            for key in ['temp', 'mask', 'zone', 'cm']:
                assert np.array_equal(ours[key][0], theirs[key][row.cache_row]), (name, row.foot, key)
            for key in ['ref_temp', 'ref_mask']:
                assert np.array_equal(ours[key][ours['ref'][0]], theirs[key][theirs['ref'][row.cache_row]]), (name, row.foot, key)


@pytest.fixture(scope='module')
def mine(tmp_path_factory):
    folder = tmp_path_factory.mktemp('conditions')
    for name, stored in STORED_BUILDS.items():
        (folder / name).symlink_to(stored)
    stored = C.tables(C.STOCK_TABLES, C.STOCK)
    return C.plain({'mirrored warmth': K.mirrored_warmth(stored, folder, C.STOCK), 'cut feet': K.cut_feet(stored, folder, C.STOCK)})


def test_readouts_equal_the_stored_runs(mine):
    mirrored = json.loads((MIRRORED / 'mirrored_warmth.json').read_text())
    cut = json.loads((CUT / 'partial_amputation.json').read_text())
    del mirrored['0']
    stored = values({'mirrored warmth': mirrored, 'cut feet': {c: cut[c] for c in L.CUTS}})
    computed = {path: value for path, value in values(mine).items() if path[:2] != ('mirrored warmth', '0')}
    assert set(computed) == set(stored)
    for path, value in stored.items():
        assert computed[path] == value if isinstance(value, str) else abs(computed[path] - value) <= TOLERANCE, path


def test_flat_other_foot_holds_the_other_foot_at_its_mean(tmp_path):
    """Every kept read is the stored one, against the stored other foot's outline held at that foot's mean temperature
    over the outline (float32), zero outside it."""
    L.flat_build(C.TABLES, tmp_path)
    match = ['foot', 'read', 'zone', 'k']
    stored_rows = pd.read_csv(C.TABLES / 'rows.csv', keep_default_na=False, low_memory=False)
    stored_rows = stored_rows[L.kept(stored_rows)]
    rows = pd.read_csv(tmp_path / 'rows.csv', keep_default_na=False, low_memory=False)
    both = rows.merge(stored_rows[[*match, 'cache_row']], on=match, suffixes=('', '_stored'), validate='one_to_one')
    assert len(both) == len(rows) == len(stored_rows)
    for foot, part in list(both.groupby('foot'))[::25]:
        flat, stored = np.load(tmp_path / 'cache' / f'INAOE_{foot:03d}.npz'), np.load(C.TABLES / 'cache' / f'INAOE_{foot:03d}.npz')
        new, old = part.cache_row.astype(int).to_numpy(), part.cache_row_stored.astype(int).to_numpy()
        for key in ['temp', 'mask', 'zone', 'cm']:
            assert np.array_equal(flat[key][new], stored[key][old]), key
        other_temp, other_mask = flat['ref_temp'][flat['ref'][new]], flat['ref_mask'][flat['ref'][new]]
        stored_temp, stored_mask = stored['ref_temp'][stored['ref'][old]], stored['ref_mask'][stored['ref'][old]]
        assert np.array_equal(other_mask, stored_mask)
        for temp, mask, unflattened in zip(other_temp, other_mask, stored_temp):
            assert (temp[mask] == np.float32(unflattened[mask].mean())).all() and (temp[~mask] == 0).all()
