"""The promoted lesion build reproduces lesion v3 (lab/lesion_v3.py build, the lesions every reported number reads)
exactly on a fixed set of feet, and its lesions keep the invariants criterion C1 states: every centre at least 2 mm
inside the outline it is drawn in and on a pixel the layer's gate keeps, and no warming off the foot's tissue.

Feet: DM004_M (cells unmoved by the N170 trim fix) and DM076_M (rebuilt by it), both sides, and an IAC and a malh12
capture. Rows are compared after a round trip through CSV, as the stored rows.csv was written. The stored rows outside
the feet rebuilt at N170 were read back once with pandas' default float parser and rewritten (lab/lesion_v3.py
rebuild_inaoe), which moves some of their values by one ulp; so each stored value must equal either the build's value
or that parser's reading of it. The readout columns of rows.csv (six_site, tolerant, smoothed, six_offset, one_range)
belong to the comparison stage and are not built here.
"""
import json
import os
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from data.external import iac_capture, malh12_capture
from data.inaoe import MM_PER_CSV_PIXEL, load, load_foot
from detection.insert import HS
from layer.atlas import INAOE_FEET
from layer.cells import reliability
from lesions.build import FROZEN_V2, job
from lesions.field import CONFIG, lesion_field, lesion_spec
from lesions.placement import ZONES, draw, foot_frame

LESION_V3 = Path(os.environ['RESEARCH_DATA_ROOT']) / 'experiments/plantar-thermal-reference/explore_2026-11-11/lesion_v3'
INAOE_TESTED = [('DM004_M', 'L'), ('DM004_M', 'R'), ('DM076_M', 'L'), ('DM076_M', 'R')]
EXTERNAL = {'ADM001_T0': iac_capture, 'IR000062': malh12_capture}
INSIDE_MM = 2.0


@pytest.fixture(scope='module')
def stored():
    return pd.read_csv(LESION_V3 / 'rows.csv', float_precision='round_trip', low_memory=False)


@pytest.fixture(scope='module')
def targets(stored, tmp_path_factory):
    """job items of the tested feet, with each target's (image, outline, pixel size) the lesions were drawn on."""
    cache = tmp_path_factory.mktemp('lesions')
    pairs, scale = load(FROZEN_V2)
    items, images = [], {}
    for subject, side in INAOE_TESTED:
        i = int(np.where((pairs['subject'] == subject) & (pairs['side'] == side))[0][0])
        items.append(('INAOE', i, subject, side, (pairs['ref_temp'][i], pairs['ref_mask'][i]), scale[i], cache))
        temp, _ = load_foot(next(INAOE_FEET.glob(f'*/{subject}')), subject, side)
        images['INAOE', i] = temp, temp > 0, MM_PER_CSV_PIXEL
    for name, load_capture in EXTERNAL.items():
        capture = load_capture(name)
        foot = int(stored.foot[(stored.dataset == capture['dataset']) & (stored.name == name)].iloc[0])
        items.append(('external', foot, capture, cache))
        images[capture['dataset'], foot] = *capture['feet']['L'], capture['pixel_mm']
    return cache, items, images


@pytest.fixture(scope='module')
def built(targets):
    cache, items, _ = targets
    with multiprocessing.get_context('spawn').Pool(len(items)) as pool:   # earlier tests start torch threads; fork could hang
        parts = pool.map(job, items)
    pd.DataFrame([r for part in parts for r in part]).to_csv(cache / 'rows.csv', index=False)
    return pd.read_csv(cache / 'rows.csv', float_precision='round_trip')


@pytest.fixture(scope='module')
def built_default_parse(targets, built):
    return pd.read_csv(targets[0] / 'rows.csv')


def test_rows_equal_lesion_v3(built, built_default_parse, stored):
    for (dataset, foot), new in built.groupby(['dataset', 'foot']):
        old = stored[(stored.dataset == dataset) & (stored.foot == foot)]
        parsed = built_default_parse.loc[new.index]
        assert len(new) == len(old) == 1 + len(ZONES) * CONFIG['lesions_per_zone'] * len(CONFIG['amplitudes_c']) + 3 * (dataset != 'INAOE')
        order = new.cache_row.argsort().to_numpy()
        new, parsed = new.iloc[order].reset_index(drop=True), parsed.iloc[order].reset_index(drop=True)
        old = old.sort_values('cache_row').reset_index(drop=True)
        for column in new.columns:
            where = f'{dataset} {foot} {column}'
            if pd.api.types.is_numeric_dtype(new[column]) and pd.api.types.is_numeric_dtype(old[column]):
                exact, read, kept = (np.asarray(f[column], float) for f in (new, parsed, old))
                same = (kept == exact) | (kept == read) | (np.isnan(kept) & np.isnan(exact))
                assert same.all(), (where, np.flatnonzero(~same)[:5], kept[~same][:3], exact[~same][:3])
            else:
                pd.testing.assert_series_equal(new[column], old[column], check_dtype=False, obj=where)


def test_cache_equals_lesion_v3(targets, built):
    cache = targets[0]
    files = sorted(cache.glob('*.npz'))
    assert len(files) == len(targets[1])
    for path in files:
        new, old = np.load(path), np.load(LESION_V3 / 'cache' / path.name)
        assert sorted(new.files) == sorted(old.files)
        for key in old.files:
            assert new[key].dtype == old[key].dtype and np.array_equal(new[key], old[key]), (path.name, key)


def test_centres_inside_the_outline_and_on_gated_tissue(targets, built):
    """Read on the outline the lesion is drawn in (INAOE's given, the external consensus), not on placement's own
    trimmed outline and stricter gate, so the check does not repeat the rule that drew the centres."""
    lesions = built[built.read == 'lesion']
    assert lesions.placed.all()
    for (dataset, foot), rows in lesions.groupby(['dataset', 'foot']):
        temp, mask, pixel_mm = targets[2][dataset, foot]
        centres = rows[['centre_row', 'centre_col']].to_numpy().astype(int).T
        depth_mm = ndimage.distance_transform_edt(mask)[tuple(centres)] * pixel_mm
        assert depth_mm.min() >= INSIDE_MM, (dataset, foot, depth_mm.min())
        assert (reliability(temp, mask, pixel_mm)[tuple(centres)] > 0).all(), (dataset, foot)


def test_warming_stays_on_tissue(targets):
    """A toe lesion on an IAC capture, whose image holds background and toe gaps: warming and callus cooling are zero
    off the pixels the layer's gate keeps inside the consensus outline, and the warming's peak on the foot is 1."""
    foot = next(f for dataset, f in targets[2] if dataset == 'IAC')
    temp, mask, pixel_mm = targets[2]['IAC', foot]
    valid = (reliability(temp, mask, pixel_mm) > 0) & mask
    z = ZONES.index('toes2_5')
    rng = np.random.default_rng([CONFIG['seed'], CONFIG['dataset_codes']['IAC'], foot, z, 0])
    centre, _ = draw(foot_frame(temp, mask, pixel_mm), 'toes2_5', rng)
    spec = lesion_spec('toes2_5', rng)
    h, _, cooling, valid_share, _ = lesion_field(spec, temp, mask, valid, centre, HS['site_layers'].get('toes2_5', 'forefoot'), pixel_mm, rng)
    assert h.max() == 1.0 and not h[~valid].any() and not cooling[~valid].any()
    assert 0 < valid_share <= 1


KINDS = json.loads(Path('configs/lesion_kinds.json').read_text())


def test_without_kinds_a_lesion_has_no_kind():
    assert 'kind' not in lesion_spec('MTH1', np.random.default_rng(3))


def test_each_kind_follows_its_laws(monkeypatch):
    monkeypatch.setitem(CONFIG, 'kinds', KINDS['kinds'])
    seen = {}
    for seed in range(400):
        zone = ['MTH1', 'hallux', 'heel', 'toes2_5'][seed % 4]
        spec = lesion_spec(zone, np.random.default_rng(seed))
        seen.setdefault(spec['kind'], []).append((zone, spec))
    assert set(seen) == set(KINDS['kinds'])
    assert min(len(v) for v in seen.values()) > 50                       # equally likely kinds
    for kind, drawn in seen.items():
        law = KINDS['kinds'][kind]
        for zone, spec in drawn:
            toe = zone in ('hallux', 'toes2_5')
            if kind == 'focal':
                assert not toe or spec['field_ratio'] == 0
                assert zone != 'hallux' or law['hallux_diameter_cm'][0] <= spec['diameter_cm'] <= law['hallux_diameter_cm'][1]
                continue
            low, high = law['toe_diameter_cm' if toe and 'toe_diameter_cm' in law else 'diameter_cm']
            assert low <= spec['diameter_cm'] <= high and spec['field_ratio'] == 0
            if 'depth_mm' in law:
                assert law['depth_mm'][0] <= spec['depth_mm'] <= law['depth_mm'][1] and spec['depth_class'] == 'dermal'
                assert spec['thick_mm'] <= 2 * spec['depth_mm'] - 0.6


def test_kind_sources_have_their_shape(monkeypatch):
    """A ring's source is empty at its centre and peaks on its radius; a diffuse source is flat inside half its radius;
    separate spots lie further from the first than their own width."""
    from lesions.field import DX_M, N_FINE, lobes
    monkeypatch.setitem(CONFIG, 'kinds', KINDS['kinds'])
    centre = N_FINE // 2
    base = dict(orientation=0.0, aspect=1.0, roughness=0.0, rough_scale_cm=0.3, lobe_spread=0.6, n_lobes=1)
    ring = lobes(base | dict(kind='ring', diameter_cm=2.0, ring_width_cm=0.4), np.random.default_rng(0))
    assert ring[centre, centre] < 0.01 and ring[centre, centre + int(0.01 / DX_M)] == pytest.approx(1.0, abs=0.01)
    diffuse = lobes(base | dict(kind='diffuse', diameter_cm=6.0), np.random.default_rng(0))
    assert diffuse[centre, centre + int(0.015 / DX_M)] > 0.95 and diffuse[centre, centre + int(0.03 / DX_M)] == pytest.approx(0.5, abs=0.02)
    spots = lobes(base | dict(kind='multifocal', diameter_cm=1.0, n_lobes=3), np.random.default_rng(0))
    peaks = np.argwhere((spots == ndimage.maximum_filter(spots, 15)) & (spots > 0.5))
    assert len(peaks) == 3
    distances = np.hypot(*(peaks - [centre, centre]).T) * DX_M / 0.005
    assert sorted(distances)[1] >= KINDS['kinds']['multifocal']['distance_radii'][0] - 0.1
