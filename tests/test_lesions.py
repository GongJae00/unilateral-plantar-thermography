"""The lesions planted by each of the four laws equal the reported builds on a fixed set of feet, in every draw and every cell,
and keep their invariants: a center at least 2 mm inside the outline it is drawn in, and no warming off the foot's tissue.

A law's feet are few, since a foot takes up to a minute: of the focal law, both of DM004_M (cells unmoved by the outline
trim) and of DM076_M (rebuilt by it). Rows are compared after a round trip through CSV, as the stored rows.csv was written.
"""
import multiprocessing

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from data.external import cinvestav_capture, iac_capture
from data.inaoe import MM_PER_CSV_PIXEL, load_foot
from layer.cells import inaoe_pairs, reliability
from lesions import second_generator
from lesions.build import LAWS, external_capture, inaoe_foot
from lesions.field import DX_M, KINDS, N_FINE, kind_spec, lesion_field, lesion_spec, lobes
from lesions.placement import ZONES, draw, foot_frame

FEET = dict(focal=['DM004_M', 'DM076_M'], kinds=['DM076_M'], second_generator=['DM004_M', 'DM076_M'], mechanisms=['DM004_M'])
BUILDS = dict(focal='lesions', kinds='kinds', second_generator='second_generator', mechanisms='mechanisms')      # the folders of runs/reported
EXTERNAL = {'ADM001_T0': iac_capture, 'IR000062': cinvestav_capture}
KEY = ['dataset', 'foot', 'cache_row']
INSIDE_MM = 2.0


def built(jobs, cache):
    """rows.csv of the given (function, its arguments), as the build writes it."""
    with multiprocessing.get_context('spawn').Pool(len(jobs)) as pool:      # earlier tests start torch threads; fork could hang
        rows = [pool.apply_async(function, arguments) for function, arguments in jobs]
        pd.DataFrame([row for foot in rows for row in foot.get()]).to_csv(cache / 'rows.csv', index=False)
    return pd.read_csv(cache / 'rows.csv', float_precision='round_trip').set_index(KEY)


def assert_equal_to_the_reported_build(rows, cache, build):
    stored = pd.read_csv(build / 'rows.csv', float_precision='round_trip', low_memory=False).set_index(KEY)
    pd.testing.assert_frame_equal(rows, stored.loc[rows.index, rows.columns], check_dtype=False, rtol=1e-14, atol=0)
    for (dataset, foot), part in rows.groupby(['dataset', 'foot']):
        mine, theirs = (np.load(folder / f'{dataset}_{foot:03d}.npz') for folder in (cache, build / 'cache'))
        assert sorted(mine.files) == sorted(theirs.files)
        assert len(part) == len(theirs['temp'])
        for name in theirs.files:
            assert mine[name].dtype == theirs[name].dtype and np.array_equal(mine[name], theirs[name]), (foot, name)


@pytest.mark.parametrize('law', list(LAWS))
def test_lesions_and_reads_equal_the_reported_build(law, reported, inaoe_thermograms, tmp_path):
    pairs, _ = inaoe_pairs()
    feet = np.flatnonzero(np.isin(pairs['subject'], FEET[law])).tolist()
    rows = built([(inaoe_foot, (foot, LAWS[law], tmp_path)) for foot in feet], tmp_path)
    assert len(rows) == len(feet) * (1 + len(ZONES) * LAWS[law].lesions_per_zone * len(LAWS[law].amplitudes_c))
    assert_equal_to_the_reported_build(rows, tmp_path, reported / BUILDS[law])

    for foot, lesions in rows[rows.read == 'lesion'].groupby('foot'):
        temp, _ = load_foot(str(pairs['subject'][foot]), str(pairs['side'][foot]))
        centers = tuple(lesions[['center_row', 'center_col']].to_numpy().astype(int).T)
        assert (ndimage.distance_transform_edt(temp > 0)[centers] * MM_PER_CSV_PIXEL).min() >= INSIDE_MM
        assert (reliability(temp, temp > 0, MM_PER_CSV_PIXEL)[centers] > 0).all()


def test_other_cameras_reads_equal_the_reported_build(reported, other_cameras, tmp_path):
    stored = pd.read_csv(reported / 'lesions/rows.csv', low_memory=False).drop_duplicates('name').set_index('name')
    rows = built([(external_capture, (load(name) | dict(foot=int(stored.foot[name])), LAWS['focal'], tmp_path)) for name, load in EXTERNAL.items()], tmp_path)
    assert len(rows) == 2 * (4 + len(ZONES) * LAWS['focal'].lesions_per_zone * len(LAWS['focal'].amplitudes_c))
    assert_equal_to_the_reported_build(rows, tmp_path, reported / 'lesions')


def test_warming_stays_on_tissue(other_cameras):
    """A toe lesion on an IAC capture, whose image holds background and toe gaps: warming and callus cooling are zero
    off the pixels the layer's gate keeps inside the outline, and the warming's peak on the foot is 1."""
    capture = iac_capture('ADM001_T0')
    temp, mask, pixel_mm = capture['images']['target'], capture['outlines']['consensus']['target'], capture['pixel_mm']
    frame, rng = foot_frame(temp, mask, pixel_mm), np.random.default_rng(1)
    center = draw(frame, 'toes2_5', rng)
    spec = lesion_spec('toes2_5', rng) | dict(callus_mm=1.0)
    warming, cooling, measures = lesion_field(spec, temp, mask, frame['tissue'], center, 'forefoot', pixel_mm, rng)
    assert warming.max() == 1.0 and cooling.min() < 0
    assert not warming[~frame['tissue']].any() and not cooling[~frame['tissue']].any()
    assert 0 < measures['valid_share'] <= 1


def test_second_generators_rise_is_the_insulated_bioheat_kernel():
    spec = dict(offsets_mm=np.zeros((1, 2)), depths_mm=np.array([5.0]), weights=np.array([1.0]), lp_mm=10.0)
    rise = second_generator.surface_rise((41, 41), (20, 20), spec)
    distance = np.hypot(7 * MM_PER_CSV_PIXEL, 5.0)
    assert rise[20, 27] == pytest.approx(np.exp(-distance / 10.0) / distance, abs=1e-9)
    assert rise.argmax() == 20 * 41 + 20


def test_second_generators_rise_peaks_at_one_on_the_tissue():
    tissue = np.zeros((41, 41), bool)
    tissue[5:30, 8:34] = True
    spec = second_generator.lesion_spec('heel', np.random.default_rng(1))
    warming, _, _ = second_generator.lesion_field(spec, None, None, tissue, (18, 20), 'heel', MM_PER_CSV_PIXEL, None)
    assert warming[tissue].max() == pytest.approx(1, abs=1e-12) and not warming[~tissue].any()


def test_each_kind_follows_its_laws():
    seen = {}
    for seed in range(400):
        zone = ['MTH1', 'hallux', 'heel', 'toes2_5'][seed % 4]
        spec = kind_spec(zone, np.random.default_rng(seed))
        seen.setdefault(spec['kind'], []).append((zone, spec))
    assert set(seen) == set(KINDS)
    assert min(len(v) for v in seen.values()) > 50                       # equally likely kinds
    for kind, drawn in seen.items():
        law = KINDS[kind]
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


def test_kind_sources_have_their_shape():
    """A ring's source is empty at its center and peaks on its radius; a diffuse source is flat inside half its radius;
    separate spots lie further from the first than their own width."""
    center = N_FINE // 2
    base = dict(orientation=0.0, aspect=1.0, roughness=0.0, rough_scale_cm=0.3, n_lobes=1)
    ring = lobes(base | dict(kind='ring', diameter_cm=2.0, ring_width_cm=0.4), np.random.default_rng(0))
    assert ring[center, center] < 0.01 and ring[center, center + int(0.01 / DX_M)] == pytest.approx(1.0, abs=0.01)
    diffuse = lobes(base | dict(kind='diffuse', diameter_cm=6.0), np.random.default_rng(0))
    assert diffuse[center, center + int(0.015 / DX_M)] > 0.95 and diffuse[center, center + int(0.03 / DX_M)] == pytest.approx(0.5, abs=0.02)
    spots = lobes(base | dict(kind='multifocal', diameter_cm=1.0, n_lobes=3), np.random.default_rng(0))
    peaks = np.argwhere((spots == ndimage.maximum_filter(spots, 15)) & (spots > 0.5))
    assert len(peaks) == 3
    distances = np.hypot(*(peaks - [center, center]).T) * DX_M / 0.005
    assert sorted(distances)[1] >= KINDS['multifocal']['distance_radii'][0] - 0.1
