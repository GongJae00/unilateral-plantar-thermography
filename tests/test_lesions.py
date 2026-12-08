"""The lesions of lesions/simulation/law.py and lesions/simulation/second_simulation.py: the draws keep to their conditions' laws, a solved lesion is as wide
and as warm as it was drawn, and the builds plant them again as the reported run holds them."""
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

from data.layer.cells import inaoe_pairs, reliability
from data.sets.external import cinvestav_capture, iac_capture
from data.sets.inaoe import MM_PER_CSV_PIXEL
from lesions.planting.build import CONDITIONS, SEEDS, condition_lesions, external_capture, inaoe_foot, inaoe_image, second_lesions
from lesions.planting.placement import TOE_ZONES, ZONES, foot_frame
from lesions.simulation import heat, law, second_simulation

PERSON, PIXEL_CM = 'DM004_M', MM_PER_CSV_PIXEL / 10
EXTERNAL = {'ADM001_T0': iac_capture, 'IR000062': cinvestav_capture}
KEY = ['dataset', 'foot', 'cache_row']
INSIDE_MM = 2.0
FEET_WITH_HOLES = [28, 90, 240]     # whose outlines leave a hole between toes


@pytest.mark.parametrize('condition', CONDITIONS)
def test_draws_keep_to_the_conditions_law(condition):
    limits = law.CONDITIONS[condition]
    assert sum(law.sites(condition).values()) == pytest.approx(1) and set(law.sites(condition)) <= set(ZONES)
    for seed in range(200):
        zone = list(law.sites(condition))[seed % len(law.sites(condition))]
        lesion = law.draw_lesion(condition, zone, np.random.default_rng(seed))
        if zone in TOE_ZONES:
            assert lesion['width_cm'] <= law.CONFIG['toe_width_cm'][zone][1] and lesion['surround'] == 0
        elif 'width_cm' in limits:
            assert limits['width_cm']['range'][0] <= lesion['width_cm'] <= limits['width_cm']['range'][1]
        assert lesion['wound_cm'] < lesion['width_cm'] and not (lesion['wound_cm'] and lesion['callus_mm'])
        assert lesion['depth_mm'] - lesion['thick_mm'] / 2 >= law.CONFIG['dermis_top_mm'] - 1e-9


@pytest.fixture(scope='module')
def warm_plate():
    """A plate of skin at 30 degC wider than any lesion, with its solver's arguments around its middle."""
    temp = np.full((181, 181), 30.0)
    return dict(temp=temp, mask=temp > 0, tissue=temp > 0, center=np.array([90, 90]), pixel_mm=MM_PER_CSV_PIXEL)


def test_a_solved_lesion_is_as_wide_and_as_warm_as_drawn(warm_plate):
    for seed in range(4):
        lesion = law.draw_lesion('pre_ulcer', 'MTH1', np.random.default_rng(seed)) | dict(surround=0.0)
        solution = law.solve(lesion, **warm_plate)
        own, of_foot = law.at_rise(solution, 1.0)
        assert own.max() == pytest.approx(1.0, rel=1e-6) and not of_foot.any()
        assert law.half_width(own, PIXEL_CM) == pytest.approx(lesion['width_cm'], abs=0.6)
        np.testing.assert_allclose(law.at_rise(solution, law.greatest_rise(solution))[0], solution['images'][-1], atol=1e-9)      # at heat.MOST_PERFUSION


@pytest.mark.parametrize('callus_mm', [0.5, 2.0])
def test_a_lesion_under_a_callus_is_solved_at_the_calluss_deficit(callus_mm, warm_plate, monkeypatch):
    """What leaves the callus for the air at that deficit is the heat its keratin conducts up to the surface."""
    skin_warmth, seen = heat.skin_warmth, []
    monkeypatch.setattr(heat, 'skin_warmth', lambda shape, deficit, *rest: seen.append(deficit) or skin_warmth(shape, deficit, *rest))
    for callus in (0.0, callus_mm):
        law.solve(law.draw_lesion('pre_ulcer', 'MTH1', np.random.default_rng(0)) | dict(callus_mm=callus), **warm_plate)
    (bare, covered), step = (deficit.mean() for deficit in seen), 1e-4
    conducted = lambda layers, deficit: layers[0][0] * deficit * (1 - heat.deficit_profile(layers, step)) / step
    air = bare + conducted(heat.SOLE['forefoot'], bare) / heat.H_SKIN          # its deficit, from the heat balance of bare skin
    assert bare == pytest.approx(heat.T_ART - 30) and heat.H_SKIN * (air - covered) == pytest.approx(conducted(heat.with_callus('forefoot', callus_mm), covered), rel=0.01)


def test_the_whole_foots_warming_is_its_share_of_the_rise_at_the_lesion(warm_plate):
    lesion = law.draw_lesion('charcot', 'midfoot_lateral', np.random.default_rng(0)) | dict(whole_foot=0.6)
    solution = law.solve(lesion, **warm_plate)
    own, of_foot = law.at_rise(solution, 2.0)
    assert of_foot[solution['at_peak']] == pytest.approx(1.2) and (own + of_foot).max() == pytest.approx(2.0, abs=0.02)


@pytest.mark.parametrize('foot', FEET_WITH_HOLES)
def test_a_center_lies_on_the_foots_tissue(foot, inaoe_thermograms):
    _, _, temp, mask, _ = inaoe_image(foot)
    holes = ndimage.binary_fill_holes(mask) & ~mask
    frame = foot_frame(temp, mask, MM_PER_CSV_PIXEL)
    pieces, _ = ndimage.label(frame['tissue'], np.ones((3, 3)))
    assert holes.any() and not (frame['reliable'] & holes).any() and len(np.unique(pieces[frame['reliable']])) == 1


def test_warmth_does_not_cross_a_gap(warm_plate):
    """A gap beside the lesion: the skin across it is warmed only as far as the way around the gap lets it."""
    tissue = warm_plate['tissue'].copy()
    tissue[:150, 96:99] = False
    lesion = law.draw_lesion('pre_ulcer', 'MTH1', np.random.default_rng(1)) | dict(surround=0.0)
    whole, cut = (law.at_rise(law.solve(lesion, **warm_plate | dict(tissue=t)), 1.0)[0] for t in (warm_plate['tissue'], tissue))
    assert not cut[~tissue].any() and whole[90, 102] > 0.2 > 0.02 > cut[90, 102]


def test_second_simulations_warmth_is_the_insulated_bioheat_kernel():
    lesion = dict(offsets_mm=np.zeros((1, 2)), depths_mm=np.array([5.0]), weights=np.array([1.0]), lp_mm=10.0)
    warmth = second_simulation.warmth(lesion, np.ones((41, 41), bool), (20, 20), MM_PER_CSV_PIXEL)
    distance = np.hypot(7 * MM_PER_CSV_PIXEL, 5.0)
    assert warmth[20, 27] == pytest.approx(np.exp(-(distance - 5) / 10) * 5 / distance) and warmth.argmax() == 20 * 41 + 20


def inaoe_conditions(foot, temp, mask, frame, pixel_mm):
    return condition_lesions(['pre_ulcer'], SEEDS['INAOE'], foot, temp, mask, frame, pixel_mm)


def assert_equal_to_the_reported_build(rows, cache, build):
    """The rows and cells of reads planted again against the same lesions of the reported build."""
    lesion = ['foot', 'read', 'target', 'condition', 'zone', 'k', 'rise_c']
    stored = pd.read_csv(build / 'rows.csv', low_memory=False)
    stored = stored[stored.name.isin(rows.name)]
    rows = rows.merge(stored[[*lesion, 'cache_row']], on=lesion, how='left', suffixes=('', '_stored'), validate='one_to_one')
    for (dataset, foot), part in rows.groupby(['dataset', 'foot']):
        mine, theirs = (np.load(folder / f'{dataset}_{foot:03d}.npz') for folder in (cache, build / 'cache'))
        for name in ('temp', 'mask', 'zone', 'cm'):
            np.testing.assert_allclose(mine[name][part.cache_row], theirs[name][part.cache_row_stored.astype(int)], atol=1e-4, err_msg=name)


@pytest.mark.parametrize('build, lesions_of', [('test', inaoe_conditions), ('second_simulation', second_lesions)])
def test_lesions_equal_the_reported_build(build, lesions_of, reported, inaoe_thermograms, tmp_path):
    foot = int(np.flatnonzero(inaoe_pairs()[0]['subject'] == PERSON)[0])
    rows = pd.DataFrame(inaoe_foot(foot, lesions_of, tmp_path))
    assert_equal_to_the_reported_build(rows, tmp_path, reported / build)

    _, _, temp, mask, _ = inaoe_image(foot)
    centers = tuple(rows[rows.read == 'lesion'][['center_row', 'center_col']].to_numpy().astype(int).T)
    assert (ndimage.distance_transform_edt(mask)[centers] * MM_PER_CSV_PIXEL).min() >= INSIDE_MM
    assert (reliability(temp, mask, MM_PER_CSV_PIXEL)[centers] > 0).all()


def test_other_cameras_lesions_equal_the_reported_build(reported, other_cameras, tmp_path):
    stored = pd.read_csv(reported / 'test/rows.csv', low_memory=False).drop_duplicates('name').set_index('name')
    rows = [row for name, load in EXTERNAL.items() for row in external_capture(load(name) | dict(foot=int(stored.foot[name])), ['pre_ulcer'], tmp_path)]
    assert_equal_to_the_reported_build(pd.DataFrame(rows), tmp_path, reported / 'test')
