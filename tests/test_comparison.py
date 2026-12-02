"""The comparison stage against its stored builds. The rule statistics read from the cached cells equal the reported
build's rules.csv (comparison.criteria.TABLES); read over the region lesion_v3 used (every valid cell 2 inside the
edge), INAOE's statistics equal lesion_v3's stored columns (the stored pair's rows.csv beside its anatomic.csv and
one_atlas.csv; the external outlines have changed since). The retired pair's readouts equal the stored scores of the build it read
(comparison.criteria.STOCK_TABLES), and the criteria print that build's recorded numbers with the same seeds. A planted
foot with one hot cell pins where each detector peaks and how a lesion is credited. The tables are written by
    OMP_NUM_THREADS=1 PYTHONPATH=. nice uv run python -m comparison.rules --tables <dir>
    PYTHONPATH=. uv run python -m alarm.score --mode two_foot|one_foot --tables <dir>
"""
import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from alarm.train import alarm_region
from comparison import criteria as C
from comparison import rules as R
from data.external import iac_capture, malh12_capture
from data.inaoe import GRID
from layer.cells import frozen_folds, reading_region
from lesions.placement import peak_distance


TABLES = C.TABLES
LESION_V3 = C.STOCK_TABLES.parent / 'lesion_v3'
CACHE = TABLES / 'cache'
FEET = {('INAOE', 'DM004_M'): [96, 97], ('INAOE', 'DM076_M'): [240, 241], ('IAC', 'ADM001_T0'): [0], ('malh12', 'IR000062'): [44]}
KEY = ['dataset', 'foot', 'cache_row']
ATOL = 1e-4     # the cache holds float32 cells; lesion_v3's build read the float64 ones
LESION_V3_STATISTICS = [s for s in R.STATISTICS if s not in ('one_hottest', 'one_itr')]
CM = np.array([0.25, 0.5])     # (row, col) cell size of the planted foot, unequal so that swapped axes show


def reads_table(directory=TABLES):
    rows = pd.read_csv(directory / 'rows.csv', keep_default_na=False, low_memory=False)
    return rows[rows.read.isin(['free', 'lesion']) & (rows.cache_row != '')].astype({'cache_row': int, 'foot': int})


@pytest.fixture(scope='module')
def stored():
    """The official run's rule statistics of every read."""
    return reads_table().drop(columns=R.STATISTICS, errors='ignore').merge(pd.read_csv(TABLES / 'rules.csv'), on=KEY)


@pytest.fixture(scope='module')
def lab_stored():
    """lesion_v3's rule statistics of every read, over its region (every valid cell 2 inside the edge)."""
    rows = reads_table(C.STOCK_TABLES)
    for path in ['anatomic.csv', 'one_atlas.csv']:
        rows = rows.merge(pd.read_csv(LESION_V3 / path), on=KEY)
    rows[LESION_V3_STATISTICS] = rows[LESION_V3_STATISTICS].apply(pd.to_numeric)
    return rows


def largest_difference(mine, theirs, columns):
    """{column: largest |difference|} where both are finite, after checking they are finite on the same reads."""
    mine, theirs = mine[columns].to_numpy(float), theirs[columns].to_numpy(float)
    assert (np.isfinite(mine) == np.isfinite(theirs)).all()
    assert np.array_equal(mine[~np.isfinite(mine)], theirs[~np.isfinite(theirs)], equal_nan=True)
    finite = np.isfinite(theirs)
    return {k: np.abs(mine - theirs)[:, j][finite[:, j]].max(initial=0) for j, k in enumerate(columns)}


def capture_statistics(dataset, name, stored):
    """Every rule statistic of every read of the capture, lesion-free and lesion, from the cached cells, beside the
    stored rows."""
    folds = frozen_folds()
    feet = np.sort(stored[stored.dataset == 'INAOE'].foot.unique())   # the INAOE feet rules.table reads, not the cache's files
    first_reads = [np.load(CACHE / f'INAOE_{f:03d}.npz') for f in feet]
    atlases = R.population_atlases(np.stack([R.deviation(c['temp'][0], c['mask'][0]) for c in first_reads]), folds[feet])
    reads = stored[(stored.dataset == dataset) & (stored.name == name)].set_index(KEY)
    mine = []
    for foot in FEET[dataset, name]:
        part = reads.loc[dataset, foot]
        if dataset == 'INAOE':
            sites, atlas = R.inaoe_sites(name, part.side.iloc[0]), atlases[folds[foot]]
        else:
            sites, atlas = R.capture_sites((iac_capture if dataset == 'IAC' else malh12_capture)(name)), atlases['all']
        on_reads = dict(zip(part.index, zip(part.outline, part.target)))
        mine.append(R.foot_statistics(np.load(CACHE / f'{dataset}_{foot:03d}.npz'), on_reads, sites, atlas).assign(dataset=dataset, foot=foot))
    assert set(reads.read) == {'free', 'lesion'}
    return pd.concat(mine).set_index(KEY).loc[reads.index], reads


@pytest.mark.parametrize('dataset, name', list(FEET))
def test_rules_from_cells(dataset, name, stored):
    worst = largest_difference(*capture_statistics(dataset, name, stored), [*R.STATISTICS, *R.FOOT_COLUMNS])
    assert all(w <= ATOL for w in worst.values()), worst


@pytest.mark.parametrize('dataset, name', [key for key in FEET if key[0] == 'INAOE'])
def test_rules_on_the_lab_region_equal_lesion_v3(dataset, name, lab_stored, monkeypatch):
    monkeypatch.setattr(R, 'reading_region', lambda valid: alarm_region(valid, valid))
    worst = largest_difference(*capture_statistics(dataset, name, lab_stored), LESION_V3_STATISTICS)
    assert all(w <= ATOL for w in worst.values()), worst


def test_rules_and_nets_read_the_same_cells():
    """A lesion with no cell of the reading region in its zone is unreadable to the every-cell rules and to the nets
    alike, two-foot and one-foot, and no other lesion is."""
    t = C.tables(C.STOCK_TABLES, C.STOCK)
    lesions = t[t.amplitude.notna()]
    unread = lambda columns: np.isneginf(lesions[columns]).all(axis=1)
    assert (unread(['tolerant']) == unread(['net_toe', 'net_body'])).all()
    assert (unread(['one_range']) == unread(['one_toe', 'one_body'])).all()
    assert unread(['tolerant']).sum() > 0


def test_lesion_free_units():
    """malh12 is counted by session, each read on its first capture, one person per session; IAC by capture, 19 persons."""
    t = C.tables(C.STOCK_TABLES, C.STOCK)
    malh12, iac = C.free_units(t, 'malh12', 'consensus'), C.free_units(t, 'IAC', 'consensus')
    assert (len(malh12), malh12.person.nunique()) == (31, 31)
    assert (len(iac), iac.person.nunique()) == (75, 19)


@pytest.fixture(scope='module')
def result():
    return C.criteria(C.STOCK_TABLES, recipes=C.STOCK)


def rounded(value):
    return round(value, 3)


def interval(r):
    return tuple(rounded(r[k]) for k in ('gap', 'low', 'high'))


def test_thresholds(result):
    t = result['C5']['thresholds']
    assert (rounded(t['six_site_matched']), rounded(t['final_toe']), rounded(t['final_body'])) == (1.892, 5.804, 5.157)


def test_in_source(result):
    s = result['in_source']
    assert (s['lesions'], s['feet'], s['subjects']) == (4392, 244, 122)
    assert {d: rounded(v) for d, v in s['catch'].items()} == dict(literal=0.128, matched=0.182, offset=0.197, tolerant=0.322, anatomic=0.199,
                                                                   anatomic_literal=0.172, final=0.593, smoothed=0.233)
    assert rounded(s['lesion_free_alarm']['literal']) == 0.279 and rounded(s['lesion_free_alarm']['anatomic_literal']) == 0.279
    assert s['C2']['rule'] == 'tolerant' and interval(s['C2']) == (0.271, 0.173, 0.382)
    assert s['C2 rule zones']['lesions'] == 2928 and interval(s['C2 rule zones']) == (0.279, 0.176, 0.384)


def test_zones(result):
    official = dict(hallux=('tolerant', 0.162, 0.074, 0.268), MTH1=('tolerant', 0.281, 0.135, 0.369), MTH3_4=('tolerant', 0.301, 0.168, 0.436),
                    MTH5=('tolerant', 0.289, 0.162, 0.393), midfoot_lateral=('tolerant', 0.391, 0.256, 0.492), heel=('tolerant', 0.250, 0.119, 0.363),
                    toes2_5=('tolerant', 0.076, 0.020, 0.184), midfoot_central=('tolerant', 0.379, 0.230, 0.525), MTH2=('tolerant', 0.311, 0.189, 0.441))
    c3 = result['in_source']['C3']
    assert {z: (c3[z]['rule'], *interval(c3[z])) for z in official} == official


def test_departure(result):
    c8 = result['in_source']['C8']
    assert interval(c8['far']) == (0.232, 0.133, 0.329) and rounded(c8['near']['gap']) == 0.296
    assert (rounded(c8['far']['method']), rounded(c8['far']['best'])) == (0.547, 0.315)
    far = c8['far_lesions']
    assert (round(far['median_diameter_cm'], 2), round(far['median_aspect'], 2), round(far['share_with_lobes'], 2)) == (2.25, 1.72, 0.72)


def test_carried_over(result):
    official = {'IAC consensus': (75, 0.133, 0.120, 0.053), 'IAC given': (75, 0.213, 0.147, 0.040),
                'malh12 consensus': (31, 0.226, 0.129, 0.129), 'malh12 given': (31, 0.258, 0.129, 0.129)}
    sites = result['C5']['sites']
    assert {s: (r['captures'], *(rounded(r['alarm'][d]) for d in ('final', 'matched', 'literal'))) for s, r in sites.items()} == official
    # transfer: means at 5 / 10 / 20 lesion-free captures, and the 5-95 % range at 10
    means = {'IAC consensus': dict(final=(0.186, 0.180, 0.183), matched=(0.321, 0.316, 0.334), anatomic=(0.182, 0.168, 0.168)),
             'IAC given': dict(final=(0.195, 0.185, 0.184), matched=(0.317, 0.301, 0.310), anatomic=(0.229, 0.208, 0.191)),
             'malh12 consensus': dict(final=(0.254, 0.260, 0.276), matched=(0.331, 0.340, 0.326), anatomic=(0.210, 0.215, 0.195)),
             'malh12 given': dict(final=(0.262, 0.269, 0.271), matched=(0.337, 0.322, 0.302), anatomic=(0.206, 0.210, 0.204))}
    assert {s: {d: tuple(rounded(r['transfer'][d][n]['mean']) for n in ('5', '10', '20')) for d in C.TRANSFER} for s, r in sites.items()} == means
    t = sites['IAC consensus']['transfer']
    assert [(rounded(t[d]['10']['p5']), rounded(t[d]['10']['p95'])) for d in C.TRANSFER] == [(0.092, 0.247), (0.092, 0.508), (0.046, 0.308)]
    assert rounded(sites['malh12 consensus']['alarm']['anatomic']) == 0.129


def test_carried_over_excess(result):
    """The final alarm's carried-over excess over the matched rule, resampled by person (malh12 by session)."""
    official = {'IAC consensus': (19, 0.013, -0.120, 0.125), 'IAC given': (19, 0.067, -0.079, 0.222),
                'malh12 consensus': (31, 0.097, -0.032, 0.226), 'malh12 given': (31, 0.129, 0.032, 0.258)}
    sites = result['C5']['sites']
    assert {s: (r['persons'], *(rounded(r['excess'][k]) for k in ('final_minus_matched', 'low', 'high'))) for s, r in sites.items()} == official


def test_ulcer_sites_and_rises(result):
    """The +2 degC lead weighted by incident ulcer site (Ledoux 2013), at the toe output's share of 0.24, and
    the peak rises at which the final alarm and the strongest rule find 0.5 and 0.9 of the lesions."""
    s = result['in_source']['ulcer sites']
    assert s['rule'] == 'tolerant' and (rounded(s['method']), rounded(s['best'])) == (0.569, 0.359) and interval(s) == (0.210, 0.134, 0.312)
    budget = result['toe_budget']
    assert budget['toe_share'][-2] == 0.24 and interval(budget['ulcer_gap'][-2]) == (0.217, 0.120, 0.331)
    assert {d: (round(r['0.5'], 2), round(r['0.9'], 2)) for d, r in result['rises'].items() if d in ('final', 'tolerant')} == \
        dict(tolerant=(2.43, 3.87), final=(1.82, 3.17))


def test_share_dependence(result):
    """The +2 degC lead against the rules set at the share, at IAC's own share (0.067), malh12's (0.16) and the frozen one."""
    lead = {round(float(k), 3): interval(v['all']) for k, v in result['share_dependence'].items()}
    assert (lead[0.067], lead[0.16], lead[0.32]) == ((0.088, 0.007, 0.199), (0.236, 0.066, 0.341), (0.271, 0.169, 0.382))


def test_one_foot(result):
    c6 = result['C6']
    assert c6['catch']['rule'] == 'one_atlas' and (rounded(c6['catch']['method']), rounded(c6['catch']['best'])) == (0.574, 0.256)
    assert interval(c6['catch']) == (0.317, 0.213, 0.368)
    assert {s: rounded(a['alarm']) for s, a in c6['alarm'].items()} == {'IAC consensus': 0.160, 'IAC given': 0.133, 'malh12 consensus': 0.290,
                                                                        'malh12 given': 0.323}
    assert not c6['passed']


def test_own_threshold(result):
    official = dict(IAC=(75, 19, 0.053, 'anatomic', 0.348, 0.140, 0.208, 0.156, 0.394, 0.238),
                    malh12=(31, 31, 0.129, 'tolerant', 0.151, 0.138, 0.013, -0.038, 0.373, 0.410))
    c4 = result['C4']
    assert {d: (r['captures'], r['persons'], rounded(r['share']), r['rule'], rounded(r['method']), rounded(r['best']), *interval(r), rounded(r['width']))
            for d, r in c4.items()} == official
    assert (c4['IAC']['passed'], c4['malh12']['passed']) == (True, False)


def test_placement(result):
    c1 = result['C1']
    official = dict(INAOE=(122, 122, 1.18, 0.989, 0.961, 71, True), IAC=(75, 76, 1.18, 0.992, 0.939, 17, True),
                    malh12=(82, 88, 1.16, 0.990, 0.940, 22, False))
    assert {d: (r['captures_kept'], r['captures'], round(r['draws_per_centre'], 2), rounded(r['warming_kept_median']), rounded(r['warming_kept_p10']),
                r['lesions_at_fine_plane_edge'], r['passed']) for d, r in c1.items()} == official


def test_catch_by_amplitude(result):
    """Three rows of the official table: every detector's catch."""
    columns = ['literal', 'matched', 'offset', 'tolerant', 'anatomic', 'anatomic_literal', 'final', 'one_net', 'one_range', 'one_atlas', 'smoothed']
    official = {('INAOE', 3.0): [0.282, 0.345, 0.377, 0.739, 0.383, 0.346, 0.887, 0.875, 0.472, 0.541, 0.620],
                ('IAC', 2.0): [0.116, 0.098, 0.103, 0.023, 0.140, 0.135, 0.348, 0.230, 0.016, 0.071, 0.061],
                ('malh12', 4.0): [0.375, 0.375, 0.410, 0.873, 0.446, 0.484, 0.710, 0.907, 0.588, 0.600, 0.765]}
    curve = {(row['dataset'], row['amplitude']): [rounded(row['catch'][c]) for c in columns] for row in result['catch_by_amplitude']}
    assert {key: curve[key] for key in official} == official


@pytest.mark.parametrize('name', ['two_foot', 'one_foot'])
def test_net_scores(name):
    """The alarm's readout on every read of the fixed captures equals the run's stored scores, which were computed on
    cuda (here on the CPU): outputs within 0.01, and peaks equal except where a near-tie between neighbouring cells
    resolves differently on the two devices, on at most 3 of the 552 reads and by less than one cell's diagonal."""
    recipe = C.STOCK[name]
    feet = {(dataset, foot) for (dataset, _), numbers in FEET.items() for foot in numbers}
    mine = S.score(C.STOCK_TABLES, recipe, 'cpu', feet).set_index(KEY)
    stored = pd.read_csv(C.STOCK_TABLES / S.table_name(recipe)).set_index(KEY).loc[mine.index]
    assert len(mine) == 4 * 91 + 2 * 94
    for columns, tolerance in [(['toe', 'body', 'toe_foot', 'body_foot'], 0.01), (['toe_peak_cm', 'body_peak_cm'], 0.25)]:
        a, b = mine[columns].to_numpy(), stored[columns].to_numpy()
        assert (np.isfinite(a) == np.isfinite(b)).all()
        difference = np.abs(a - b)[np.isfinite(b)]
        assert difference.max() <= tolerance, columns
        if 'toe_peak_cm' in columns:
            assert (difference > 1e-4).sum() <= 3


def planted_foot():
    """A rectangular foot at 28 degC with one hot cell of 30 degC at (60, 24), and three lesion zones of 3 x 3 cells
    around it: 5 cm to its side, 1 cm below it without it, and centred on it."""
    mask = np.zeros(GRID, bool)
    mask[5:123, 5:43] = True
    temp = np.where(mask, 28.0, 0.0)
    temp[60, 24] = 30.0
    zones = {}
    for name, (row, col) in dict(far=(60, 34), near=(64, 24), on=(60, 24)).items():
        zones[name] = np.zeros(GRID, bool)
        zones[name][row - 1:row + 2, col - 1:col + 2] = True
    return temp, mask, zones


def test_peak_distance():
    """From a cell to the centroid of the zone's cells, in cm along each axis's own cell size."""
    _, _, zones = planted_foot()
    assert peak_distance((60, 24), zones['far'], CM) == pytest.approx(5.0)
    assert peak_distance((60, 24), zones['near'], CM) == pytest.approx(1.0)
    assert peak_distance((56, 21), zones['on'], CM) == pytest.approx(np.hypot(1.0, 1.5))


def test_one_foot_rules_peak_at_the_hot_cell():
    """In the zone each rule reads the plain foot; over the foot, the hot cell, 5 cm from a zone beside it."""
    temp, mask, zones = planted_foot()
    atlas = np.zeros(GRID), np.ones(GRID)
    far, on = (R.one_foot(temp, mask, atlas, zones[z], CM) for z in ('far', 'on'))
    assert (far['one_hottest'], far['one_hottest_foot'], far['one_range'], far['one_range_foot']) == (28.0, 30.0, 0.0, 2.0)
    assert far['one_atlas_foot'] == 2.0 and all(far[f'{r}_peak_cm'] == pytest.approx(5.0) for r in ('one_range', 'one_atlas', 'one_hottest'))
    assert (on['one_hottest'], on['one_hottest_peak_cm']) == (30.0, 0.0)


def test_two_foot_rules_peak_at_the_hot_cell():
    """Against a uniform other foot, the tolerant rule peaks at the hot cell; the anatomic rule at its warmest site."""
    temp, mask, zones = planted_foot()
    ref_temp = np.where(mask, 28.0, 0.0)
    out = R.readouts(temp, mask, ref_temp, mask, CM, zones['far'])
    offset = 2.0 / mask.sum()
    assert out['tolerant_foot'] == pytest.approx(2.0 - offset) and out['tolerant'] == pytest.approx(-offset)
    assert out['tolerant_peak_cm'] == pytest.approx(5.0)
    sites = dict(hallux=(20, 24), MTH1=(60, 24), heel=(100, 24))
    out = R.anatomic(temp, mask, ref_temp, mask, sites, zones['far'], CM)
    assert (out['anatomic'], out['anatomic_foot'], out['anatomic_peak_cm']) == (-np.inf, 2.0, pytest.approx(5.0))


def test_site_range_credit():
    """The range of the sites counts at the lesion only when its warmest site is in the zone or, with none in it, is
    the site nearest to it; over the foot it always counts, its peak at the warmest site."""
    _, mask, zones = planted_foot()
    temp = np.where(mask, 28.0, 0.0)
    sites = dict(hallux=(20, 24), MTH1=(60, 24), heel=(100, 24))
    temp[20, 24], temp[100, 24] = 31.0, 27.0
    beside_hallux = np.zeros(GRID, bool)
    beside_hallux[26:29, 23:26] = True
    assert R.site_range(temp, mask, sites, zones['on'], CM) == dict(one_itr=-np.inf, one_itr_foot=4.0, one_itr_peak_cm=pytest.approx(10.0))
    assert R.site_range(temp, mask, sites, beside_hallux, CM) == dict(one_itr=4.0, one_itr_foot=4.0, one_itr_peak_cm=pytest.approx(1.75))
    assert R.site_range(temp, mask, dict(MTH1=(60, 24)), zones['on'], CM)['one_itr_foot'] == -np.inf


def test_net_foot_peaks():
    """Each net output's largest value over the foot and its cell's distance to the lesion's centre, split at the toe rows."""
    _, mask, zones = planted_foot()
    output = np.zeros(GRID)
    output[10, 24], output[60, 30] = 5.0, 4.0
    out = S.foot_peaks(output, reading_region(mask), zones['on'], CM)
    assert out == dict(toe_foot=5.0, toe_peak_cm=pytest.approx(12.5), body_foot=4.0, body_peak_cm=pytest.approx(3.0))


def test_credit_of_a_planted_lesion():
    """At the lesion the hot cell beside the zone does not count; on the foot it does; located only within 2 cm."""
    temp, mask, zones = planted_foot()
    atlas = np.zeros(GRID), np.ones(GRID)
    lesions = pd.DataFrame([R.one_foot(temp, mask, atlas, zones[z], CM) for z in ('far', 'near', 'on')])
    thresholds = {'one_hottest': 29.0}
    assert {credit: C.credited(lesions, thresholds, credit).tolist() for credit in C.CREDITS} == \
        {'at the lesion': [False, False, True], 'on the foot': [True, True, True], 'located': [False, True, True]}


def test_net_peak_is_the_output_furthest_over_its_threshold():
    """A two-output net's peak is that of the output with the larger margin over its own threshold, not the larger value."""
    lesions = pd.DataFrame(dict(net_toe=[5.0, 5.0], net_body=[4.0, 4.0], net_toe_foot=[6.0, 6.3], net_body_foot=[5.6, 5.3],
                                net_toe_peak_cm=[0.5, 0.5], net_body_peak_cm=[3.0, 3.0]))
    thresholds = {'net_toe': 5.8, 'net_body': 5.1}
    assert C.peak_cm(lesions, thresholds).tolist() == [3.0, 0.5]
    assert C.credited(lesions, thresholds, 'located').tolist() == [False, True]
    assert C.credited(lesions, thresholds, 'at the lesion').tolist() == [False, False]
