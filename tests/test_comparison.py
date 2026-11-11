"""The comparison stage against its official run on the layer's reading region (2026-11-11, N194) and against the
lab path it came from. The rule statistics read from the cached cells equal the run's rules.csv; read over the region
the lab path used (every valid cell 2 inside the edge), they equal lesion_v3's stored columns (lab/final_check.py,
N179: its build's rows.csv, anatomic.csv and one_atlas.csv). The nets' readouts equal the run's stored scores, and the
criteria print the official numbers with the same seeds. The tables are written by
    OMP_NUM_THREADS=1 PYTHONPATH=. nice uv run python -m comparison.rules --tables <dir>
    PYTHONPATH=. uv run python -m alarm.score --recipe two_foot|one_foot --tables <dir>
"""
import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from comparison import criteria as C
from comparison import rules as R
from data.external import iac_capture, malh12_capture
from detection.alarms import EROSION_PX
from detection.detector import RUNS
from scipy import ndimage

TABLES = C.TABLES
LESION_V3 = TABLES.parent / 'lesion_v3'
CACHE = TABLES / 'cache'
FEET = {('INAOE', 'DM004_M'): [96, 97], ('INAOE', 'DM076_M'): [240, 241], ('IAC', 'ADM001_T0'): [0], ('malh12', 'IR000062'): [44]}
KEY = ['dataset', 'foot', 'cache_row']
ATOL = 1e-4     # the cache holds float32 cells; lesion_v3's build read the float64 ones


def reads_table():
    rows = pd.read_csv(TABLES / 'rows.csv', keep_default_na=False, low_memory=False)
    return rows[rows.read.isin(['free', 'lesion']) & (rows.cache_row != '')].astype({'cache_row': int, 'foot': int})


@pytest.fixture(scope='module')
def stored():
    """The official run's rule statistics of every read."""
    return reads_table().drop(columns=R.STATISTICS, errors='ignore').merge(pd.read_csv(TABLES / 'rules.csv'), on=KEY)


@pytest.fixture(scope='module')
def lab_stored():
    """lesion_v3's rule statistics of every read, over the lab path's region."""
    rows = reads_table()
    for path in ['anatomic.csv', 'one_atlas.csv']:
        rows = rows.merge(pd.read_csv(LESION_V3 / path), on=KEY)
    rows[R.STATISTICS] = rows[R.STATISTICS].apply(pd.to_numeric)
    return rows


def largest_difference(mine, theirs):
    """{statistic: largest |difference|} where both are finite, after checking they are finite on the same reads."""
    mine, theirs = mine[R.STATISTICS].to_numpy(float), theirs[R.STATISTICS].to_numpy(float)
    assert (np.isfinite(mine) == np.isfinite(theirs)).all()
    assert np.array_equal(mine[~np.isfinite(mine)], theirs[~np.isfinite(theirs)], equal_nan=True)
    finite = np.isfinite(theirs)
    return {k: np.abs(mine - theirs)[:, j][finite[:, j]].max(initial=0) for j, k in enumerate(R.STATISTICS)}


def capture_statistics(dataset, name, stored):
    """Every rule statistic of every read of the capture, lesion-free and lesion, from the cached cells, beside the
    stored rows."""
    folds = np.load(RUNS / 'null_maps.npz')['fold']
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
    worst = largest_difference(*capture_statistics(dataset, name, stored))
    assert all(w <= ATOL for w in worst.values()), worst


@pytest.mark.parametrize('dataset, name', list(FEET))
def test_rules_on_the_lab_region_equal_lesion_v3(dataset, name, lab_stored, monkeypatch):
    monkeypatch.setattr(R, 'reading_region', lambda valid: ndimage.binary_erosion(valid, iterations=EROSION_PX))
    worst = largest_difference(*capture_statistics(dataset, name, lab_stored))
    assert all(w <= ATOL for w in worst.values()), worst


def test_rules_and_nets_read_the_same_cells():
    """A lesion with no cell of the reading region in its zone is unreadable to the every-cell rules and to the nets
    alike, two-foot and one-foot, and no other lesion is."""
    t = C.tables(TABLES)
    lesions = t[t.amplitude.notna()]
    unread = lambda columns: np.isneginf(lesions[columns]).all(axis=1)
    assert (unread(['tolerant']) == unread(['net_toe', 'net_body'])).all()
    assert (unread(['one_range']) == unread(['one_toe', 'one_body'])).all()
    assert unread(['tolerant']).sum() > 0


@pytest.fixture(scope='module')
def result():
    return C.criteria(TABLES)


def rounded(value):
    return round(value, 3)


def interval(r):
    return tuple(rounded(r[k]) for k in ('gap', 'low', 'high'))


def test_thresholds(result):
    t = result['C5']['thresholds']
    assert (rounded(t['six_site_matched']), rounded(t['final_toe']), rounded(t['final_body'])) == (1.892, 5.467, 5.079)


def test_in_source(result):
    s = result['in_source']
    assert (s['lesions'], s['feet'], s['subjects']) == (4392, 244, 122)
    assert {d: rounded(v) for d, v in s['catch'].items()} == dict(literal=0.128, matched=0.182, offset=0.197, tolerant=0.322, anatomic=0.199,
                                                                   anatomic_literal=0.172, final=0.572, smoothed=0.233)
    assert rounded(s['lesion_free_alarm']['literal']) == 0.279 and rounded(s['lesion_free_alarm']['anatomic_literal']) == 0.279
    assert s['C2']['rule'] == 'tolerant' and interval(s['C2']) == (0.250, 0.098, 0.359)
    assert s['C2 rule zones']['lesions'] == 2928 and interval(s['C2 rule zones']) == (0.260, 0.101, 0.355)


def test_zones(result):
    official = dict(hallux=('tolerant', 0.055, -0.033, 0.234), MTH1=('tolerant', 0.248, 0.059, 0.336), MTH3_4=('tolerant', 0.344, 0.111, 0.434),
                    MTH5=('tolerant', 0.275, 0.105, 0.367), midfoot_lateral=('tolerant', 0.393, 0.156, 0.482), heel=('tolerant', 0.242, 0.059, 0.342),
                    toes2_5=('tolerant', 0.041, -0.047, 0.191), midfoot_central=('tolerant', 0.375, 0.154, 0.504), MTH2=('tolerant', 0.279, 0.084, 0.416))
    c3 = result['in_source']['C3']
    assert {z: (c3[z]['rule'], *interval(c3[z])) for z in official} == official


def test_departure(result):
    c8 = result['in_source']['C8']
    assert interval(c8['far']) == (0.205, 0.073, 0.311) and rounded(c8['near']['gap']) == 0.279
    assert (rounded(c8['far']['method']), rounded(c8['far']['best'])) == (0.520, 0.315)
    far = c8['far_lesions']
    assert (round(far['median_diameter_cm'], 2), round(far['median_aspect'], 2), round(far['share_with_lobes'], 2)) == (2.25, 1.72, 0.72)


def test_carried_over(result):
    official = {'IAC consensus': (75, 0.120, 0.120, 0.053), 'IAC given': (75, 0.133, 0.147, 0.040),
                'malh12 consensus': (82, 0.146, 0.146, 0.146), 'malh12 given': (82, 0.183, 0.146, 0.146)}
    sites = result['C5']['sites']
    assert {s: (r['captures'], *(rounded(r['alarm'][d]) for d in ('final', 'matched', 'literal'))) for s, r in sites.items()} == official
    # transfer: means at 5 / 10 / 20 lesion-free captures, and the 5-95 % range at 10
    means = {'IAC consensus': dict(final=(0.207, 0.197, 0.194), matched=(0.321, 0.316, 0.334), anatomic=(0.182, 0.168, 0.168)),
             'IAC given': dict(final=(0.197, 0.186, 0.184), matched=(0.317, 0.301, 0.310), anatomic=(0.229, 0.208, 0.191)),
             'malh12 consensus': dict(final=(0.246, 0.247, 0.249), matched=(0.319, 0.299, 0.288), anatomic=(0.209, 0.196, 0.185)),
             'malh12 given': dict(final=(0.253, 0.249, 0.252), matched=(0.331, 0.313, 0.313), anatomic=(0.195, 0.185, 0.178))}
    assert {s: {d: tuple(rounded(r['transfer'][d][n]['mean']) for n in ('5', '10', '20')) for d in C.TRANSFER} for s, r in sites.items()} == means
    t = sites['IAC consensus']['transfer']
    assert [(rounded(t[d]['10']['p5']), rounded(t[d]['10']['p95'])) for d in C.TRANSFER] == [(0.092, 0.308), (0.092, 0.508), (0.046, 0.308)]
    assert rounded(sites['malh12 consensus']['alarm']['anatomic']) == 0.146


def test_carried_over_excess(result):
    """The final alarm's carried-over excess over the matched rule, resampled by person (malh12 by capture)."""
    official = {'IAC consensus': (19, 0.000, -0.133, 0.110), 'IAC given': (19, -0.013, -0.132, 0.095),
                'malh12 consensus': (82, 0.000, -0.098, 0.098), 'malh12 given': (82, 0.037, -0.061, 0.134)}
    sites = result['C5']['sites']
    assert {s: (r['persons'], *(rounded(r['excess'][k]) for k in ('final_minus_matched', 'low', 'high'))) for s, r in sites.items()} == official


def test_ulcer_sites_and_rises(result):
    """The +2 degC lead weighted by incident ulcer site (Ledoux 2013), at the toe output's share of 0.24, and
    the peak rises at which the final alarm and the strongest rule find 0.5 and 0.9 of the lesions."""
    s = result['in_source']['ulcer sites']
    assert s['rule'] == 'tolerant' and (rounded(s['method']), rounded(s['best'])) == (0.519, 0.359) and interval(s) == (0.160, 0.053, 0.277)
    budget = result['toe_budget']
    assert budget['toe_share'][-2] == 0.24 and interval(budget['ulcer_gap'][-2]) == (0.194, 0.051, 0.291)
    assert {d: (round(r['0.5'], 2), round(r['0.9'], 2)) for d, r in result['rises'].items() if d in ('final', 'tolerant')} == \
        dict(tolerant=(2.43, 3.87), final=(1.86, 3.25))


def test_share_dependence(result):
    """The +2 degC lead against the rules set at the share, at IAC's own share (0.067), malh12's (0.16) and the frozen one."""
    lead = {round(float(k), 3): interval(v['all']) for k, v in result['share_dependence'].items()}
    assert (lead[0.067], lead[0.16], lead[0.32]) == ((0.067, -0.007, 0.210), (0.188, 0.065, 0.296), (0.250, 0.093, 0.358))


def test_one_foot(result):
    c6 = result['C6']
    assert c6['catch']['rule'] == 'one_atlas' and (rounded(c6['catch']['method']), rounded(c6['catch']['best'])) == (0.564, 0.256)
    assert interval(c6['catch']) == (0.308, 0.186, 0.365)
    assert {s: rounded(a['alarm']) for s, a in c6['alarm'].items()} == {'IAC consensus': 0.187, 'IAC given': 0.107, 'malh12 consensus': 0.488,
                                                                        'malh12 given': 0.537}
    assert not c6['passed']


def test_own_threshold(result):
    official = dict(IAC=(75, 19, 0.053, 'anatomic', 0.270, 0.140, 0.130, 0.067, 0.418, 0.351),
                    malh12=(82, 82, 0.146, 'offset', 0.409, 0.154, 0.255, -0.109, 0.404, 0.513))
    c4 = result['C4']
    assert {d: (r['captures'], r['persons'], rounded(r['share']), r['rule'], rounded(r['method']), rounded(r['best']), *interval(r), rounded(r['width']))
            for d, r in c4.items()} == official
    assert (c4['IAC']['passed'], c4['malh12']['passed']) == (False, True)


def test_placement(result):
    c1 = result['C1']
    official = dict(INAOE=(122, 122, 1.18, 0.989, 0.961, 71, True), IAC=(75, 76, 1.18, 0.992, 0.939, 17, True),
                    malh12=(82, 88, 1.16, 0.990, 0.940, 22, False))
    assert {d: (r['captures_kept'], r['captures'], round(r['draws_per_centre'], 2), rounded(r['warming_kept_median']), rounded(r['warming_kept_p10']),
                r['lesions_at_fine_plane_edge'], r['passed']) for d, r in c1.items()} == official


def test_catch_by_amplitude(result):
    """Three rows of the official table: every detector's catch."""
    columns = ['literal', 'matched', 'offset', 'tolerant', 'anatomic', 'anatomic_literal', 'final', 'one_net', 'one_range', 'one_atlas', 'smoothed']
    official = {('INAOE', 3.0): [0.282, 0.345, 0.377, 0.739, 0.383, 0.346, 0.880, 0.866, 0.472, 0.541, 0.620],
                ('IAC', 2.0): [0.116, 0.098, 0.103, 0.023, 0.140, 0.135, 0.270, 0.319, 0.016, 0.071, 0.061],
                ('malh12', 4.0): [0.354, 0.353, 0.450, 0.879, 0.478, 0.455, 0.942, 0.900, 0.561, 0.533, 0.851]}
    curve = {(row['dataset'], row['amplitude']): [rounded(row['catch'][c]) for c in columns] for row in result['catch_by_amplitude']}
    assert {key: curve[key] for key in official} == official


@pytest.mark.parametrize('name', ['two_foot', 'one_foot'])
def test_net_scores(name):
    """The alarm's readout on every read of the fixed captures equals the run's stored scores, which were computed
    on cuda (here on the CPU)."""
    recipe = C.CONFIG[name]
    feet = {(dataset, foot) for (dataset, _), numbers in FEET.items() for foot in numbers}
    mine = S.score(TABLES, recipe, 'cpu', feet).set_index(['dataset', 'foot', 'cache_row'])
    stored = pd.read_csv(TABLES / S.table_name(recipe)).set_index(['dataset', 'foot', 'cache_row']).loc[mine.index]
    mine, stored = mine[['toe', 'body']].to_numpy(), stored[['toe', 'body']].to_numpy()
    assert len(mine) == 4 * 91 + 2 * 94 and (np.isfinite(mine) == np.isfinite(stored)).all()
    finite = np.isfinite(stored)
    assert np.abs(mine - stored)[finite].max() <= 0.01
