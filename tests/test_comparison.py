"""The comparison stage against the official lesion v3 run (lab/final_check.py, 2026-11-11 14:53, N179): the rule
statistics read from the cached cells equal lesion_v3's stored columns (its build's rows.csv, anatomic.csv and
one_atlas.csv), the nets' readouts equal its stored net scores, and the criteria print the official numbers with the
same seeds. The rule table and the criteria read lesion_v3's rules.csv, written by
    OMP_NUM_THREADS=1 PYTHONPATH=. nice uv run python -m comparison.rules --tables <lesion_v3>
"""
import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from comparison import criteria as C
from comparison import rules as R
from data.external import iac_capture, malh12_capture
from detection.detector import RUNS

TABLES = C.TABLES
CACHE = TABLES / 'cache'
FEET = {('INAOE', 'DM004_M'): [96, 97], ('INAOE', 'DM076_M'): [240, 241], ('IAC', 'ADM001_T0'): [0], ('malh12', 'IR000062'): [44]}
KEY = ['dataset', 'foot', 'cache_row']
ATOL = 1e-4     # the cache holds float32 cells; lesion_v3's build read the float64 ones


@pytest.fixture(scope='module')
def stored():
    """lesion_v3's rule statistics of every read."""
    rows = pd.read_csv(TABLES / 'rows.csv', keep_default_na=False, low_memory=False)
    rows = rows[rows.read.isin(['free', 'lesion']) & (rows.cache_row != '')].astype({'cache_row': int, 'foot': int})
    for path in ['anatomic.csv', 'one_atlas.csv']:
        rows = rows.merge(pd.read_csv(TABLES / path), on=KEY)
    rows[R.STATISTICS] = rows[R.STATISTICS].apply(pd.to_numeric)
    return rows


def largest_difference(mine, theirs):
    """{statistic: largest |difference|} where both are finite, after checking they are finite on the same reads."""
    mine, theirs = mine[R.STATISTICS].to_numpy(float), theirs[R.STATISTICS].to_numpy(float)
    assert (np.isfinite(mine) == np.isfinite(theirs)).all()
    assert np.array_equal(mine[~np.isfinite(mine)], theirs[~np.isfinite(theirs)], equal_nan=True)
    finite = np.isfinite(theirs)
    return {k: np.abs(mine - theirs)[:, j][finite[:, j]].max(initial=0) for j, k in enumerate(R.STATISTICS)}


@pytest.mark.parametrize('dataset, name', list(FEET))
def test_rules_from_cells(dataset, name, stored):
    """Every rule statistic of every read of the capture, lesion-free and lesion, from the cached cells."""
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
    mine = pd.concat(mine).set_index(KEY).loc[reads.index]
    assert set(reads.read) == {'free', 'lesion'}
    worst = largest_difference(mine, reads)
    assert all(w <= ATOL for w in worst.values()), worst


def test_rule_table(stored):
    """rules.csv, the stage's full run on lesion_v3, against the stored statistics of every read."""
    table = pd.read_csv(TABLES / 'rules.csv').set_index(KEY)
    theirs = stored.set_index(KEY)
    assert table.index.sort_values().equals(theirs.index.sort_values())
    worst = largest_difference(table.loc[theirs.index], theirs)
    assert all(w <= ATOL for w in worst.values()), worst


@pytest.fixture(scope='module')
def result():
    return C.criteria(TABLES)


def rounded(value):
    return round(value, 3)


def interval(r):
    return tuple(rounded(r[k]) for k in ('gap', 'low', 'high'))


def test_thresholds(result):
    t = result['C5']['thresholds']
    assert (rounded(t['six_site_matched']), rounded(t['final_toe']), rounded(t['final_body'])) == (1.962, 6.764, 5.057)


def test_in_source(result):
    s = result['in_source']
    assert (s['lesions'], s['feet'], s['subjects']) == (4392, 244, 122)
    assert {d: rounded(v) for d, v in s['catch'].items()} == dict(literal=0.135, matched=0.177, offset=0.198, tolerant=0.25, anatomic=0.182,
                                                                   anatomic_literal=0.18, final=0.56, smoothed=0.225)
    assert rounded(s['lesion_free_alarm']['literal']) == 0.295 and rounded(s['lesion_free_alarm']['anatomic_literal']) == 0.311
    assert s['C2']['rule'] == 'tolerant' and interval(s['C2']) == (0.310, 0.180, 0.392)
    assert s['C2 rule zones']['lesions'] == 2928 and interval(s['C2 rule zones']) == (0.323, 0.189, 0.385)


def test_zones(result):
    official = dict(hallux=('offset', -0.025, -0.109, 0.082), MTH1=('anatomic', 0.301, 0.158, 0.385), MTH3_4=('tolerant', 0.428, 0.232, 0.506),
                    MTH5=('anatomic', 0.344, 0.193, 0.408), midfoot_lateral=('offset', 0.436, 0.295, 0.541), heel=('tolerant', 0.316, 0.186, 0.412),
                    toes2_5=('tolerant', 0.002, -0.123, 0.094), midfoot_central=('tolerant', 0.482, 0.320, 0.582), MTH2=('tolerant', 0.363, 0.209, 0.484))
    c3 = result['in_source']['C3']
    assert {z: (c3[z]['rule'], *interval(c3[z])) for z in official} == official


def test_departure(result):
    c8 = result['in_source']['C8']
    assert interval(c8['far']) == (0.264, 0.146, 0.352) and rounded(c8['near']['gap']) == 0.333
    assert (rounded(c8['far']['method']), rounded(c8['far']['best'])) == (0.520, 0.255)
    far = c8['far_lesions']
    assert (round(far['median_diameter_cm'], 2), round(far['median_aspect'], 2), round(far['share_with_lobes'], 2)) == (2.25, 1.72, 0.72)


def test_carried_over(result):
    official = {'IAC consensus': (75, 0.173, 0.107, 0.067), 'IAC given': (75, 0.213, 0.120, 0.040),
                'malh12 consensus': (82, 0.183, 0.171, 0.159), 'malh12 given': (82, 0.293, 0.159, 0.146)}
    sites = result['C5']['sites']
    assert {s: (r['captures'], *(rounded(r['alarm'][d]) for d in ('final', 'matched', 'literal'))) for s, r in sites.items()} == official
    # transfer: means at 5 / 10 / 20 lesion-free captures, and the 5-95 % range at 10
    means = {'IAC consensus': dict(final=(0.264, 0.248, 0.247), matched=(0.303, 0.288, 0.304), anatomic=(0.170, 0.156, 0.156)),
             'IAC given': dict(final=(0.315, 0.307, 0.314), matched=(0.287, 0.264, 0.266), anatomic=(0.199, 0.179, 0.173)),
             'malh12 consensus': dict(final=(0.270, 0.275, 0.278), matched=(0.330, 0.313, 0.306), anatomic=(0.198, 0.186, 0.180)),
             'malh12 given': dict(final=(0.343, 0.339, 0.351), matched=(0.327, 0.316, 0.327), anatomic=(0.194, 0.186, 0.181))}
    assert {s: {d: tuple(rounded(r['transfer'][d][n]['mean']) for n in ('5', '10', '20')) for d in C.TRANSFER} for s, r in sites.items()} == means
    t = sites['IAC consensus']['transfer']
    assert [(rounded(t[d]['10']['p5']), rounded(t[d]['10']['p95'])) for d in C.TRANSFER] == [(0.154, 0.338), (0.092, 0.462), (0.015, 0.308)]
    assert rounded(sites['malh12 consensus']['alarm']['anatomic']) == 0.122


def test_carried_over_excess(result):
    """The final alarm's carried-over excess over the matched rule, resampled by person (malh12 by capture)."""
    official = {'IAC consensus': (19, 0.067, -0.014, 0.160), 'IAC given': (19, 0.093, -0.053, 0.253),
                'malh12 consensus': (82, 0.012, -0.098, 0.122), 'malh12 given': (82, 0.134, 0.024, 0.244)}
    sites = result['C5']['sites']
    assert {s: (r['persons'], *(rounded(r['excess'][k]) for k in ('final_minus_matched', 'low', 'high'))) for s, r in sites.items()} == official


def test_ulcer_sites_and_rises(result):
    """The +2 degC lead weighted by incident ulcer site (Ledoux 2013), at the toe output's frozen and doubled budget, and
    the peak rises at which the final alarm and the strongest rule find 0.5 and 0.9 of the lesions."""
    s = result['in_source']['ulcer sites']
    assert s['rule'] == 'tolerant' and (rounded(s['method']), rounded(s['best'])) == (0.475, 0.294) and interval(s) == (0.181, 0.081, 0.253)
    budget = result['toe_budget']
    assert budget['toe_share'][-1] == 0.24 and interval(budget['ulcer_gap'][-1]) == (0.244, 0.071, 0.325)
    assert {d: (round(r['0.5'], 2), round(r['0.9'], 2)) for d, r in result['rises'].items() if d in ('final', 'tolerant')} == \
        dict(tolerant=(2.56, 3.89), final=(1.88, 3.20))


def test_share_dependence(result):
    """The +2 degC lead against the rules set at the share, at IAC's own share (0.067), malh12's (0.16) and the frozen one."""
    lead = {round(float(k), 3): interval(v['all']) for k, v in result['share_dependence'].items()}
    assert (lead[0.067], lead[0.16], lead[0.32]) == ((0.073, -0.005, 0.201), (0.257, 0.133, 0.342), (0.310, 0.175, 0.391))


def test_one_foot(result):
    c6 = result['C6']
    assert c6['catch']['rule'] == 'one_atlas' and (rounded(c6['catch']['method']), rounded(c6['catch']['best'])) == (0.550, 0.268)
    assert interval(c6['catch']) == (0.283, 0.166, 0.350)
    assert {s: rounded(a['alarm']) for s, a in c6['alarm'].items()} == {'IAC consensus': 0.253, 'IAC given': 0.307, 'malh12 consensus': 0.512,
                                                                        'malh12 given': 0.671}
    assert not c6['passed']


def test_own_threshold(result):
    official = dict(IAC=(75, 19, 0.067, 'anatomic', 0.228, 0.157, 0.071, -0.104, 0.224, 0.327),
                    malh12=(82, 82, 0.159, 'anatomic', 0.455, 0.135, 0.320, -0.087, 0.409, 0.496))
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
    official = {('INAOE', 3.0): [0.294, 0.344, 0.386, 0.699, 0.360, 0.358, 0.882, 0.861, 0.460, 0.556, 0.616],
                ('IAC', 2.0): [0.124, 0.124, 0.122, 0.007, 0.157, 0.150, 0.228, 0.353, 0.021, 0.076, 0.017],
                ('malh12', 4.0): [0.376, 0.375, 0.453, 0.875, 0.514, 0.481, 0.951, 0.900, 0.549, 0.465, 0.790]}
    curve = {(row['dataset'], row['amplitude']): [rounded(row['catch'][c]) for c in columns] for row in result['catch_by_amplitude']}
    assert {key: curve[key] for key in official} == official


@pytest.mark.parametrize('name', ['two_foot', 'one_foot'])
def test_net_scores(name):
    """The alarm's readout on every read of the fixed captures equals lesion_v3's stored scores, which were computed
    on cuda (here on the CPU)."""
    recipe = C.CONFIG[name]
    feet = {(dataset, foot) for (dataset, _), numbers in FEET.items() for foot in numbers}
    mine = S.score(TABLES, recipe, 'cpu', feet).set_index(['dataset', 'foot', 'cache_row'])
    stored = pd.read_csv(TABLES / S.table_name(recipe)).set_index(['dataset', 'foot', 'cache_row']).loc[mine.index]
    mine, stored = mine[['toe', 'body']].to_numpy(), stored[['toe', 'body']].to_numpy()
    assert len(mine) == 4 * 91 + 2 * 94 and (np.isfinite(mine) == np.isfinite(stored)).all()
    finite = np.isfinite(stored)
    assert np.abs(mine - stored)[finite].max() <= 0.01
