"""The real-lesion scorer's reader test, as records/real_lesion_protocol.json addenda 10(j) and 11(g) set it, run before
any real lesion is read. On INAOE's planted lesions at +2 degC, with comparison.criteria's draw, the scorer reproduces
the stored located leads of both primaries exactly, and the stored rival rows of N263 and N264; with addendum 10(f)'s
draw on the stored split into a marked and an unmarked half, every draw is finite, the point value is
comparison.criteria's readout on the same split, and the draws are the registered order written out apart. The
literal six-site rule on the registered grid alarms on 39 of INAOE's 122 subjects, the 0.3197 every share was set to. A mark's cells are those a warm mark heats on a real foot. An
image is read as IAC-TecMed's lesion-free captures were: the stored 15-net scores within 1e-4 on cuda, 0.01 elsewhere.
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from alarm import score as S
from comparison import criteria as C
from comparison import real_lesions as R
from data.inaoe import GRID, INAOE_FEET, MM_PER_CSV_PIXEL, load, load_foot
from layer.atlas import cell_points
from layer.cells import INAOE_FIT_PIXEL_MM, cell_temperatures, trimmed_outline
from lesions.placement import peak_distance

PIN = S.RUNS / 'protocol_addendum_14_pin'
EXPLORE = S.RUNS / 'explore_2026-11-29'
FOCAL = R.planted_focal()
KEY = ['dataset', 'foot', 'cache_row']
GAP = ['method', 'best', 'gap', 'low', 'high']


@pytest.fixture(scope='module')
def table():
    return C.tables(C.TABLES)


@pytest.fixture(scope='module')
def planted(table):
    """INAOE's lesion-free subjects and +2 degC planted lesions, every unit an image with both feet."""
    return C.free_units(table, 'INAOE').assign(kind='two'), C.lesion_reads(table, 'INAOE').assign(kind='two')


@pytest.fixture(scope='module')
def split(planted):
    """The stored split of 10(j): INAOE's sorted subjects permuted with the protocol's seed, the first 61 marked."""
    return json.loads((PIN / 'reader_split.json').read_text())


@pytest.mark.parametrize('name, stored', [('first', FOCAL['two_foot_rules_located']['all']), ('second', FOCAL['gap']['located']['all'])])
def test_planted_located_leads(planted, name, stored):
    free, lesions = planted
    mine = R.located_gap(free, lesions, {'two': R.fixed_share(C.SHARE)}, R.NET[name], R.RULES[name], R.all_marks(lesions), draw='joint')['all']
    assert {k: mine[k] for k in [*GAP, 'rule']} == {k: stored[k] for k in [*GAP, 'rule']}


@pytest.mark.parametrize('folder, rivals', [('kernel_located_N263', {'one_w10_f1': 'Kone_chosen', 'two_plain_w5_f1': 'Ktwo_chosen'}),
                                            ('centre_surround_located_N264', {r: r for r in ['dog_lr', 'null_lr', 'null_dog_lr', 'dog_own', 'null_dog_own']})])
def test_rival_rows(table, folder, rivals):
    """Each rival minus the net it shadows, as N263 and N264 stored it with the rival registered in comparison.criteria."""
    scores = pd.read_csv(EXPLORE / folder / 'located_scores.csv')
    stored = pd.read_csv(EXPLORE / folder / 'comparisons.csv', float_precision='round_trip').set_index(['detector', 'against'])
    inaoe = table[table.dataset == 'INAOE'].merge(scores, on=KEY, how='left')
    columns = [*C.DETECTOR_COLUMNS, *[f'{r}_{part}' for r in rivals for part in ['toe', 'body']]]
    free = inaoe[inaoe.read == 'free'].groupby('unit').agg({**{c: 'max' for c in columns}, 'person': 'first'}).reset_index().assign(kind='two')
    lesions = C.lesion_reads(inaoe, 'INAOE').assign(kind='two')
    for rival, row in rivals.items():
        net = R.RIVAL_NET[rival]
        mine = R.located_gap(free, lesions, {'two': R.fixed_share(C.SHARE)}, rival, [net], R.all_marks(lesions), draw='joint')['all']
        expected = stored.loc[(row, net)]
        assert [mine[k] for k in GAP] == [expected[k] for k in GAP], rival


def test_stored_split(planted, split):
    free, _ = planted
    order = np.random.default_rng(C.SEED).permutation(np.sort(free.person.unique()))
    assert split['marked'] == sorted(order[:61].tolist()) and split['unmarked'] == sorted(order[61:].tolist())


@pytest.mark.parametrize('name', ['first', 'second'])
def test_split_halves_draw(planted, split, name):
    free, lesions = planted
    unmarked = free[free.person.isin(split['unmarked'])].reset_index(drop=True)
    marked = lesions[lesions.person.isin(split['marked'])].reset_index(drop=True)
    assert unmarked.person.nunique() == 61 and marked.person.nunique() == 61
    net, rules = R.NET[name], R.RULES[name]
    mine = R.located_gap(unmarked, marked, {'two': R.fixed_share(C.SHARE)}, net, rules, R.all_marks(marked))['all']
    assert len(mine['draws']) == C.DRAWS and np.isfinite(mine['draws']).all()
    catch = {d: caught.mean() for d, (_, caught) in C.alarms(unmarked, marked, C.SHARE, [net, *rules], credit='located').items()}
    assert (mine['method'], mine['best']) == (catch[net], max(catch[r] for r in rules))


def test_separate_draw_order(planted, split):
    """10(f)'s draw written out apart, on the split with 30 persons of each half made one-foot readings and 5 more
    lesion-free persons given a one-foot reading beside their image: on each draw the marked persons, then the
    lesion-free persons of each kind in share_of's order, a person with both kinds among the one-foot readings; each
    kind's thresholds refit on its drawn units by comparison.criteria.alarms; each mark weighted by its person's draws."""
    free, lesions = planted
    unmarked = free[free.person.isin(split['unmarked'])].reset_index(drop=True)
    unmarked['kind'] = np.where(unmarked.person.isin(split['unmarked'][:30]), 'one', 'two')
    both = unmarked[unmarked.person.isin(split['unmarked'][30:35])].assign(kind='one')
    unmarked = pd.concat([unmarked, both], ignore_index=True)
    marked = lesions[lesions.person.isin(split['marked'])].reset_index(drop=True)
    marked['kind'] = np.where(marked.person.isin(split['marked'][:30]), 'one', 'two')
    share_of = {'two': R.fixed_share(C.SHARE), 'one': R.fixed_share(R.ONE_FOOT_SHARE)}
    net, rules = R.NET['second'], R.RULES['second']
    mine = R.located_gap(unmarked, marked, share_of, net, rules, R.all_marks(marked), draws=20)['all']['draws']

    with_one = set(unmarked.person[unmarked.kind == 'one'])
    strata = {'two': [p for p in pd.unique(unmarked.person) if p not in with_one], 'one': [p for p in pd.unique(unmarked.person) if p in with_one]}
    rng = np.random.default_rng(C.SEED)
    expected = []
    for _ in range(20):
        persons = rng.choice(marked.person.unique(), marked.person.nunique())
        weights = marked.person.map(pd.Series(persons).value_counts()).fillna(0).to_numpy()
        drawn = [rng.choice(strata[kind], len(strata[kind])) for kind in share_of]
        units = pd.concat([unmarked[unmarked.person == p] for persons_of_kind in drawn for p in persons_of_kind])
        caught = {d: np.zeros(len(marked), bool) for d in [net, *rules]}
        for kind, share in share_of.items():
            kind_units = units[units.kind == kind]
            on = (marked.kind == kind).to_numpy()
            for d, (_, hit) in C.alarms(kind_units, marked[on], share(kind_units), [net, *rules], credit='located').items():
                caught[d][on] = hit
        catch = {d: (caught[d] * weights).sum() / weights.sum() for d in caught}
        expected.append(catch[net] - max(catch[r] for r in rules))
    assert mine.tolist() == expected


def test_literal_rule_on_the_registered_grid():
    pairs, _ = load()
    statistic = pd.Series([R.literal_site_difference(t, rt, m, rm) for t, rt, m, rm in zip(pairs['temp'], pairs['ref_temp'], pairs['mask'], pairs['ref_mask'])],
                          index=pairs['subject'])
    subjects = statistic[statistic.index.str.startswith('DM')].groupby(level=0).max()
    assert len(subjects) == 122 and (subjects >= C.RULE_DEGC).sum() == 39


@pytest.mark.parametrize('side', ['L', 'R'])
def test_mark_cells_are_the_cells_it_heats(side):
    """A 1 cm disc 2 degC warmer on a real INAOE foot, the right foot mirrored to left-foot geometry with its mark: the
    centroid of mark_zone's cells lies within 2 mm of the centroid of the cells whose warming reaches half its cell
    peak, the planted lesions' zone rule (lesions/build.py)."""
    temp, _ = load_foot(next(INAOE_FEET.glob('*/DM004_M')), 'DM004_M', side)
    mask = temp > 0
    outline = trimmed_outline(temp, mask, MM_PER_CSV_PIXEL)
    cells = cell_points(outline, INAOE_FIT_PIXEL_MM)
    before, valid, cm = cell_temperatures(temp, outline, MM_PER_CSV_PIXEL, cells)
    rows, cols = np.indices(temp.shape)
    for cell in [(12, 14), (40, 10), (60, 34), (110, 24)]:
        centre = cells[0][cell[0] * GRID[1] + cell[1]]
        mark = mask & (np.hypot(rows - centre[0], cols - centre[1]) * MM_PER_CSV_PIXEL <= 5.0)
        after, still_valid, _ = cell_temperatures(np.where(mark, temp + 2, temp), outline, MM_PER_CSV_PIXEL, cells)
        # the warmer image moves the layer's reliability gate, so some cells change validity; only cells valid in
        # both reads carry a warming
        warming = np.where(valid & still_valid, after - before, 0.0)
        heated = np.argwhere(warming >= 0.5 * warming.max()).mean(0)
        assert peak_distance(heated, R.mark_zone(mark, cells), cm) < 0.2, cell


@pytest.mark.parametrize('pixel, cell', [((10 + 4 * 70 + 3, 10 + 6 * 21 + 5), [70, 21]),
                                         ((7, 10 + 6 * 21 + 5), [0, 21]),
                                         ((10 + 4 * GRID[0] + 2, 10 + 6 * 21 + 5), [GRID[0] - 1, 21])])
def test_mark_covering_no_cell_centre(pixel, cell):
    """A one-pixel mark between cell centres takes the cell that holds it, on cells 4 pixels tall and 6 wide; one
    beyond the grid's first or last row takes the edge cell in its column."""
    basis = np.diag([4.0 * GRID[0], 6.0 * GRID[1]])
    u, v = np.meshgrid((np.arange(GRID[0]) + 0.5) / GRID[0], (np.arange(GRID[1]) + 0.5) / GRID[1], indexing='ij')
    cells = (np.array([10.0, 10.0]) + np.stack([u.ravel(), v.ravel()], 1) @ basis, basis)
    mark = np.zeros((4 * GRID[0] + 20, 6 * GRID[1] + 20), bool)
    mark[pixel] = True
    assert np.argwhere(R.mark_zone(mark, cells)).tolist() == [cell]


@pytest.mark.parametrize('recipe', ['two_foot', 'one_foot'])
def test_external_lesion_free_scores(table, recipe):
    """Every lesion-free read of IAC-TecMed, read by all 15 nets as a real image is, against the stored scores. Each
    cache is scored whole, as it was stored: on cuda a stack of other size can take other kernels."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    free = table[(table.dataset == 'IAC') & (table.read == 'free')].set_index(KEY).index
    mine = S.score(C.TABLES, C.CONFIG[recipe], device, {('IAC', f) for f in free.get_level_values('foot')}).set_index(KEY).loc[free]
    stored = pd.read_csv(C.TABLES / S.table_name(C.CONFIG[recipe])).set_index(KEY).loc[free]
    largest = np.abs(mine[['toe', 'body', 'toe_foot', 'body_foot']].to_numpy() - stored[['toe', 'body', 'toe_foot', 'body_foot']].to_numpy()).max()
    assert free.get_level_values('foot').nunique() == 75 and largest <= (1e-4 if device == 'cuda' else 0.01), largest
