"""The second lesion generator against the run that first drew its lesions (runs/explore_2026-11-12/generator_swap_N242,
from lab/generator_swap_N242.py) and against the comparison read on them (runs/explore_2026-11-12/generator_located_N261).

Generation: every 10th diabetic INAOE foot (25 of 244, 450 lesions across all nine zones) is drawn again from its
random streams; each lesion's centre, laws, cell peak, zone size and the half-peak shape of its surface rise at +2 degC,
and every read of it (cells, valid flags, zone, cell size, the other foot) equal the stored run's at 1e-9; the stored
cache holds float32 cells, which the new cache stores alike, so the cells are in fact identical. The full 244 feet were
regenerated once with `python -m lesions.second_generator` and are identical in every lesion and read. Scoring the reads
with the nets is not repeated here: the stored N261 net tables were scored on another device than the CPU and differ from
a CPU scoring by up to 1.5e-2.

Comparison: comparison.criteria on the stored N261 tables (free reads and the +2 degC lesions) gives the stored
credits.json at +2 degC, the two-foot model against the strongest two-foot rule with located credit and the one-foot
comparison by credit, exactly.
"""
import json

import numpy as np
import pandas as pd
import pytest

from alarm import score as S
from comparison import criteria as C
from data.inaoe import MM_PER_CSV_PIXEL, load
from layer.cells import FROZEN_V2
from lesions import second_generator as G
from lesions.placement import ZONES


SWAP = S.RUNS / 'explore_2026-11-12/generator_swap_N242'
LOCATED = S.RUNS / 'explore_2026-11-12/generator_located_N261'
TOLERANCE = 1e-9
LAWS = ['n_sources', 'spread_mm', 'law_aspect', 'depth_mm', 'lp_mm', 'centre_row', 'centre_col', 'cell_peak', 'zone_cells']
SHAPE = ['half_peak_cm2', 'half_peak_aspect', 'edge_width_mm', 'edge_spread', 'added_peak_c']


@pytest.fixture(scope='module')
def regenerated(tmp_path_factory):
    out = tmp_path_factory.mktemp('second_generator')
    pairs, scale = load(FROZEN_V2)
    feet = np.where(pairs['group'] == 'DM')[0][::10]
    rows = [row for i in feet for row in G.inaoe_foot(int(i), pairs['subject'][i], pairs['side'][i],
                                                       (pairs['ref_temp'][i], pairs['ref_mask'][i]), scale[i], out)]
    return pd.DataFrame(rows), out, feet


@pytest.fixture(scope='module')
def stored():
    rows = pd.read_csv(SWAP / 'rows.csv', keep_default_na=False, low_memory=False)
    lesions = rows[(rows.generator == 'N242') & (pd.to_numeric(rows.amplitude, errors='coerce') > 0)]
    return lesions.astype({'k': float, 'amplitude': float, 'cache_row': int, 'foot': int})


def test_lesions_and_reads_equal_the_stored_run(regenerated, stored):
    rows, out, feet = regenerated
    lesions = rows[rows.read == 'lesion'].astype({'k': float})
    both = lesions.merge(stored, on=['foot', 'zone', 'k', 'amplitude'], suffixes=('', '_stored'))
    assert len(both) == len(lesions) == len(stored[stored.foot.isin(feet)]) and set(lesions.zone) == set(ZONES)
    assert len(lesions.drop_duplicates(['foot', 'zone', 'k'])) >= 50
    for column in [*LAWS, *SHAPE]:
        assert np.abs(both[column] - pd.to_numeric(both[f'{column}_stored'])).max() <= TOLERANCE, column

    for foot, part in both.groupby('foot'):
        mine, theirs = np.load(out / f'INAOE_{foot:03d}.npz'), np.load(SWAP / 'cache' / f'INAOE_{foot:03d}.npz')
        mine_rows, their_rows = part.cache_row.to_numpy(), part.cache_row_stored.to_numpy()
        assert np.abs(mine['temp'][mine_rows].astype(float) - theirs['temp'][their_rows]).max() <= TOLERANCE
        for name in ['mask', 'zone']:
            assert (mine[name][mine_rows] == theirs[name][their_rows]).all()
        assert np.abs(mine['cm'][mine_rows] - theirs['cm'][their_rows]).max() <= TOLERANCE
        assert np.abs(mine['temp'][0].astype(float) - theirs['temp'][0]).max() <= TOLERANCE      # the lesion-free read
        assert np.abs(mine['ref_temp'].astype(float) - theirs['ref_temp']).max() <= TOLERANCE


def test_surface_rise_is_the_insulated_bioheat_kernel():
    laws = dict(offsets_mm=np.zeros((1, 2)), depths_mm=np.array([5.0]), weights=np.array([1.0]), lp_mm=10.0)
    rise = G.surface_rise((41, 41), (20, 20), laws)
    rho = 7 * MM_PER_CSV_PIXEL
    distance = np.hypot(rho, 5.0)
    assert rise[20, 27] == pytest.approx(np.exp(-distance / 10.0) / distance, abs=TOLERANCE)
    assert rise.argmax() == 20 * 41 + 20


def test_peak_on_the_skin_is_the_target_rise():
    skin = np.zeros((41, 41), bool)
    skin[5:30, 8:34] = True
    laws = G.draw_laws(np.random.default_rng(1))
    field = G.lesion_field(skin, (18, 20), laws, 2.5)
    assert field[skin].max() == pytest.approx(2.5, abs=TOLERANCE) and not field[~skin].any()


def test_located_credits_on_the_stored_n261_tables():
    stored_credits = json.loads((LOCATED / 'credits.json').read_text())[f'{C.AMPLITUDE:g}']
    table = C.tables(LOCATED / 'reads', C.STOCK)
    mine = C.plain(C.credits(table[(table.read == 'free') | (table.amplitude == C.AMPLITUDE)]))[f'{C.AMPLITUDE:g}']
    assert mine['two_foot_rules_located'] == stored_credits['two_foot_rules_located']
    assert mine['gap']['located'] == stored_credits['gap']['located']
