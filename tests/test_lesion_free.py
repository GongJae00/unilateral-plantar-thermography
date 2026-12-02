"""The detectors learned from lesion-free feet alone (comparison/lesion_free.py) against what the explore records stored
(runs/explore_2026-11-29: feature_reference_N287 and its DINOv2 folder, normative_inpainting_N286 and
normative_multiscale_N286c, denoising_scale_N289d/grid32x12_sd2, denoising_two_foot_scale_N296):

  - the stored nets load with exactly the parameters of the modules that read them (strict);
  - every lesion-free read and +2 degC lesion read of fold 0 (49 of INAOE's 244 feet), scored from the fold's stored weights
    (the nets) within 1e-9, or from a fit on the other folds (PatchCore, PaDiM) within a relative 1e-4, equals the
    stored scores, and the peak distances equal to 1e-9. The stored columns were written at full precision; the feature
    detectors compute in float32, whose sums change in the last digits with the thread count (the records ran on 4
    threads, the test on 1), and measured 2e-6 (PatchCore) and 8e-6 (PaDiM) relative. Fold 0 is pinned because it
    holds at any thread count: in fold 3 PatchCore's greedy coreset meets a near-tie (step 1074 of 7823, 1-2 float32
    eps) that another thread count flips, so fold 3 reproduces only at the records' 4 threads, which the CLI sets. The
    fit of a feature detector takes about five minutes per row; the full run is the module's CLI;
  - the first three steps of fold 0 on the CPU, from the row's seed, end at the weights the lab scripts' training gave
    (sha256), and a trained net is saved where `score` reads it;
  - the comparison of the learned alarm with each row, from the stored per-read scores through comparison.criteria,
    equals the stored family_table_N292 rows (one-foot) or two_denoising_comparisons.csv (two-foot): the net's located
    sensitivity (method), the row's (best), their difference (gap), and the person-resampled interval.
"""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from alarm import score as S
from comparison import criteria as C
from comparison import lesion_free as F
from comparison.filters import KEY, foot_reads

EXPLORE = S.RUNS / 'explore_2026-11-29'
RECORDS = {      # row: (stored scores, the row's prefix in them, weights of its nets)
    'patchcore_resnet': ('feature_reference_N287/feature_scores.csv', 'patchcore', None),
    'padim_dinov2': ('feature_reference_N287_dinov2_small/feature_scores.csv', 'padim', None),
    'multi_f1': ('normative_multiscale_N286c/multi_scores.csv', 'multi_f1', 'normative_inpainting_N286/weights'),
    'sd2_f1': ('denoising_scale_N289d/grid32x12_sd2/denoising_scores.csv', 'denoising_f1', 'denoising_scale_N289d/grid32x12_sd2/weights'),
    'two_denoising_f2': ('denoising_two_foot_scale_N296/two_denoising_scores.csv', 'two_denoising_f2', 'denoising_two_foot_scale_N296/weights'),
}
NET_ROWS = [row for row, (*_, weights) in RECORDS.items() if weights]
FAMILY_TABLE = EXPLORE / 'family_table_N292' / 'family_table.csv'
TWO_FOOT_COMPARISONS = EXPLORE / 'denoising_two_foot_scale_N296' / 'two_denoising_comparisons.csv'
SECOND_GENERATOR = S.RUNS / 'explore_2026-12-02' / 'second_generator_N360'       # the second generator's reads (N261)
TOLERANCE = 1e-9
GAP = ['method', 'best', 'gap', 'low', 'high']
FEATURE_RELATIVE_TOLERANCE = 1e-4
STEPS = 3
# sha256 of the weights after STEPS steps of fold 0 on the CPU, equal to the arrays of the lab scripts' training
# (lab/normative_inpainting_N286.py, lab/denoising_autoencoder_N289.py) at the same steps
AFTER_STEPS = {
    'multi_f1': '900eebc0eaf649281fcd325178f9749f970f2e4f4df21fd02a7a6c2aaa62c78b',
    'sd2_f1': '5e3bcafb818e94b8d73ce13ebdd4aa8254b6993279a1e4769a305566ca9c3453',
    'two_denoising_f2': '450648c1c9752f5f0319e46de339010940f972e6f61f09e5405850d56984f553',
}
pytestmark = [pytest.mark.filterwarnings('ignore::RuntimeWarning'),    # nan statistics over cells no foot covers
              pytest.mark.usefixtures('restored_criteria')]


def stored_scores(row):
    """The row's stored per-read columns, named by the row."""
    path, prefix, _ = RECORDS[row]
    scores = pd.read_csv(EXPLORE / path)
    columns = {c: row + c[len(prefix):] for c in scores.columns if c.startswith(prefix + '_')}
    return scores[[*KEY, *columns]].rename(columns=columns)


@pytest.fixture(scope='module')
def official():
    return C.tables(C.STOCK_TABLES, C.STOCK)


@pytest.fixture(scope='module')
def fold_0_reads(official):
    return {foot: rows for foot, (rows, _) in foot_reads(official).items() if S.FOLDS[foot] == 0}


@pytest.mark.parametrize('row', NET_ROWS)
def test_stored_nets_load_with_exactly_the_modules_parameters(row):
    weights = EXPLORE / RECORDS[row][2]
    for fold in np.unique(S.FOLDS):
        stored = torch.load(weights / f'fold{fold}.pt')
        net = F.NETS[F.ROWS[row]['detector']](F.ROWS[row])
        assert set(stored) == set(net.state_dict())
        net.load_state_dict(stored, strict=True)


@pytest.mark.parametrize('row', RECORDS)
def test_fold_0_scores_equal_the_stored_scores(row, fold_0_reads):
    weights = RECORDS[row][2]
    ported = F.fold_scores(row, 0, EXPLORE / weights if weights else None, fold_0_reads, C.STOCK_TABLES)
    merged = ported.merge(stored_scores(row), on=KEY, suffixes=('', '_stored'), validate='one_to_one')
    assert len(merged) == len(ported) == sum(len(rows) for rows in fold_0_reads.values())
    for column in [c for c in ported.columns if c.startswith(row + '_')]:
        values, stored = merged[column].to_numpy(float), merged[column + '_stored'].to_numpy(float)
        finite = np.isfinite(stored)
        assert np.array_equal(np.isfinite(values), finite)
        if RECORDS[row][2] or column.endswith('_cm'):
            assert np.abs(values[finite] - stored[finite]).max() <= TOLERANCE
        else:
            assert np.allclose(values[finite], stored[finite], rtol=FEATURE_RELATIVE_TOLERANCE, atol=0)


@pytest.mark.parametrize('row', AFTER_STEPS)
def test_training_first_steps_equal_the_lab_path(row, monkeypatch, tmp_path, one_thread):
    monkeypatch.setitem(F.ROWS, row, F.ROWS[row] | dict(steps=STEPS))
    F.train_fold(row, 0, tmp_path, 'cpu')
    weights = torch.load(tmp_path / 'fold0.pt')
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS[row]


@pytest.mark.parametrize('row', RECORDS)
def test_comparison_with_the_net_is_the_stored_row(row, official):
    ported = F.against_net(official, stored_scores(row), row, F.ROWS[row]['net']).set_index('group')
    if F.ROWS[row]['net'] == 'one_net':
        stored = pd.read_csv(FAMILY_TABLE)
        stored = stored[stored.reader == row].set_index('group').rename(columns={'one_net': 'method', 'catch': 'best', 'one_net_minus': 'gap'})
    else:
        stored = pd.read_csv(TWO_FOOT_COMPARISONS)
        stored = stored[(stored.method_name == 'final') & (stored.versus == row)]
        stored = stored.assign(group=stored.group.str.removeprefix('diameter ')).set_index('group')
    groups = ported.index.intersection(stored.index)
    assert len(groups) == len(ported) == 7
    assert np.abs(ported.loc[groups, GAP] - stored.loc[groups, GAP]).max().max() <= TOLERANCE


def test_autoencoder_on_the_second_generator_equals_the_stored_scores():
    """The denoising autoencoder (sd2_f1) on the second generator's fold-0 reads, from its stored weights, equals the
    scores comparison.rivals reads from the generator's rivals/ folder (N294's, renamed to the row by N359)."""
    reads = {foot: rows for foot, (rows, _) in foot_reads(C.tables(SECOND_GENERATOR)).items() if S.FOLDS[foot] == 0}
    ported = F.fold_scores('sd2_f1', 0, EXPLORE / RECORDS['sd2_f1'][2], reads, SECOND_GENERATOR)
    stored = pd.read_csv(SECOND_GENERATOR / 'rivals' / 'sd2_f1_scores.csv')
    merged = ported.merge(stored, on=KEY, suffixes=('', '_stored'), validate='one_to_one')
    assert len(merged) == len(ported) == sum(len(rows) for rows in reads.values())
    for column in [c for c in ported.columns if c.startswith('sd2_f1_')]:
        values, stored_values = merged[column].to_numpy(float), merged[column + '_stored'].to_numpy(float)
        finite = np.isfinite(stored_values)
        assert np.array_equal(np.isfinite(values), finite)
        assert np.abs(values[finite] - stored_values[finite]).max() <= TOLERANCE
