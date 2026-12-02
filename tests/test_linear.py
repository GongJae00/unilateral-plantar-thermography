"""The one-foot model made linear (comparison/linear.py) against what N283b stored (runs/explore_2026-11-29/linear_reader_N283b):

  - the stored nets load into LinearUNet with exactly its parameters (strict), and the reader is linear: its output on a
    sum of two inputs is the sum of its outputs, and it has no normalisation or nonlinearity layer;
  - every lesion-free read and +2 degC lesion read of fold 0 (49 of INAOE's 244 feet), scored on the CPU, equals the
    stored linear_scores.csv: outputs within 0.005 (0.003 measured over all reads), and the peak distances equal except
    where the stored run and the CPU rank two near-equal maxima of a read differently (0.4 % of all reads measured, bar
    1 %). The gap is the TF32 convolution of N283b's cuda run: scored on cuda with TF32 off, the module equals its CPU
    scores to 1e-5 with no peak moved. The full run is the module's CLI;
  - the first three steps of fold 0, seed 0 on the CPU end at the weights N283b's training path gave (sha256), and the
    step pre-hook clips the gradient's norm at CLIP_NORM;
  - the comparison of the one-foot model with the linear reader, from all reads scored on the CPU, is the stored
    family_table_N292 rows of 'linear' (the net's located sensitivity, the reader's, their difference, low, high).
"""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

import comparison.linear as L
from alarm import score as S
from comparison import criteria as C
from comparison import lesion_free as F
from comparison.filters import KEY, foot_reads

EXPLORE = S.RUNS / 'explore_2026-11-29'
WEIGHTS = EXPLORE / 'linear_reader_N283b' / 'weights'
STORED = EXPLORE / 'linear_reader_N283b' / 'linear_scores.csv'
FAMILY_TABLE = EXPLORE / 'family_table_N292' / 'family_table.csv'
SAME = 0.005
INTERVAL = 2e-3
STEPS = 3
# sha256 of the weights after STEPS steps of fold 0, seed 0 on the CPU, the clipped optimiser and the one-foot recipe;
# equal to the arrays of N283b's training path (lab/linear_reader_N283b.py) at the same steps
AFTER_STEPS = '69bc9ad41a298ab3082a365866a7010db5db43c60d80a192d12b6cd4edfc85fe'
pytestmark = [pytest.mark.filterwarnings('ignore::RuntimeWarning'), pytest.mark.usefixtures('restored_criteria')]


@pytest.fixture(scope='module')
def reads():
    return {foot: rows for foot, (rows, _) in foot_reads(C.tables(C.STOCK_TABLES, C.STOCK)).items()}


@pytest.fixture(scope='module')
def scores(reads):
    return L.score(reads, WEIGHTS, 5)


def test_stored_nets_load_with_exactly_the_reader_parameters():
    names = set(L.LinearUNet(6, 16, 1).state_dict())
    for path in sorted(WEIGHTS.glob('net_fold*_seed*.pt')):
        stored = torch.load(path, weights_only=False)['weights']
        assert set(stored) == names
        L.LinearUNet(6, 16, 1).load_state_dict(stored, strict=True)
    assert len(list(WEIGHTS.glob('net_fold*_seed*.pt'))) == 15


def test_the_reader_is_affine_in_its_input():
    net = L.LinearUNet(6, 16, 1).eval()
    assert not any(isinstance(m, (nn.GroupNorm, nn.SiLU, nn.MaxPool2d)) for m in net.modules())
    a, b = torch.randn(2, 6, 128, 48), torch.randn(2, 6, 128, 48)
    zero = net(torch.zeros_like(a))[0]
    assert torch.allclose(net(a + b)[0] - zero, net(a)[0] + net(b)[0] - 2 * zero, atol=1e-4)


def test_the_step_pre_hook_clips_the_gradient_norm():
    """The first steps of the stored path are below the clip, so the clip is pinned here: a gradient of norm 50 is
    brought to CLIP_NORM by one step, one below it is left alone."""
    for norm, expected in [(50.0, L.CLIP_NORM), (0.5, 0.5)]:
        parameter = nn.Parameter(torch.zeros(4))
        optimiser = torch.optim.AdamW([parameter])
        parameter.grad = torch.full((4,), norm / 2)
        with register_optimizer_step_pre_hook(L.clip_gradient_norm):
            optimiser.step()
        assert parameter.grad.norm().item() == pytest.approx(expected, rel=1e-5)


def test_fold_0_scores_equal_the_stored_scores(reads, scores):
    fold_0 = scores[S.FOLDS[scores.foot.to_numpy()] == 0]
    merged = fold_0.merge(pd.read_csv(STORED), on=KEY, suffixes=('', '_stored'), validate='one_to_one')
    assert len(merged) == sum(len(rows) for foot, rows in reads.items() if S.FOLDS[foot] == 0)
    for column in [c for c in scores.columns if c.startswith('linear_')]:
        ported, stored = merged[column].to_numpy(float), merged[column + '_stored'].to_numpy(float)
        assert np.array_equal(np.isfinite(ported), np.isfinite(stored))
        finite = np.isfinite(stored)
        difference = np.abs(ported[finite] - stored[finite])
        if column.endswith('_cm'):
            assert (difference > 1e-9).mean() < 0.01
        else:
            assert difference.max() <= SAME


def test_training_first_steps_equal_the_stored_path(tmp_path, one_thread):
    L.train(tmp_path, 'cpu', L.RECIPE | dict(steps=STEPS, seeds=[0]), folds=[0])
    weights = torch.load(tmp_path / 'net_fold0_seed0.pt', weights_only=False)['weights']
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten().float() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS


def test_comparison_with_the_one_foot_model_is_the_stored_row(scores):
    """The point values are the stored ones. The interval ends move by up to 1e-3 (measured): the scores differ from the
    stored ones by up to 0.003, the TF32 rounding of N283b's cuda run, which shifts, in a few of the 2000 person
    resamples, a threshold across one lesion-free unit's output."""
    ported = F.against_net(C.tables(C.STOCK_TABLES, C.STOCK), scores, 'linear', 'one_net').set_index('group')
    stored = pd.read_csv(FAMILY_TABLE)
    stored = stored[stored.reader == 'linear'].set_index('group')
    groups = ported.index.intersection(stored.index)
    assert len(groups) == len(ported) == 7
    for column, stored_column, tolerance in [('method', 'one_net', 1e-9), ('best', 'catch', 1e-9), ('gap', 'one_net_minus', 1e-9), ('low', 'low', INTERVAL), ('high', 'high', INTERVAL)]:
        assert np.abs(ported.loc[groups, column] - stored.loc[groups, stored_column]).max() <= tolerance
