"""The model made linear (comparison/linear.py) against what N373 stored (runs/explore_2026-12-02/linear_one_net_N373):

  - the stored nets load into LinearUNet with exactly its parameters (strict), and the reader is linear: its output on a
    sum of two inputs is the sum of its outputs, and it has no normalisation or nonlinearity layer;
  - every lesion-free read and +2 degC lesion read of fold 0 (49 of INAOE's 244 feet), scored on the CPU, equals the
    stored linear_scores.csv, itself scored on the CPU: outputs within 1e-5 and every peak distance equal. The full run
    is the module's CLI;
  - the first three steps of fold 0, seed 0 on the CPU end at pinned weights (sha256), and the step
    pre-hook clips the gradient's norm at CLIP_NORM;
  - the one-foot mode against the linear reader, from all reads scored on the CPU, is the row N373 stored (the mode's
    located sensitivity, the reader's, their difference, low, high).
"""
import hashlib
import json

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

N373 = S.RUNS / 'explore_2026-12-02' / 'linear_one_net_N373'
WEIGHTS = N373 / 'one_foot'
STORED = N373 / 'scores' / 'linear_scores.csv'
COMPARISON = N373 / 'linear_one_net.json'
SAME = 1e-5
STEPS = 3
# sha256 of the weights after STEPS steps of fold 0, seed 0 on the CPU, the clipped optimiser and the one net's recipe;
# equal to the arrays of N373's training path (lab/linear_one_net_N373.py) at the same steps
AFTER_STEPS = '84e863b2fb50acf6bad5cd196d4906eb0bf523846671c67ef997c3f2b811c2a3'
pytestmark = [pytest.mark.filterwarnings('ignore::RuntimeWarning'), pytest.mark.usefixtures('restored_criteria')]


@pytest.fixture(scope='module')
def reads():
    return {foot: rows for foot, (rows, _) in foot_reads(C.tables(C.TABLES)).items()}


@pytest.fixture(scope='module')
def scores(reads):
    return L.score(reads, WEIGHTS, 5)


def test_stored_nets_load_with_exactly_the_reader_parameters():
    names = set(L.LinearUNet(8, 16, 1).state_dict())
    for path in sorted(WEIGHTS.glob('net_fold*_seed*.pt')):
        stored = torch.load(path, weights_only=False)['weights']
        assert set(stored) == names
        L.LinearUNet(8, 16, 1).load_state_dict(stored, strict=True)
    assert len(list(WEIGHTS.glob('net_fold*_seed*.pt'))) == 15


def test_the_reader_is_affine_in_its_input():
    net = L.LinearUNet(8, 16, 1).eval()
    assert not any(isinstance(m, (nn.GroupNorm, nn.SiLU, nn.MaxPool2d)) for m in net.modules())
    a, b = torch.randn(2, 8, 128, 48), torch.randn(2, 8, 128, 48)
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
        assert np.abs(ported[finite] - stored[finite]).max() <= SAME


def test_training_first_steps_equal_the_stored_path(tmp_path, one_thread):
    L.train(tmp_path, 'cpu', L.TRAINED | dict(steps=STEPS, seeds=[0]), folds=[0])
    weights = torch.load(tmp_path / 'net_fold0_seed0.pt', weights_only=False)['weights']
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten().float() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS


def test_comparison_with_the_one_foot_mode_is_the_stored_row(scores):
    ported = F.against_net(C.tables(C.TABLES), scores, 'linear', 'one_net').set_index('group').loc['all']
    stored = json.loads(COMPARISON.read_text())['matched linear (N373)']
    for column in ['method', 'best', 'gap', 'low', 'high']:
        assert ported[column] == pytest.approx(stored[column], abs=1e-9)
