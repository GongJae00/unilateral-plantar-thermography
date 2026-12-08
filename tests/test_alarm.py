"""The model against the reported run: its outputs on the saved weights, and what its training batches hold.

GPU training is not bit-reproducible, so training is not rerun. Its first STEPS steps of fold 0, seed 0 are pinned on the CPU by the
sha256 of every batch (input planes, label, loss weight, region) and of the weights they end at; the hashes are those of the code that
trained the reported weights and hold for the lock file's torch with PIN_THREADS threads, since the thread count changes the order of
floating-point sums."""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import ndimage

import alarm.train as T
from alarm import score as S
from alarm.net import D, D_VALID, OTHER_FOOT, READINGS, pair_planes, pair_tensors
from alarm.whole_foot import above_pattern
from comparison.criteria import KEY, LOCATED_CM
from data.layer.cells import inaoe_pairs, person_folds
from lesions.simulation.law import CONFIG as LAW

STEPS = 3
PIN_THREADS = 4
TRAINING = dict(batches='06ed899c77bced10b90c4063bcfef9c20269164890ab0aef07eac1e205ebcbf1', weights='89a27124e7e19d12ea806c54a6cc6e8bf10f799bc841e7bafc637917882b8ede')
sha = lambda array: hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def test_outputs_equal_the_reported_tables(reported):
    """One INAOE foot, read by its own fold's nets, and one IAC capture, read by all fifteen, on the CPU. The tables were
    scored on cuda, whose outputs differ by about 1e-5. Where two cells tie within that gap the mark lands on either, so a
    mark is compared as the located credit it gives."""
    models = {reading: S.fold_nets(reported / 'weights' / reading, 'cpu') for reading in READINGS}
    scored = pd.concat([S.read_scores(reported / 'test', dataset, foot, models, 'cpu') for dataset, foot in [('INAOE', 96), ('IAC', 0)]]).set_index(KEY)
    stored = pd.read_csv(reported / 'test/model.csv').set_index(KEY).loc[scored.index]
    values, marks = [*READINGS, *(f'{reading}_whole_c' for reading in READINGS)], [f'{reading}_cm' for reading in READINGS]
    np.testing.assert_allclose(scored[values].to_numpy(float), stored[values].to_numpy(float), atol=1e-4, equal_nan=True)
    assert np.array_equal(scored[marks].to_numpy(float) <= LOCATED_CM, stored[marks].to_numpy(float) <= LOCATED_CM)


def test_planes_remove_the_mean_of_each_foot(planted_foot):
    """The target's plane has zero mean over the target's valid cells, so warming the whole sole by the same amount leaves
    the model's inputs as they were."""
    temp, mask, _, cm = planted_foot
    planes, warmed = (pair_planes(*pair_tensors(t[None], mask[None], temp, mask, cm)) for t in (temp, temp + 2 * mask))
    assert abs((planes[0, D] * planes[0, D_VALID]).sum() / planes[0, D_VALID].sum()) < 1e-4
    assert (warmed - planes).abs().max() < 1e-4


def test_a_foot_is_warmer_than_its_own_pattern_by_what_warms_all_of_it(reported):
    """The rise of the whole foot follows a warming of all of it by as many degrees, and a foot's own pattern tells its level closer than the
    level of other people's feet does."""
    pairs, _ = inaoe_pairs()
    temp, mask, held_out = pairs['temp'].astype(float), pairs['mask'], person_folds() == 0
    reference = S.pattern_references()[0]
    above = above_pattern(temp[held_out], mask[held_out], reference)
    np.testing.assert_allclose(above_pattern(temp[held_out] + 3 * mask[held_out], mask[held_out], reference), above + 3)
    means = (temp * mask).sum((1, 2)) / mask.sum((1, 2))
    assert above.std() < 0.75 * means[held_out].std()


@pytest.fixture(scope='module')
def training(reported):
    """What a batch is drawn from, on the CPU."""
    feet = T.training_feet('cpu')
    return feet, T.training_lesions('cpu'), READINGS['two_foot'], T.population_reference(feet[0].numpy(), feet[1].numpy(), 'cpu')


def batch(training, seed=0, **recipe):
    tensors, lesions, of_model, population = training
    return T.training_batch(np.random.default_rng(seed), np.random.default_rng(seed), tensors, lesions, np.arange(40), of_model | recipe, population)


def test_batches_hold_lesions_on_half_of_their_feet(training):
    """About half of the items carry a warmth, which no cell of the other half does; every lesion's cells share LESION_WEIGHT."""
    planes, warmth, weight, region = batch(training)
    peak = warmth.amax((-2, -1))
    warm, (least, most) = peak > 0, LAW['training']['rise_c']
    assert 8 <= warm.sum() <= 24 and warmth.min() >= 0 and peak[warm].min() >= 0.999 * least and peak.max() <= 1.001 * most
    assert weight.min() == 1 and (weight[~warm] == 1).all()
    torch.testing.assert_close((weight - 1).sum((1, 2))[warm], torch.full((int(warm.sum()),), T.LESION_WEIGHT), rtol=1e-4, atol=0)
    assert not region[planes[:, D_VALID] == 0].any()


def test_the_other_foot_is_read_where_it_is_kept(training):
    planes, _, _, region = batch(training)
    hidden = (planes[:, OTHER_FOOT] == 0).all((1, 2, 3))
    assert 8 <= hidden.sum() <= 24
    one_foot = batch(training, other_foot_dropout=1.0)
    assert (one_foot[0][:, OTHER_FOOT] == 0).all() and (one_foot[3].sum((1, 2)) >= region.sum((1, 2))).all()


def test_surroundings_reach_only_the_outline(training, monkeypatch):
    """What lies behind a foot changes its outermost cells, warmer on some sides and colder on others, and nothing further in."""
    monkeypatch.setattr(T, 'EDGE_P', 1.0)
    temp, mask, ref_temp, ref_mask, *_, depth, ref_depth = [v[:20] for v in training[0]]
    changed = [foot - as_imaged for foot, as_imaged in zip(T.surroundings_let_in(np.random.default_rng(3), temp, depth, ref_temp, ref_depth), (temp, ref_temp))]
    for change, valid in zip(changed, (mask, ref_mask)):
        inside = torch.tensor(ndimage.binary_erosion(valid.numpy(), np.ones((1, 3, 3)), iterations=6))
        assert change[inside].abs().max() < 0.1 and change[valid].min() < -3 < 1 < change[valid].max()
        assert 0.02 < (change[valid].abs() > 0.5).float().mean() < 0.25


@pytest.mark.parametrize('torch_threads', [PIN_THREADS], indirect=True)
def test_training_draws_and_weights(reported, torch_threads, monkeypatch, tmp_path):
    batches, training_batch = [], T.training_batch
    monkeypatch.setattr(T, 'training_batch', lambda *arguments: batches.append(training_batch(*arguments)) or batches[-1])
    monkeypatch.setitem(READINGS, 'two_foot', READINGS['two_foot'] | dict(steps=STEPS, seeds=[0]))
    T.train(tmp_path, 'cpu', [0])
    weights = torch.load(tmp_path / 'two_foot/net_fold0_seed0.pt', weights_only=False)['weights']
    assert dict(batches=sha(torch.cat([part.double().flatten() for of_step in batches for part in of_step]).numpy()),
                weights=sha(torch.cat([w.flatten().float() for w in weights.values()]).numpy())) == TRAINING


def test_regional_pattern_is_a_bounded_smooth_field():
    """The field stays within the three components' limits, and below the toe rows varies only as the two slopes do:
    linearly along rows and along columns."""
    field = T.regional_pattern(np.random.default_rng(0), torch.zeros(64, 128, 48))
    limit = T.REGION_C['toes'] + T.REGION_C['length'] / 2 + T.REGION_C['width'] / 2
    assert 0.5 * limit < field.abs().max() <= limit
    body = field[:, T.TOE_ROWS + 10 * T.TOE_EDGE_CELLS:]
    assert torch.diff(body, n=2, dim=1).abs().max() < 1e-3 and torch.diff(body, n=2, dim=2).abs().max() < 1e-5
    assert (field.flatten(1).abs().max(1).values == 0).sum() <= 3      # few feet draw none of the three components
