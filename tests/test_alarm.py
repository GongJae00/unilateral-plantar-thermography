"""The model against the reported run: its outputs on the saved weights, and its training draws.

GPU training is not bit-reproducible, so training is not rerun. It is pinned on the CPU for fold 0, seed 0 over STEPS
steps by sha256: the hotspot bank, the input planes of every batch, the weights before every step and after the last, and
the loss gradient on the output map. That gradient is 2 w (output - rise) / sum(w) inside the alarm region and zero
outside it, so on equal outputs it pins each batch's inserted rise, loss weight w and region, which the weights alone
would not: AdamW's step barely depends on the gradient's scale. The hashes are those of the code that trained the reported
weights. They hold for the lock file's torch with PIN_THREADS threads, since the thread count changes the order of
floating-point sums.
"""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

import alarm.train as T
from alarm import score as S
from alarm.net import READINGS, pair_planes, pair_tensors, toe_body
from comparison.criteria import KEY, LOCATED_CM
from layer.cells import inaoe_pairs, person_folds, reading_region

STEPS = 3
PIN_THREADS = 4
TRAINING = dict(bank='93fae84fc4f4055294edb5822be846c4cac0c38204e28094533f3adac02459c5',
                inputs='24be332dc3da19c1b4dd57713947f0d4f461e1fd20314466e60b1ae09edf0388',
                weights='2f5bdbbbba6704ca32e1391c5467b9f8c91485527c9279d7289b2299df77dbb0',
                grads='77a81562ce0bb84d923a9b706cf1ca3c2242d688295da06b3e69be87cf6ed444',
                final='1176bd570925b19f9259c344fd4b02e33ae17bc039fd973bdd5770111b29a6a5',
                scaling=[(0.20721790194511414, 0.29480311274528503), (0.20990179479122162, 0.3032006323337555)])
sha = lambda array: hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@pytest.mark.parametrize('reading', READINGS)
def test_outputs_equal_the_reported_tables(reading, reported):
    """One INAOE foot, read by its own fold's nets, and one IAC capture, read by all fifteen, on the CPU. The tables were
    scored on cuda, whose outputs differ by about 1e-5. Where two cells tie within that gap the peak lands on either, so a
    peak is compared as the located credit it gives."""
    model = S.fold_nets(reported / 'weights' / reading, 'cpu')
    scored = pd.concat([S.read_scores(reported / 'lesions', dataset, foot, reading, model, 'cpu')
                        for dataset, foot in [('INAOE', 96), ('IAC', 0)]]).set_index(KEY)
    stored = pd.read_csv(reported / 'lesions' / f'alarm_{reading}.csv').set_index(KEY).loc[scored.index]
    values, peaks = ['toe', 'body', 'toe_foot', 'body_foot'], ['toe_peak_cm', 'body_peak_cm']
    np.testing.assert_allclose(scored[values].to_numpy(float), stored[values].to_numpy(float), atol=1e-4, equal_nan=True)
    assert np.array_equal(scored[peaks].to_numpy(float) <= LOCATED_CM, stored[peaks].to_numpy(float) <= LOCATED_CM)


def test_planes_remove_the_mean_of_each_foot(planted_foot):
    """The target's plane has zero mean over the target's valid cells, so warming the whole sole by the same amount leaves
    the model's inputs as they were."""
    temp, mask, _, cm = planted_foot
    planes, warmed = (pair_planes(*pair_tensors(t[None], mask[None], temp, mask, cm)) for t in (temp, temp + 2 * mask))
    assert abs((planes[0, 0] * planes[0, 1]).sum() / planes[0, 1].sum()) < 1e-4
    assert (warmed - planes).abs().max() < 1e-4


def test_outputs_split_at_the_toe_rows(planted_foot):
    """Each output's largest value in the lesion's zone and over the foot, with its cell's distance to the lesion's center."""
    _, mask, zones, cm = planted_foot
    output = np.zeros(mask.shape)
    output[10, 24], output[60, 30] = 5.0, 4.0
    assert toe_body(output, reading_region(mask), zones['on'], cm) == \
        dict(toe=-np.inf, toe_foot=5.0, toe_peak_cm=pytest.approx(12.5), body=0.0, body_foot=4.0, body_peak_cm=pytest.approx(3.0))


class Recording(T.UNet):
    """In training: each batch's input planes, the weights it meets, and the loss gradient on the output map."""
    seen = dict(inputs=[], weights=[], grads=[])

    def forward(self, x):
        y = super().forward(x)
        if self.training:
            self.seen['inputs'].append(x.clone())
            self.seen['weights'].append(torch.cat([p.detach().flatten() for p in self.parameters()]))
            y[0].register_hook(lambda g: self.seen['grads'].append(g.clone()))
        return y


@pytest.mark.parametrize('torch_threads', [PIN_THREADS], indirect=True)
def test_training_draws_and_weights(reported, torch_threads, monkeypatch, tmp_path):
    hotspot_bank, banks = T.hotspot_bank, []
    monkeypatch.setattr(T, 'hotspot_bank', lambda *arguments: banks.append(hotspot_bank(*arguments)) or banks[-1])
    saved = {tmp_path / reading: recipe for reading, recipe in READINGS.items()}
    for folder in saved:
        folder.mkdir()
    T.fit_fold(0, *inaoe_pairs(), person_folds(), READINGS['two_foot'] | dict(steps=STEPS, seeds=[0]), saved, 'cpu', reader=Recording)

    nets = [torch.load(folder / 'net_fold0_seed0.pt', weights_only=False) for folder in saved]
    seen = dict(bank=sha(banks[0])) | {k: sha(torch.stack(v).numpy()) for k, v in Recording.seen.items()}
    seen |= dict(final=sha(torch.cat([w.flatten().float() for w in nets[0]['weights'].values()]).numpy()),
                 scaling=[(float(net['mean']), float(net['sd'])) for net in nets])
    assert seen == TRAINING


def test_regional_pattern_is_a_bounded_smooth_field():
    """The field stays within the three components' limits, and below the toe rows varies only as the two slopes do:
    linearly along rows and along columns."""
    field = T.regional_pattern(np.random.default_rng(0), torch.zeros(64, 128, 48))
    limit = T.REGION_C['toes'] + T.REGION_C['length'] / 2 + T.REGION_C['width'] / 2
    assert 0.5 * limit < field.abs().max() <= limit
    body = field[:, T.TOE_ROWS + 10 * T.TOE_EDGE_CELLS:]
    assert torch.diff(body, n=2, dim=1).abs().max() < 1e-3 and torch.diff(body, n=2, dim=2).abs().max() < 1e-5
    assert (field.flatten(1).abs().max(1).values == 0).sum() <= 3      # few feet draw none of the three components


def test_toe_sites_center_hotspots_in_the_toe_rows(reported):
    """With toe_sites 1 every hotspot of a foot peaks in its toe rows; with 0 most peak below them."""
    pairs, scale = inaoe_pairs()
    feet = {k: v[:2] for k, v in pairs.items()}
    regions = np.array([T.alarm_region(m, r) for m, r in zip(feet['mask'], feet['ref_mask'])])

    def in_toes(toe_sites):
        bank = T.hotspot_bank(feet, scale[:2], regions, np.random.default_rng(0), toe_sites)
        return bank.reshape(-1, regions[0].size).argmax(-1) // regions.shape[2] < T.TOE_ROWS + 2

    assert in_toes(1.0).all() and not in_toes(0.0).mean() > 0.5
