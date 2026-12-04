"""The model with one part taken away (detectors/ablations.py): the linear reader is affine, its scores of the first fold equal the
reported ones, and each ablation's first training steps end at the weights of the path that trained its nets."""
import hashlib

import numpy as np
import pytest
import torch

import detectors.ablations as A
from alarm.net import D, P_MEAN, P_SD, READINGS, alarm_planes
from alarm.train import train
from layer.cells import person_folds
from lesions.build import main_reads, stored_reads

STEPS = 3
AFTER_STEPS = dict(linear='84e863b2fb50acf6bad5cd196d4906eb0bf523846671c67ef997c3f2b811c2a3',        # sha256 of the weights
                   no_people='ad61af544481ede7156c09b977e1ec6e935d55f7758c8944963046b6a956f630')
SCALING = dict(linear=dict(two_foot=(0.399363, 0.076574), one_foot=(0.426991, 0.114373)),             # mean and SD of the net's output
               no_people=dict(two_foot=(0.201917, 0.258853), one_foot=(0.247179, 0.283759)))          # that the same steps save


def test_the_reader_is_affine_in_its_input():
    net = A.LinearUNet(8, 16, 1).eval()
    a, b = torch.randn(2, 8, 128, 48), torch.randn(2, 8, 128, 48)
    zero = net(torch.zeros_like(a))[0]
    assert torch.allclose(net(a + b)[0] - zero, net(a)[0] + net(b)[0] - 2 * zero, atol=1e-4)


@pytest.mark.parametrize('name', list(A.ABLATIONS))
def test_first_fold_scores_equal_the_reported_scores(name, reported, assert_reported_scores):
    reads = {foot: rows for foot, rows in main_reads(stored_reads(reported / 'test')).items() if person_folds()[foot] == 0}
    assert_reported_scores(A.score(name, reported / 'test', reads, reported / 'weights' / name, 5), f'test/scores/{name}_scores.csv', atol=1e-5)


@pytest.mark.parametrize('name', AFTER_STEPS)
def test_first_training_steps(name, reported, monkeypatch, tmp_path, torch_threads):
    monkeypatch.setitem(READINGS, 'two_foot', READINGS['two_foot'] | dict(steps=STEPS, seeds=[0]))
    train(tmp_path, 'cpu', [0], **A.ABLATIONS[name])
    for reading, mean_sd in SCALING[name].items():
        saved = torch.load(tmp_path / reading / 'net_fold0_seed0.pt', weights_only=False)
        weights = torch.cat([w.flatten().float() for w in saved['weights'].values()]).numpy()
        assert hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest() == AFTER_STEPS[name]
        np.testing.assert_allclose([saved['mean'], saved['sd']], mean_sd, atol=1e-6)


def test_no_people_reads_no_population():
    temp, mask = torch.rand(2, 128, 48), torch.ones(2, 128, 48, dtype=torch.bool)
    planes = alarm_planes(temp, mask, temp, mask, torch.full((2,), 0.16), torch.full((2,), 0.16), A.no_people(temp, mask, 'cpu'), READINGS['two_foot'])
    assert (planes[:, [P_MEAN, P_SD]] == 0).all() and (planes[:, D] != 0).any()
