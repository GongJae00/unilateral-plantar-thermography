"""The model made linear (detectors/linear.py): its reader is affine, its scores of the first fold equal the
reported ones, and its first training steps, the gradient clipped, end at the weights of the path that trained the reported nets."""
import hashlib

import numpy as np
import torch

import detectors.linear as L
from layer.cells import person_folds
from lesions.build import main_reads, stored_reads

STEPS = 3
AFTER_STEPS = '84e863b2fb50acf6bad5cd196d4906eb0bf523846671c67ef997c3f2b811c2a3'     # sha256 of the weights


def test_the_reader_is_affine_in_its_input():
    net = L.LinearUNet(8, 16, 1).eval()
    a, b = torch.randn(2, 8, 128, 48), torch.randn(2, 8, 128, 48)
    zero = net(torch.zeros_like(a))[0]
    assert torch.allclose(net(a + b)[0] - zero, net(a)[0] + net(b)[0] - 2 * zero, atol=1e-4)


def test_first_fold_scores_equal_the_reported_scores(reported, assert_reported_scores):
    reads = {foot: rows for foot, rows in main_reads(stored_reads(reported / 'lesions')).items() if person_folds()[foot] == 0}
    assert_reported_scores(L.score(reported / 'lesions', reads, reported / 'weights/linear', 5), 'scores/linear_scores.csv', atol=1e-5)


def test_first_training_steps(reported, monkeypatch, tmp_path, torch_threads):
    monkeypatch.setitem(L.READINGS, 'two_foot', L.READINGS['two_foot'] | dict(steps=STEPS, seeds=[0]))
    L.train(tmp_path, 'cpu', folds=[0])
    weights = torch.load(tmp_path / 'net_fold0_seed0.pt', weights_only=False)['weights']
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten().float() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS
