"""The detectors learned from lesion-free feet alone (detectors/lesion_free.py) against the reported run: the scores of every
read of the first fold, from the reported nets or from a fit of the feature detectors on the other folds, and the weights
after the first training steps on the CPU.

The feature detectors compute in float32, whose sums change in the last digits with the number of threads: the scores were
written on four threads and are read here on one, so they are compared within a relative 1e-4 (up to 8e-6 was measured).
The first fold holds at any thread count. In the fourth, the greedy coreset meets a near-tie that another thread count
flips, which is why the module scores on four threads. A fit of a feature detector takes about five minutes."""
import hashlib

import numpy as np
import pytest
import torch

from detectors import lesion_free as F
from layer.cells import person_folds
from lesions.build import main_reads, stored_reads

STEPS = 3
AFTER_STEPS = {      # sha256 of the weights after STEPS steps of the first fold, on the path that trained the reported nets
    'inpainting': '1118f71131d8c905eaed0e8aec85bb711456649660efbb2aa694a7bb1219ea03',
    'denoising_one_foot': '47beda9e1b228a765bb35ced936ee97f5d8703c2385d9f09354fda9c1b332106',
    'denoising_two_foot': 'b20d18a2dc23081feb647a0700b849117cc7899e314f613c5b1526ead9477552',
}
pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')    # statistics over cells no foot covers


@pytest.mark.parametrize('name', F.DETECTORS)
def test_first_fold_scores_equal_the_reported_scores(name, reported, assert_reported_scores):
    reads = {foot: rows for foot, rows in main_reads(stored_reads(reported / 'test')).items() if person_folds()[foot] == 0}
    scores = F.fold_scores(name, 0, reported / 'weights' / name, reported / 'test', reads)
    assert_reported_scores(scores, f'test/scores/{name}_scores.csv', rtol=1e-4 if F.DETECTORS[name]['kind'] in F.FIT else 0)


@pytest.mark.parametrize('name', AFTER_STEPS)
def test_first_training_steps(name, reported, monkeypatch, tmp_path, torch_threads):
    monkeypatch.setitem(F.DETECTORS, name, F.DETECTORS[name] | dict(steps=STEPS))
    F.train_fold(name, 0, tmp_path, 'cpu')
    weights = torch.load(tmp_path / 'fold0.pt')
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS[name]
