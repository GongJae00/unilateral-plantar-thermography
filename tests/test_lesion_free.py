"""The detectors learned from lesion-free feet alone (detectors/lesion_free.py) against the reported run: the scores of every
read of the first fold, from the reported nets or from a fit of the feature detectors on the other folds, and the weights
after the first training steps on the CPU.

The feature detectors compute in float32, whose sums change in the last digits with the number of threads: the scores were
written on four threads and are read here on one, so they are compared within a relative 1e-4 (up to 8e-6 was measured).
The first fold holds at any thread count. In the fourth, the greedy coreset meets a near-tie that another thread count
flips, which is why the module scores on four threads. A fit of a feature detector takes about five minutes."""
import hashlib

import numpy as np
import pandas as pd
import pytest
import torch

from comparison.criteria import KEY
from detectors import lesion_free as F
from layer.cells import person_folds
from lesions.build import main_reads, stored_reads

STEPS = 3
AFTER_STEPS = {      # sha256 of the weights after STEPS steps of the first fold, on the path that trained the reported nets
    'inpainting': '900eebc0eaf649281fcd325178f9749f970f2e4f4df21fd02a7a6c2aaa62c78b',
    'denoising_one_foot': '5e3bcafb818e94b8d73ce13ebdd4aa8254b6993279a1e4769a305566ca9c3453',
    'denoising_two_foot': '450648c1c9752f5f0319e46de339010940f972e6f61f09e5405850d56984f553',
}
SCORED = [(name, 'lesions', 'scores') for name in F.DETECTORS] + [('denoising_one_foot', 'second_generator', 'second_generator/scores')]
pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')    # statistics over cells no foot covers


@pytest.mark.parametrize('name, build, scores_folder', SCORED)
def test_first_fold_scores_equal_the_reported_scores(name, build, scores_folder, reported):
    reads = {foot: rows for foot, rows in main_reads(stored_reads(reported / build)).items() if person_folds()[foot] == 0}
    scores = F.fold_scores(name, 0, reported / 'weights' / name, reported / build, reads).set_index(KEY)
    stored = pd.read_csv(reported / scores_folder / f'{name}_scores.csv').set_index(KEY).loc[scores.index]
    assert len(scores) == sum(len(rows) for rows in reads.values()) and set(scores) == set(stored)
    relative = 1e-4 if F.DETECTORS[name]['kind'] in F.FIT else 0
    for column in scores:
        np.testing.assert_allclose(scores[column].to_numpy(float), stored[column].to_numpy(float), rtol=relative, atol=1e-9, equal_nan=True, err_msg=column)


@pytest.mark.parametrize('name', AFTER_STEPS)
def test_first_training_steps(name, reported, monkeypatch, tmp_path, one_thread):
    monkeypatch.setitem(F.DETECTORS, name, F.DETECTORS[name] | dict(steps=STEPS))
    F.train_fold(name, 0, tmp_path, 'cpu')
    weights = torch.load(tmp_path / 'fold0.pt')
    assert hashlib.sha256(np.ascontiguousarray(torch.cat([w.flatten() for w in weights.values()]).numpy()).tobytes()).hexdigest() == AFTER_STEPS[name]
