"""comparison/interpretability/internals.py: the full model's entry is the paper's, and each readout on a net or features whose answer is known."""
import json

import numpy as np
import pytest
import torch

from comparison.interpretability import internals as I
from comparison.performance import located
from lesions.planting.build import RISE

RNG = np.random.default_rng(0)


def test_nothing_taken_away_is_the_reported_model():
    reported = json.loads(located.RESULTS.read_text())['by_rise'][f'{RISE:g}']['located']
    internals = json.loads(I.RESULTS.read_text())
    for reading in I.READINGS:
        assert internals[reading]['located_without']['nothing'] == pytest.approx(reported[reading], abs=1e-9)


def planes(n=1):
    """Random input planes with every cell valid."""
    out = torch.tensor(RNG.normal(size=(n, 8, 16, 16)), dtype=torch.float32)
    out[:, [I.D_VALID, I.R_VALID]] = 1
    return out


@pytest.mark.parametrize('source', I.TEMPERATURES)
def test_input_share_of_the_plane_a_net_reads(source):
    reads_one_plane = lambda x: (x[:, I.TEMPERATURES[source]] ** 3,)
    shares = dict(zip(I.TEMPERATURES, I.input_shares([(reads_one_plane, 0, 1)], planes(), (5, 7))))
    assert shares == pytest.approx({name: float(name == source) for name in I.TEMPERATURES})


def test_skin_gradient_holds_the_foots_mean():
    x = planes()
    x[:, I.D_VALID, :8] = 0
    gradient, cells = I.skin_gradient((x.requires_grad_(True)[0, I.D, 12, 3] * 2), x), 8 * 16
    assert gradient[12, 3] == pytest.approx(2 - 2 / cells) and gradient[9, 9] == pytest.approx(-2 / cells) and not gradient[:8].any()


def test_without_contrast_keeps_the_mean_over_valid_cells():
    x = planes()
    x[:, I.D_VALID, :8] = 0
    plane = I.without_contrast(x, I.D)[0]
    assert torch.allclose(plane[8:], x[0, I.D, 8:].mean(), atol=1e-6) and (plane[:8] == 0).all()


def test_largest_outputs_are_apart():
    output = RNG.normal(size=(64, 32))
    peaks = np.array(I.largest_outputs(output, np.ones(output.shape, bool), (0.2, 0.3), 5)) * [0.2, 0.3]
    distances = np.hypot(*(peaks[:, None] - peaks[None]).transpose(2, 0, 1))
    assert distances[~np.eye(5, dtype=bool)].min() >= I.PEAKS_APART_CM


def test_probe_reads_a_feature_that_marks_lesions_and_nothing_from_noise():
    lesion, group = RNG.random(2000) < 0.5, RNG.integers(0, I.PERSON_GROUPS, 2000)
    noise = RNG.normal(size=(2000, 6))
    marked = np.c_[noise, 3 * lesion + RNG.normal(size=2000)]
    assert I.auc(I.probe(marked, lesion, group), lesion) > 0.95
    assert I.auc(I.probe(noise, lesion, group), lesion) == pytest.approx(0.5, abs=0.05)


def test_a_person_s_own_cells_do_not_enter_the_probe_that_reads_them():
    lesion, group, cells = RNG.random(500) < 0.5, RNG.integers(0, I.PERSON_GROUPS, 500), RNG.normal(size=(500, 6))
    other = np.where(group == 0, ~lesion, lesion)
    assert np.allclose(I.fitted_probe(cells, lesion, group, 0)(cells), I.fitted_probe(cells, other, group, 0)(cells))
    assert not np.allclose(I.fitted_probe(cells, lesion, group, 1)(cells), I.fitted_probe(cells, other, group, 1)(cells))
