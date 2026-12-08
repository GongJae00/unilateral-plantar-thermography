"""lesions/planting/mirrored_warmth.py: the other foot gains the share of the lesion's rise and nothing else changes, and the builds of three people
equal the reported ones."""
import numpy as np
import pandas as pd
import pytest

from lesions.planting.build import main_reads, stored_cells, stored_reads
from lesions.planting.mirrored_warmth import SHARES, mirrored_build

PEOPLE = ['DM004_M', 'DM076_M', 'DM101_F']


@pytest.fixture(scope='module')
def source(reported, tmp_path_factory):
    """The test build with the rows of three people."""
    folder, rows = tmp_path_factory.mktemp('source'), pd.read_csv(reported / 'test/rows.csv', low_memory=False)
    rows[rows.unit.isin(PEOPLE)].to_csv(folder / 'rows.csv', index=False)
    (folder / 'cache').symlink_to((reported / 'test/cache').resolve())
    return folder


@pytest.mark.parametrize('share', SHARES)
def test_the_other_foot_gains_the_share(share, source, reported, tmp_path):
    mirrored_build(source, tmp_path, share)
    built, stored, of_test = stored_reads(tmp_path), stored_reads(reported / 'mirrored_warmth' / f'{share:g}'), main_reads(stored_reads(source))
    assert built.equals(stored[stored.unit.isin(PEOPLE)].reset_index(drop=True)) and len(of_test) == 2 * len(PEOPLE)
    for foot, reads in of_test.items():
        cells, reported_cells, test = stored_cells(tmp_path, foot), stored_cells(reported / 'mirrored_warmth' / f'{share:g}', foot), stored_cells(source, foot, reads=reads)
        assert all(np.array_equal(cells[name], reported_cells[name]) for name in reported_cells)
        assert all(np.array_equal(cells[name], test[name]) for name in ('temp', 'mask', 'zone', 'cm'))
        gained, covered = cells['ref_temp'] - test['ref_temp'][0], test['mask'] & test['mask'][0]
        np.testing.assert_allclose(gained, share * np.where(covered, test['temp'] - test['temp'][0], 0), atol=1e-5)
        assert not gained[0].any() and gained[1:].max() > 1.5 * share
