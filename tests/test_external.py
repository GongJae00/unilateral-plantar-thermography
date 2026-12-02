"""The outlines data.external reads the IAC and CINVESTAV feet on are, pixel for pixel, the stored outlines the
inspection sheets were drawn from (every capture whose two outlines agree on the whole foot), and the captures left out
are the 13 whose two outlines disagree on the foot or within its toe end."""
import numpy as np

from data.external import RUNS, captures

STORED = RUNS / 'explore_2026-12-02/outline_ramp_N364/outlines'
LEFT_OUT = ['ESP001_T0', 'NRT001_T0', 'NRT001_T5', 'NRT003_T5',
            'IR000041', 'IR000042', 'IR000051', 'IR000052', 'IR100065', 'IR100071', 'IR100002', 'IR100004', 'IR100076']


def test_outlines_equal_the_stored_ones_and_the_left_out_captures():
    every = {f"{c['dataset']}_{c['name']}": c for c in captures()}
    stored = {path.stem: np.load(path) for path in STORED.glob('*.npz')}
    assert {name for name, c in every.items() if c['kept']} <= set(stored)
    for name, outlines in stored.items():
        for side in 'LR':
            assert np.array_equal(every[name]['feet'][side][1], outlines[side]), (name, side)
    assert sorted(c['name'] for c in every.values() if not c['kept']) == sorted(LEFT_OUT)
