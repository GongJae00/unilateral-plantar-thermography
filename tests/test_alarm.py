"""The promoted learned alarm reproduces the lab path that produced the reported numbers: its outputs on the saved nets,
its training draws and first steps, and its thresholds.

The lab path patches lab/trained_detector_fair and lab/layer_net at import (lab/layer_v2_run.py, flags in the
environment), so it runs in a subprocess and hands its arrays back through a file. Outputs are also compared with the
stored scores the reported tables read (V2 split_rows_*.csv, lesion_v3 net_*.csv), which were computed on cuda: there
the bar is lesion_v3.SAME, 0.005, layer_net's own CPU-cuda gap being 0.002 on outputs up to 15.

GPU training is not bit-reproducible, so training is not rerun. It is checked on the CPU for fold 0, seed 0 over
STEPS steps: the same hotspot bank, the same input planes of every batch, the same weights before every step and after
the last, and the same loss gradient on the output map. That gradient is 2 w (output - rise) / sum(w) inside the alarm
region and zero outside it, so on equal outputs it pins each batch's inserted rise, loss weight w and region, which
the weights alone would not: AdamW's step barely depends on the gradient's scale.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import alarm.train as T
from alarm.net import READS_OTHER_FOOT, alarm_map, fold_alarm_map, foot_planes, load_nets, population_reference, toe_body
from alarm.thresholds import split_thresholds
from data.inaoe import load
from detection.alarms import EROSION_PX, alarm_region
from detection.detector import RUNS

ROOT = Path(__file__).parents[1]
DATA = Path(os.environ['RESEARCH_DATA_ROOT'])
V2 = DATA / 'experiments/plantar-thermal-reference/explore_2026-11-10/boundary_robustness/layer_v2'
LESION_V3 = DATA / 'experiments/plantar-thermal-reference/explore_2026-11-11/lesion_v3'
CONFIG = json.loads((ROOT / 'configs/alarm.json').read_text())
SAME = 0.005
FOLDS = np.load(RUNS / 'null_maps.npz')['fold']
STEPS = 3
TRAINED = ['two_foot', 'one_foot']   # toe-tolerant; population reference with camera augmentation
LAB_FLAGS = ['TOE_TOLERANT', 'TOE_TOLERANCE_CELLS', 'ONE_FOOT_TRAINED', 'POP_REF', 'CAMERA_AUG', 'GATE_DROP_C']

# The final nets (lab/design/final_nets.txt) and, read for outputs only, the one-foot net with the other foot zeroed
# (N155), a sensitivity row of the results.
# The lab path trained the recipes before the regional pattern and the toe sites (N219): the pins hold for those nets, the
# final recipes without the two fields.
V2_NETS = 'experiments/plantar-thermal-reference/explore_2026-11-10/boundary_robustness/layer_v2/'
before_regional = lambda name, folder: {k: v for k, v in CONFIG[name].items() if k not in ('regional_pattern', 'toe_sites')} | dict(nets=V2_NETS + folder + '/layer')
RECIPES = {'two_foot': before_regional('two_foot', 'layer_net_toe_tolerant'), 'one_foot': before_regional('one_foot', 'layer_net_pop_ref_camera_aug'),
           'one_foot_zeroed': dict(nets='experiments/plantar-thermal-reference/explore_2026-11-10/boundary_robustness/layer_v2/layer_net_one_foot/layer',
                                   other_foot='zeroed', camera_augmentation=False, steps=6000, seeds=[0, 1, 2])}
RECIPES = {name: r | dict(nets=DATA / r['nets']) for name, r in RECIPES.items()}
EXTERNAL = ['IAC_000', 'IAC_001']
READS = 8   # reads of an external capture's first target: its lesion-free read and lesions sharing its other foot


def lab_variant(recipe):
    """The lab/layer_v2_run.py flags that trained the recipe's nets, and the file of G's stored scores of them."""
    flags = {'plain': {}, 'toe_tolerant': dict(TOE_TOLERANT='1', TOE_TOLERANCE_CELLS=str(recipe.get('toe_window'))),
             'zeroed': dict(ONE_FOOT_TRAINED='1'), 'population': dict(POP_REF='1')}[recipe['other_foot']]
    if recipe['camera_augmentation']:
        flags |= dict(CAMERA_AUG='1')
    variant = recipe['nets'].parent.name.removeprefix('layer_net')
    return flags, 'split_rows' + {'_one_foot': '_one_foot_trained'}.get(variant, variant) + '.csv'


def lab_process(code, recipe):
    """code run in a subprocess after lab/layer_v2_run.py is imported under the recipe's flags."""
    env = {k: v for k, v in os.environ.items() if k not in LAB_FLAGS} | lab_variant(recipe)[0] | dict(PYTHONPATH='.')
    return subprocess.Popen([sys.executable, '-c', 'import lab.layer_v2_run as V\n' + code], env=env, cwd=ROOT)


@pytest.fixture(scope='module')
def pairs():
    return load(T.LAYER_V2)


@pytest.fixture(scope='module')
def inaoe(pairs):
    """One held-out diabetic foot from each of three folds, read as G's scorer read it (V2 layer_cache, row 0)."""
    pytest.importorskip('lab.layer_v2_run')
    pairs, scale = pairs
    diabetic = np.where(pairs['group'] == 'DM')[0]
    reads = {}
    for fold in (0, 2, 4):
        i = int(diabetic[FOLDS[diabetic] == fold][0])
        cache = np.load(V2 / 'layer_cache' / f'foot{i}.npz')
        reads[i] = (cache['layer_temp'][:1], cache['layer_mask'][:1], pairs['ref_temp'][i], pairs['ref_mask'][i], scale[i], fold)
    return reads


@pytest.fixture(scope='module')
def external():
    """READS reads of the first target of two IAC captures, sharing one other foot and cell size (lesion_v3 cache)."""
    reads = {}
    for name in EXTERNAL:
        c = np.load(LESION_V3 / 'cache' / f'{name}.npz')
        ref = c['ref'][0]
        rows = np.where((c['ref'] == ref) & np.all(c['cm'] == c['cm'][0], 1))[0][:READS]
        reads[name] = (rows, c['temp'][rows], c['mask'][rows], c['zone'][rows], c['ref_temp'][ref], c['ref_mask'][ref], c['cm'][0])
    return reads


def lab_region(mask, ref_mask, recipe):
    """The cells the lab path and lesion_v3 read, before the layer's reading region (N190): the outputs are compared there."""
    return alarm_region(mask, ref_mask if recipe['other_foot'] in READS_OTHER_FOOT else mask, EROSION_PX)


def promoted_alarm(recipe, pairs):
    """(toe, body) of the promoted alarm on the recipe's saved nets, for a stack of reads of one target against one other
    foot, read by the given folds' nets (an INAOE foot: its own fold; an external capture: all five)."""
    pairs, _ = pairs
    nets = {fold: load_nets(recipe['nets'], fold, 'cpu') for fold in range(5)}
    population = {fold: population_reference(pairs['temp'][FOLDS != fold], pairs['mask'][FOLDS != fold], 'cpu')
                  if recipe['other_foot'] == 'population' else None for fold in range(5)}

    def score(folds, temp, mask, zone, ref_temp, ref_mask, cell_cm):
        if recipe['other_foot'] == 'population':
            maps = fold_alarm_map({f: nets[f] for f in folds}, {f: foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe, population[f]) for f in folds})
        else:
            maps = alarm_map([n for f in folds for n in nets[f]], foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe))
        return [toe_body(o, lab_region(m, ref_mask, recipe), None if z.all() else z) for o, m, z in zip(maps, mask, zone)]

    return score


def promoted_scores(recipe, pairs, inaoe, external):
    score = promoted_alarm(recipe, pairs)
    free = [score([fold], temp, mask, np.ones_like(mask), ref_temp, ref_mask, cell_cm)[0] for temp, mask, ref_temp, ref_mask, cell_cm, fold in inaoe.values()]
    reads = [r for rows, *read in external.values() for r in score(range(5), *read)]
    return np.array(free), np.array(reads)


LAB_SCORES = '''
import numpy as np
from detection.alarms import EROSION_PX, alarm_region
from lab.layer_split_score import split_max
N = V.N
inputs = dict(np.load({inputs!r}))
one_region = {one_region!r}
nets = {{fold: N.load_nets('layer', fold, 'cpu') for fold in range(5)}}
every = [n for fold in range(5) for n in nets[fold]]
free, reads = [], []
for temp, mask, ref_temp, ref_mask, cm, fold in zip(*(inputs['free_' + k] for k in ('temp', 'mask', 'ref_temp', 'ref_mask', 'cm', 'fold'))):
    out = N.ensemble(nets[int(fold)], temp, mask, ref_temp, ref_mask, *cm, 'cpu')[0]
    free.append(split_max(out, alarm_region(mask[0], mask[0] if one_region else ref_mask, EROSION_PX)))
for temp, mask, zone, ref_temp, ref_mask, cm in zip(*(inputs['ext_' + k] for k in ('temp', 'mask', 'zone', 'ref_temp', 'ref_mask', 'cm'))):
    outs = N.ensemble(every, temp, mask, ref_temp, ref_mask, *cm, 'cpu')
    for o, m, z in zip(outs, mask, zone):
        reads.append(split_max(o, alarm_region(m, m if one_region else ref_mask, EROSION_PX), None if z.all() else z))
np.savez({out!r}, free=np.array(free), reads=np.array(reads), nets=str(N.NETS))
'''


@pytest.fixture(scope='module')
def lab_scores(inaoe, external, tmp_path_factory):
    """The lab path's (toe, body) on the same reads, for every recipe, run in parallel subprocesses."""
    folder = tmp_path_factory.mktemp('lab_scores')
    inputs = folder / 'inputs.npz'
    free, ext = list(inaoe.values()), list(external.values())
    np.savez(inputs, **{f'free_{k}': np.stack([v[j] for v in free]) for j, k in enumerate(['temp', 'mask', 'ref_temp', 'ref_mask', 'cm', 'fold'])},
             **{f'ext_{k}': np.stack([v[j] for v in ext]) for j, k in enumerate(['rows', 'temp', 'mask', 'zone', 'ref_temp', 'ref_mask', 'cm'])})
    runs = {}
    for name, recipe in RECIPES.items():
        out = folder / f'{name}.npz'
        code = LAB_SCORES.format(inputs=str(inputs), one_region=recipe['other_foot'] not in READS_OTHER_FOOT, out=str(out))
        runs[name] = (lab_process(code, recipe), out)
    return runs


@pytest.mark.parametrize('name', RECIPES)
def test_alarm_outputs_equal_the_lab_path_and_the_stored_scores(name, pairs, inaoe, external, lab_scores):
    recipe = RECIPES[name]
    process, out = lab_scores[name]
    assert process.wait() == 0
    lab = np.load(out)
    assert Path(str(lab['nets'])) == recipe['nets'].parent
    free, reads = promoted_scores(recipe, pairs, inaoe, external)
    assert np.array_equal(free, lab['free']) and np.array_equal(reads, lab['reads'])

    stored = pd.read_csv(V2 / lab_variant(recipe)[1], keep_default_na=False)
    stored = stored[stored.family == 'null'].set_index('foot').loc[list(inaoe), ['toe', 'body']].to_numpy(float)
    assert np.abs(free - stored).max() <= SAME


@pytest.mark.parametrize('name', RECIPES)
def test_alarm_outputs_equal_lesion_v3(name, pairs, inaoe, external):
    """The INAOE feet read on the trimmed-outline path (lesion_v3 cache, row 0) and the external reads, against
    lesion_v3's net scores once track B has written them for the recipe's nets."""
    recipe = RECIPES[name]
    if recipe['other_foot'] == 'population':
        pytest.skip('lesion_v3 has no population-reference scorer')
    table = LESION_V3 / f'net_{recipe["nets"].parent.name}{"" if recipe["other_foot"] in READS_OTHER_FOOT else "_one_foot"}.csv'
    if not table.exists():
        pytest.skip(f'{table.name} not written yet')
    table = pd.read_csv(table).set_index(['dataset', 'foot', 'cache_row'])
    score = promoted_alarm(recipe, pairs)
    got, stored = [], []
    for i, (*_, fold) in inaoe.items():
        c = np.load(LESION_V3 / 'cache' / f'INAOE_{i:03d}.npz')
        ref = c['ref'][0]
        got += score([fold], c['temp'][:1], c['mask'][:1], c['zone'][:1], c['ref_temp'][ref], c['ref_mask'][ref], c['cm'][0])
        stored.append(table.loc[('INAOE', i, 0), ['toe', 'body']].to_numpy(float))
    for capture, (rows, *read) in external.items():
        dataset, foot = capture.split('_')
        got += score(range(5), *read)
        stored += [table.loc[(dataset, int(foot), int(row)), ['toe', 'body']].to_numpy(float) for row in rows]
    got, stored = np.array(got), np.array(stored)
    finite = np.isfinite(stored)
    assert np.array_equal(finite, np.isfinite(got)) and np.abs(got[finite] - stored[finite]).max() <= SAME


LAB_TRAINING = '''
import hashlib
from pathlib import Path
import numpy as np, torch
import lab.trained_detector_fair as F
from detection.alarms import EROSION_PX, alarm_region
from detection.detector import RUNS
N = V.N
seen, banks = dict(inputs=[], weights=[], grads=[]), []

class Recording(F.UNet):
    def forward(self, x):
        y = super().forward(x)
        if self.training:
            seen['inputs'].append(x.clone())
            seen['weights'].append(torch.cat([p.detach().flatten() for p in self.parameters()]))
            y[0].register_hook(lambda g: seen['grads'].append(g.clone()))
        return y

_shapes = F.training_shapes
def hashed_shapes(*a):
    bank = _shapes(*a)
    banks.append(hashlib.sha256(bank.tobytes()).hexdigest())
    return bank

F.UNet, F.training_shapes = Recording, hashed_shapes
pairs, scale, regions = N.layer_data('layer')
folds = np.load(RUNS / 'null_maps.npz')['fold']
candidates = {{i: np.argwhere(regions[i]) for i in np.where(pairs['group'] == 'DM')[0]}}
tensors = [torch.tensor(np.asarray(v)) for v in [pairs['temp'], pairs['mask'], pairs['ref_temp'], pairs['ref_mask'],
           scale[:, 0].astype(np.float32), scale[:, 1].astype(np.float32)]]
N.fit_fold(0, tensors, regions, pairs, scale, dict(fold=folds), candidates, 'cpu', {steps}, None, False, [0], Path({out_dir!r}))
np.savez({out!r}, inputs=torch.stack(seen['inputs']).numpy(), weights=torch.stack(seen['weights']).numpy(),
         grads=torch.stack(seen['grads']).numpy(), bank=banks[0], nets=str(N.NETS))
'''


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


@pytest.fixture(scope='module')
def lab_training(tmp_path_factory):
    """The lab fit_fold for fold 0, seed 0, STEPS steps on the CPU, for every recipe, in parallel subprocesses."""
    pytest.importorskip('lab.layer_v2_run')
    runs = {}
    for name in TRAINED:
        folder = tmp_path_factory.mktemp(f'lab_{name}')
        runs[name] = (lab_process(LAB_TRAINING.format(steps=STEPS, out_dir=str(folder), out=str(folder / 'seen.npz')), RECIPES[name]), folder)
    return runs


@pytest.fixture(scope='module')
def bank_once():
    """alarm.train.hotspot_bank built once: every recipe draws fold 0, seed 0's bank on the same alarm regions, so later
    calls return it and leave the generator where building it would."""
    hotspot_bank, built = T.hotspot_bank, {}

    def bank(pairs, scale, regions, rng, toe_sites):
        if not built:
            built['bank'] = hotspot_bank(pairs, scale, regions, rng, toe_sites)
            built['hash'] = hashlib.sha256(built['bank'].tobytes()).hexdigest()
            built['state'] = rng.bit_generator.state
        rng.bit_generator.state = built['state']
        return built['bank']

    return bank, built


@pytest.mark.parametrize('name', TRAINED)
def test_training_draws_the_lab_batches_and_weights(name, pairs, lab_training, bank_once, monkeypatch, tmp_path):
    recipe = RECIPES[name]
    bank, built = bank_once
    monkeypatch.setattr(T, 'UNet', Recording)
    monkeypatch.setattr(T, 'hotspot_bank', bank)
    monkeypatch.setattr(Recording, 'seen', dict(inputs=[], weights=[], grads=[]))
    T.fit_fold(0, *pairs, FOLDS, recipe | dict(steps=STEPS, seeds=[0]), tmp_path, 'cpu')

    process, folder = lab_training[name]
    assert process.wait() == 0
    lab = np.load(folder / 'seen.npz')
    assert Path(str(lab['nets'])) == recipe['nets'].parent
    assert str(lab['bank']) == built['hash']
    assert np.array_equal(torch.stack(Recording.seen['inputs']).numpy(), lab['inputs'])
    assert np.array_equal(torch.stack(Recording.seen['weights']).numpy(), lab['weights'])
    assert np.array_equal(torch.stack(Recording.seen['grads']).numpy(), lab['grads'])
    ours, theirs = (torch.load(f / 'net_fold0_seed0.pt', weights_only=False) for f in (tmp_path, folder))
    assert ours['weights'].keys() == theirs['weights'].keys()
    assert all(torch.equal(ours['weights'][k], theirs['weights'][k]) for k in theirs['weights'])
    assert (ours['mean'], ours['sd']) == (theirs['mean'], theirs['sd'])


def test_split_thresholds_equal_final_check():
    """On G's stored lesion-free subject maxima of the two-foot net, at the alarm share and at a lower share."""
    C = pytest.importorskip('lab.final_check')
    from lab.misalign_variance import SHARE
    assert CONFIG['alarm_share'] == SHARE
    stored = pd.read_csv(V2 / lab_variant(RECIPES['two_foot'])[1], keep_default_na=False)
    free = stored[stored.family == 'null'].groupby('subject')[['toe', 'body']].max()
    toe, body = free.toe.to_numpy(), free.body.to_numpy()
    for share in (CONFIG['alarm_share'], 0.2):
        assert split_thresholds(toe, body, share, C.TOE_SHARE, CONFIG['alarm_share']) == C.split_thresholds(toe, body, share)


def test_regional_pattern_is_a_bounded_smooth_field():
    """The field scales with the recipe's size, stays within the three components' limits, and below the toe rows varies
    only as the two slopes do: linearly along rows and along columns."""
    target = torch.zeros(64, 128, 48)
    field = T.regional_pattern(np.random.default_rng(0), target, 1.0)
    half = T.regional_pattern(np.random.default_rng(0), target, 0.5)
    assert torch.allclose(half, 0.5 * field, atol=1e-6)
    limit = T.REGION_C['toes'] + T.REGION_C['length'] / 2 + T.REGION_C['width'] / 2
    assert 0.5 * limit < field.abs().max() <= limit
    body = field[:, T.TOE_ROWS + 10 * T.TOE_EDGE_CELLS:]
    assert torch.diff(body, n=2, dim=1).abs().max() < 1e-3 and torch.diff(body, n=2, dim=2).abs().max() < 1e-5
    assert (field.flatten(1).abs().max(1).values == 0).sum() <= 3      # few feet draw none of the three components


def test_toe_sites_centre_hotspots_in_the_toe_rows(pairs):
    """With toe_sites 1 every hotspot of a foot peaks in its toe rows; with 0 the draws are the bank's as before."""
    pairs, scale = pairs
    feet = {k: v[:2] for k, v in pairs.items()}
    regions = np.array([alarm_region(m, r, EROSION_PX) for m, r in zip(feet['mask'], feet['ref_mask'])])
    toes = T.hotspot_bank(feet, scale[:2], regions, np.random.default_rng(0), 1.0).astype(np.float32)
    peak_rows = toes.reshape(*toes.shape[:2], -1).argmax(-1) // toes.shape[-1]
    assert (peak_rows < T.TOE_ROWS + 2).all()
    plain = T.hotspot_bank(feet, scale[:2], regions, np.random.default_rng(0)).astype(np.float32)
    plain_rows = plain.reshape(*plain.shape[:2], -1).argmax(-1) // plain.shape[-1]
    assert (plain_rows >= T.TOE_ROWS + 2).mean() > 0.5
