"""The learned alarm against its stored outputs and training draws.

Outputs on the saved nets are compared with the stored scores the reported tables read (V2 split_rows_*.csv, lesion_v3
net_*.csv), which were computed on cuda: the bar is 0.005, the CPU-cuda gap being 0.002 on outputs up to 15.

GPU training is not bit-reproducible, so training is not rerun. It is pinned on the CPU for fold 0, seed 0 over STEPS
steps by sha256: the hotspot bank, the input planes of every batch, the weights before every step and after the last,
and the loss gradient on the output map. That gradient is 2 w (output - rise) / sum(w) inside the alarm region and zero
outside it, so on equal outputs it pins each batch's inserted rise, loss weight w and region, which the weights alone
would not: AdamW's step barely depends on the gradient's scale. The hashes were recorded at commit 796607c, where the
same quantities equalled the path that trained the reported nets, array for array; they hold for the lock file's
torch on the CPU with PIN_THREADS threads, since the thread count changes the order of floating-point sums. The one
net's ('alarm') were recorded with the port of 2026-12-02, where they equalled the explore code that trained the reported
nets at seeds 0 and 1, with each mode's scaling; the stock pair's outputs and draws are pinned as before (CONFIG['stock']).
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import alarm.score as S
import alarm.train as T
import comparison.criteria as C
from alarm.net import READS_OTHER_FOOT, alarm_map, fold_alarm_map, foot_planes, mode_recipes, net_inputs, toe_body
from alarm.thresholds import split_thresholds
from data.inaoe import load
from layer.cells import FROZEN_V2, frozen_folds

ROOT = Path(__file__).parents[1]
RUNS = Path(__file__).resolve().parents[1] / 'runs'
V2 = RUNS / 'explore_2026-11-10/boundary_robustness/layer_v2'
LESION_V3 = RUNS / 'explore_2026-11-11/lesion_v3'
CONFIG = json.loads((ROOT / 'configs/alarm.json').read_text())
SAME = 0.005
FOLDS = frozen_folds()
STEPS = 3
PIN_THREADS = 4

# The nets with stored V2 scores: the stock pair's two recipes before the regional pattern and the toe sites
# were added, which is how those nets were trained, and the one-foot net with the other foot zeroed, read for outputs
# only, a sensitivity row of the results.
before_regional = lambda name, folder: {k: v for k, v in CONFIG['stock'][name].items() if k not in ('regional_pattern', 'toe_sites')} | dict(nets=V2 / folder / 'layer')
RECIPES = {'two_foot': before_regional('two_foot', 'layer_net_toe_tolerant'), 'one_foot': before_regional('one_foot', 'layer_net_pop_ref_camera_aug'),
           'one_foot_zeroed': dict(nets=V2 / 'layer_net_one_foot/layer', other_foot='zeroed', camera_augmentation=False, steps=6000, seeds=[0, 1, 2])}
STORED_SCORES = dict(two_foot='split_rows_toe_tolerant.csv', one_foot='split_rows_pop_ref_camera_aug.csv', one_foot_zeroed='split_rows_one_foot_trained.csv')
EXTERNAL = ['IAC_000', 'IAC_001']
READS = 8   # reads of an external capture's first target: its lesion-free read and lesions sharing its other foot


@pytest.fixture(scope='module')
def pairs():
    return load(FROZEN_V2)


@pytest.fixture(scope='module')
def inaoe(pairs):
    """One held-out diabetic foot from each of three folds, read as the stored V2 scores read it (V2 layer_cache, row 0)."""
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


def stored_region(mask, ref_mask, recipe):
    """The cells the stored scores were read on: the alarm region of training, before the layer's reading region."""
    return T.alarm_region(mask, ref_mask if recipe['other_foot'] in READS_OTHER_FOOT else mask)


def promoted_alarm(recipe):
    """(toe, body) of the promoted alarm on the recipe's saved nets, for a stack of reads of one target against one other
    foot, read by the given folds' nets (an INAOE foot: its own fold; an external capture: all five)."""
    nets, populations = S.recipe_nets(recipe, 'cpu')

    def score(folds, temp, mask, zone, ref_temp, ref_mask, cell_cm):
        if populations is None:
            maps = alarm_map([n for f in folds for n in nets[f]], foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe))
        else:
            maps = fold_alarm_map({f: nets[f] for f in folds}, {f: foot_planes(temp, mask, ref_temp, ref_mask, cell_cm, recipe, populations[f]) for f in folds})
        return [toe_body(o, stored_region(m, ref_mask, recipe), None if z.all() else z) for o, m, z in zip(maps, mask, zone)]

    return score


def promoted_scores(recipe, inaoe):
    """(toe, body) of each held-out lesion-free INAOE foot, read by its own fold's nets."""
    score = promoted_alarm(recipe)
    return np.array([score([fold], temp, mask, np.ones_like(mask), ref_temp, ref_mask, cell_cm)[0] for temp, mask, ref_temp, ref_mask, cell_cm, fold in inaoe.values()])


@pytest.mark.parametrize('name', RECIPES)
def test_alarm_outputs_equal_the_stored_scores(name, inaoe):
    recipe = RECIPES[name]
    free = promoted_scores(recipe, inaoe)
    stored = pd.read_csv(V2 / STORED_SCORES[name], keep_default_na=False)
    stored = stored[stored.family == 'null'].set_index('foot').loc[list(inaoe), ['toe', 'body']].to_numpy(float)
    assert np.abs(free - stored).max() <= SAME


@pytest.mark.parametrize('name', RECIPES)
def test_alarm_outputs_equal_lesion_v3(name, inaoe, external):
    """The INAOE feet read on the trimmed-outline path (lesion_v3 cache, row 0) and the external reads, against
    lesion_v3's net scores for the recipe's nets."""
    recipe = RECIPES[name]
    if recipe['other_foot'] == 'population':
        pytest.skip('lesion_v3 has no population-reference scorer')
    table = pd.read_csv(LESION_V3 / S.table_name(recipe)).set_index(['dataset', 'foot', 'cache_row'])
    score = promoted_alarm(recipe)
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



@pytest.mark.parametrize('mode', ['two_foot', 'one_foot'])
def test_live_modes_equal_the_reported_tables(mode):
    """The one net's two modes, scored on the CPU by alarm.score with configs/alarm.json as it stands, against the tables
    the reported results read (comparison.criteria.TABLES), which were scored on cuda with TF32 off, where the CPU-cuda
    gap is about 1e-5: one INAOE foot, read by its own fold's nets, and one IAC capture, read by all fifteen. Where two
    cells tie within that gap the peak lands on either (IAC capture 0, read 9: body peak 5.02 cm on cuda, 5.10 on the
    CPU), so a peak is compared as the located credit it gives."""
    recipe = mode_recipes(CONFIG)[mode]
    key = ['dataset', 'foot', 'cache_row']
    scored = S.score(C.TABLES, recipe, 'cpu', feet={('INAOE', 7), ('IAC', 0)}).set_index(key)
    stored = pd.read_csv(C.TABLES / S.table_name(recipe)).set_index(key).loc[scored.index]
    values = ['toe', 'body', 'toe_foot', 'body_foot']
    peaks = ['toe_peak_cm', 'body_peak_cm']
    np.testing.assert_allclose(scored[values].to_numpy(float), stored[values].to_numpy(float), atol=1e-4, equal_nan=True)
    assert np.array_equal(scored[peaks].to_numpy(float) <= C.LOCATED_CM, stored[peaks].to_numpy(float) <= C.LOCATED_CM)

def test_net_inputs_remove_the_mean_of_each_foot(inaoe, external):
    """The target's plane of every read has zero mean over the target's valid cells, so warming the whole sole by the same
    amount leaves the model's inputs as they were."""
    reads = [(temp, mask, ref_temp, ref_mask, cell_cm) for temp, mask, ref_temp, ref_mask, cell_cm, _ in inaoe.values()]
    reads += [(temp, mask, ref_temp, ref_mask, cell_cm) for _, temp, mask, _, ref_temp, ref_mask, cell_cm in external.values()]
    tensor = lambda v: torch.tensor(np.asarray(v, np.float32))
    for temp, mask, ref_temp, ref_mask, cell_cm in reads:
        n = len(temp)
        planes, warmed = [net_inputs(tensor(t), tensor(mask).bool(), tensor(np.repeat(ref_temp[None], n, 0)), tensor(np.repeat(ref_mask[None], n, 0)).bool(),
                                     tensor(np.full(n, cell_cm[0])), tensor(np.full(n, cell_cm[1]))) for t in (temp, temp + 2 * mask)]
        deviation_mean = (planes[:, 0] * planes[:, 1]).sum((-2, -1)) / planes[:, 1].sum((-2, -1))
        assert deviation_mean.abs().max() < 1e-4
        assert (warmed - planes).abs().max() < 1e-4


# sha256 of fold 0, seed 0's three CPU steps of the alarm, read in its two modes, and under each recipe of the stock pair,
# with and without the regional pattern and the toe sites, as the stored V2 nets were trained.
TRAINING = {
    'alarm': dict(bank='93fae84fc4f4055294edb5822be846c4cac0c38204e28094533f3adac02459c5',
        inputs='24be332dc3da19c1b4dd57713947f0d4f461e1fd20314466e60b1ae09edf0388',
        weights='2f5bdbbbba6704ca32e1391c5467b9f8c91485527c9279d7289b2299df77dbb0',
        grads='77a81562ce0bb84d923a9b706cf1ca3c2242d688295da06b3e69be87cf6ed444',
        final='1176bd570925b19f9259c344fd4b02e33ae17bc039fd973bdd5770111b29a6a5',
        scaling=[(0.20721790194511414, 0.29480311274528503), (0.20990179479122162, 0.3032006323337555)]),
    'two_foot': dict(bank='93fae84fc4f4055294edb5822be846c4cac0c38204e28094533f3adac02459c5',
        inputs='8f587cef398e8d943d4a3299ac2c64fb23c245c1735e218b5c375e6ff98f305d',
        weights='8ff866044b88e387795574d1a26acb4469acafde53ca7043d7e75825bab41c50',
        grads='d9a2895ba6b4f3a483bb0ff609effbcffce1b8cca71bd9f543e103db40371569',
        final='d97795d872ede471afce7134c86c4b1eb79abe901aebd6b9f83f7261ec192c16', scaling=[(0.270342618227005, 0.13545958697795868)]),
    'one_foot': dict(bank='93fae84fc4f4055294edb5822be846c4cac0c38204e28094533f3adac02459c5',
        inputs='debcfe8d8acc2f61705dcbe2bd0df4948fef7f18279b36cad6e12b196fbd979b',
        weights='af65412374bc8980a6cb52c8170a969fbe3932fd4027e47cfdae0619a6feec8c',
        grads='a6e098651aef50cf8180ce4bdc03259df91a6d40251cf13c47f0bdddee036596',
        final='f4012abbd977a72987cdac997983414a9805ca65ac7dcc52071cd2be4390319f', scaling=[(0.24557989835739136, 0.19038334488868713)]),
    'two_foot_before_regional': dict(bank='9d577d392598046c176e802ba2370bf937760d62cd001226627aba637635080d',
        inputs='3fd1a6167055b1b4d5f03ae6a814a3e91371ba187796dce5f3c9f9dd6b1ccad8',
        weights='3c5adf8617def089f7640a4749119d2a4990a79a7a6a07e46958663fb5fb7553',
        grads='2fea8c7aca1fbf0dc7b32378cc2529f19b434ac25e07340731f1c83e42205853',
        final='c5528520df23090b5059ef6414a8bec876661c125de79dc7aa6d205a458924f8', scaling=[(0.18243888020515442, 0.11440369486808777)]),
    'one_foot_before_regional': dict(bank='9d577d392598046c176e802ba2370bf937760d62cd001226627aba637635080d',
        inputs='916971b882edf29b2027c493e97a7cfdd3634fc8252244db55146b53951e4e8d',
        weights='14f77073550bfaf5e474b3e5e83f7cfa7000f0bad0df68acc1d3796443745552',
        grads='3944b59fdc0bda46581c1a0dbaf3e896abfce4f961ea6a9b6eac2d2a2f534247',
        final='75e50600fee4c6f7f33ab28c29e6f51aa6cf65378198acc16a56ad0c35d6147f', scaling=[(0.24902072548866272, 0.13452863693237305)]),
}
sha = lambda array: hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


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
def banks():
    """The hotspot bank of each toe_sites, with the generator's state after drawing it. Every recipe starts fold 0, seed 0
    from the same generator state, so recipes that share toe_sites draw the same bank."""
    return {}


@pytest.fixture
def pin_threads():
    threads = torch.get_num_threads()
    torch.set_num_threads(PIN_THREADS)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize('name', TRAINING)
def test_training_draws_and_weights(name, pairs, banks, pin_threads, monkeypatch, tmp_path):
    if name == 'alarm':
        modes = mode_recipes(CONFIG)
        recipe, saved = modes['two_foot'], {tmp_path / mode: read for mode, read in modes.items()}
    else:
        recipe = CONFIG['stock'][name.removesuffix('_before_regional')]
        if name.endswith('_before_regional'):
            recipe = {k: v for k, v in recipe.items() if k not in ('regional_pattern', 'toe_sites')}
        saved = {tmp_path: recipe}
    for folder in saved:
        folder.mkdir(exist_ok=True)
    hotspot_bank, seen = T.hotspot_bank, {}

    def cached_bank(pairs, scale, regions, rng, toe_sites):
        if toe_sites not in banks:
            banks[toe_sites] = hotspot_bank(pairs, scale, regions, rng, toe_sites), rng.bit_generator.state
        bank, state = banks[toe_sites]
        rng.bit_generator.state = state
        seen['bank'] = sha(bank)
        return bank

    monkeypatch.setattr(T, 'UNet', Recording)
    monkeypatch.setattr(T, 'hotspot_bank', cached_bank)
    monkeypatch.setattr(Recording, 'seen', dict(inputs=[], weights=[], grads=[]))
    T.fit_fold(0, *pairs, FOLDS, recipe | dict(steps=STEPS, seeds=[0]), saved, 'cpu')

    nets = [torch.load(folder / 'net_fold0_seed0.pt', weights_only=False) for folder in saved]
    seen |= {k: sha(torch.stack(v).numpy()) for k, v in Recording.seen.items()}
    seen |= dict(final=sha(torch.cat([w.flatten().float() for w in nets[0]['weights'].values()]).numpy()),
                 scaling=[(float(net['mean']), float(net['sd'])) for net in nets])
    assert seen == TRAINING[name]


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
    regions = np.array([T.alarm_region(m, r) for m, r in zip(feet['mask'], feet['ref_mask'])])
    toes = T.hotspot_bank(feet, scale[:2], regions, np.random.default_rng(0), 1.0).astype(np.float32)
    peak_rows = toes.reshape(*toes.shape[:2], -1).argmax(-1) // toes.shape[-1]
    assert (peak_rows < T.TOE_ROWS + 2).all()
    plain = T.hotspot_bank(feet, scale[:2], regions, np.random.default_rng(0)).astype(np.float32)
    plain_rows = plain.reshape(*plain.shape[:2], -1).argmax(-1) // plain.shape[-1]
    assert (plain_rows >= T.TOE_ROWS + 2).mean() > 0.5


def test_split_thresholds_with_fewer_toes_than_the_toe_count():
    """Most units toe-amputated (toe output -inf), fewer units with toes than the toe count asks for: every unit with
    toes alarms on the toe output and the body output fills the rest of the budget."""
    toe = np.array([-np.inf] * 8 + [1.0, 2.0])
    body = np.arange(10.0)
    t, b = split_thresholds(toe, body, 0.5, 0.4, 0.5)     # budget 5 units, toe count 4 against 2 units with toes
    assert t == 1.0 and b == 5.0 and ((toe >= t) | (body >= b)).sum() == 5
