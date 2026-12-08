"""Where in the model a lesion's information comes from and where it is represented, in each of its two readings, on INAOE's
people with diabetes and the lesions of the six conditions at RISE.

  input            the share of the output that each temperature input carries, by integrated gradients from the same inputs
                   without contrast: at the largest output inside a lesion of each condition, and at the largest output of a
                   lesion-free foot, where its false alarm would sit
  response         how much the output at a cell changes with the temperature of the foot's skin, by its distance from the cell and as a
                   map around it
  located_without  the share of pre-ulcerative lesions located once one part of the model is taken away, the thresholds set again: a skip
                   connection at its mean over lesion-free feet, the lesion-free reference at its mean over the foot, or the
                   person's other foot at the mean of lesion-free feet
  separation       how well the features of one level of the U-Net, with the cell's position, tell the largest output at a
                   condition's lesions from the largest outputs of lesion-free feet (AUC of a ridge probe held out by person),
                   and how well the output itself does, for one seed net, since the features of two nets do not correspond
  channels         how well a single channel of each level tells the two apart at pre-ulcerative lesions: quantiles over the channels

The input and the separation read lesions drawn by their weights, without those that have no cell in the reading region.

Writes results/internals.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.interpretability.internals
"""
import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

from alarm.net import D, D_VALID, P_MEAN, P_SD, R, R_VALID, READINGS, alarm_map, foot_mean, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets, foot_scores
from comparison import criteria as C
from data.layer.cells import inaoe_pairs, person_folds
from data.sets.inaoe import N_FOLDS, REPORTED
from lesions.planting.build import CONDITIONS, RISE, main_reads, stored_cells, stored_reads

RESULTS = Path('results/internals.json')
SEED = 20261203

TEMPERATURES = {'own foot': D, 'other foot': R, 'lesion-free mean': P_MEAN, 'lesion-free SD': P_SD}      # the input planes that hold them

LESION_FREE = 'lesion-free'
PATH_STEPS = 32                                    # of the integrated gradients
CELLS_PER_FOOT = 30                                # of the response
RINGS_CM = np.arange(0, 10.5, 0.5)
MAP_CM = np.linspace(-6, 6, 49)                    # the edges of the squares of the response's map, along the foot and across it

SKIPS = ['full resolution', 'half', 'quarter']     # the resolutions a skip connection joins
LEVELS = [*(f'encoder, {s}' for s in [*SKIPS, 'eighth']), *(f'decoder, {s}' for s in SKIPS[::-1])]      # net.down, then net.up
SKIPS_OF = {f'skip, {s}': [level] for level, s in enumerate(SKIPS)} | {'all skips': [0, 1, 2]}
PARTS = dict(two_foot=['nothing', *SKIPS_OF, 'lesion-free reference', "person's other foot"],
             one_foot=['nothing', *SKIPS_OF, 'lesion-free reference'])

LESIONS_PER_FOOT = 4                               # of each condition, whose features are read
FREE_PEAKS, PEAKS_APART_CM = 5, 2.0                # cells read on a lesion-free foot
PERSON_GROUPS = 5                                  # the probe's held-out groups of one fold's people
PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]          # per training cell
CHANNEL_QUANTILES = [0.05, 0.25, 0.5, 0.75, 0.95, 1]
SD_FLOOR = 0.1                                     # a feature's SD is at least this share of the features' median SD


def read_planes(cells, population, reading):
    """The model's input planes of one foot's reads, and the cells read for each: of its lesion's zone, or of the whole foot when it is
    lesion-free."""
    ref_mask, recipe = cells['ref_mask'][0], READINGS[reading]
    planes = foot_planes(cells['temp'], cells['mask'], cells['ref_temp'][0], ref_mask, cells['cm'][0], population, recipe)
    return planes, np.stack([scored_region(mask, ref_mask, recipe['reads_other_foot']) for mask in cells['mask']]) & cells['zone']


def without_contrast(planes, plane):
    """One input plane at its mean over the target's valid cells."""
    valid = planes[:, D_VALID]
    return foot_mean(planes[:, plane], valid) * valid


def scaled_output(nets, planes):
    """The model's output on planes that carry gradients: alarm.net.alarm_map keeps none."""
    return sum((net(planes)[0] - mean) / sd for net, mean, sd in nets) / len(nets)


def drawn_lesions(directory, count):
    """{foot: (its lesion-free read's cache row, up to `count` lesions of each condition at RISE, drawn by their weights: {condition: cache
    rows})}."""
    rows, rng = stored_reads(directory), np.random.default_rng(SEED)
    rows, out = rows[rows.dataset == 'INAOE'], {}
    for foot, reads in rows.groupby('foot'):
        of_condition = {}
        for condition in CONDITIONS:
            part = reads[(reads.condition == condition) & (reads.rise_c == RISE)]
            of_condition[condition] = rng.choice(part.cache_row, min(count, len(part)), replace=False, p=part.weight / part.weight.sum()) if len(part) else []
        out[int(foot)] = int(reads.cache_row[reads.read == 'free'].iloc[0]), of_condition
    return out


def each_read(directory, count, populations, reading, folds=range(N_FOLDS)):
    """(foot, its fold, the lesion's condition or LESION_FREE, input planes, the cells read, cell size) of every read of drawn_lesions with a
    cell in the reading region."""
    for foot, (free, of_condition) in drawn_lesions(directory, count).items():
        fold = person_folds()[foot]
        if fold not in folds:
            continue
        labels = [LESION_FREE, *(condition for condition, reads in of_condition.items() for _ in reads)]
        reads = [free, *(int(row) for rows in of_condition.values() for row in rows)]
        cells = stored_cells(directory, foot, reads=reads)
        planes, zones = read_planes(cells, populations[fold], reading)
        for k in np.flatnonzero(zones.any((1, 2))):
            yield foot, fold, labels[k], planes[[k]], zones[k], cells['cm'][0]


# input

def input_shares(nets, planes, cell):
    """Each temperature input's share of the integrated gradients of the output at a cell, along the straight path from the
    same planes without contrast."""
    start = planes.clone()
    start[:, [D, R, P_MEAN]] = 0       # deviations from a foot's mean
    start[:, P_SD] = without_contrast(planes, P_SD)
    steps = ((torch.arange(PATH_STEPS) + 0.5) / PATH_STEPS)[:, None, None, None]
    path = (start + steps * (planes - start)).requires_grad_(True)
    gradient, = torch.autograd.grad(scaled_output(nets, path)[(slice(None), *cell)].sum(), path)
    carried = (gradient.mean(0) * (planes - start)[0]).sum((-2, -1)).abs()[list(TEMPERATURES.values())]
    return (carried / carried.sum()).double().numpy()


def input_reads(directory, reading, fold):
    """One row per read of a fold's feet: its label and each input's share of its largest output."""
    (nets, populations), out = fold_nets(WEIGHTS / reading, 'cpu'), []
    for _, _, label, planes, zone, cm in each_read(directory, 1, populations, reading, [fold]):
        peak, = largest_outputs(alarm_map(nets[fold], planes)[0], zone, cm, 1)
        out.append(dict(label=label) | dict(zip(TEMPERATURES, input_shares(nets[fold], planes, peak))))
    return pd.DataFrame(out)


# response

def skin_gradient(output, planes):
    """The gradient of one output to the foot's temperatures: D holds their differences from the foot's mean, which a warmer cell raises."""
    gradient, = torch.autograd.grad(output, planes, retain_graph=True)
    gradient, valid = gradient[:, D] * planes[:, D_VALID], planes[:, D_VALID]
    return (gradient - foot_mean(gradient, valid) * valid)[0].numpy(force=True)


def response_readout(directory, reading):
    """The change of the output at a cell, to first order, when all of the foot's skin at a distance from it is 1 degC warmer, and when 1 cm2 of it
    is at a place around it (toe side first, medial side first): the means over sampled cells of the scored region of every lesion-free foot."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    rng, by_distance, change, area = np.random.default_rng(SEED), [], *np.zeros((2, len(MAP_CM) - 1, len(MAP_CM) - 1))
    for foot, reads in main_reads(stored_reads(directory)).items():
        cells, fold = stored_cells(directory, foot, reads=reads[:1]), person_folds()[foot]
        planes, (region,) = read_planes(cells, populations[fold], reading)
        planes.requires_grad_(True)
        output = scaled_output(nets[fold], planes)[0]
        valid, cm, grid = cells['mask'][0], cells['cm'][0], np.indices(cells['mask'][0].shape)
        for cell in rng.choice(np.argwhere(region), CELLS_PER_FOOT, replace=False):
            gradient = skin_gradient(output[tuple(cell)], planes)
            along, across = (grid[0] - cell[0]) * cm[0], (grid[1] - cell[1]) * cm[1]
            distance, at = np.hypot(along, across), (along[valid], across[valid])
            change += np.histogram2d(*at, bins=MAP_CM, weights=gradient[valid])[0]
            area += np.histogram2d(*at, bins=MAP_CM)[0] * cm[0] * cm[1]
            rings = [valid & (low <= distance) & (distance < high) for low, high in zip(RINGS_CM, RINGS_CM[1:])]
            by_distance.append([gradient[ring].sum() for ring in rings])
    of_rings = {f'{low:g}-{high:g}': value for low, high, value in zip(RINGS_CM, RINGS_CM[1:], np.mean(by_distance, 0))}
    return dict(change_by_distance_cm=of_rings, change_per_cm2=[' '.join(f'{value:.4f}' for value in row) for row in change / np.maximum(area, 1e-9)])


# located without a part

def block_outputs(net, planes):
    """(the output of every block of the net, in the order of LEVELS; the net's output)."""
    outputs = []
    hooks = [block.register_forward_hook(lambda block, inputs, output: outputs.append(output)) for block in [*net.down, *net.up]]
    with torch.no_grad():
        output = net(planes)[0]
    for hook in hooks:
        hook.remove()
    return outputs, output


def skip_at(mean):
    """A decoder block's input with the skip connection, its last channels, at their means."""
    def replaced(block, inputs):
        joined = inputs[0].clone()
        joined[:, -len(mean):] = mean[:, None, None]
        return joined
    return replaced


def reference_without_contrast(net, inputs):
    planes = inputs[0].clone()
    for plane in (P_MEAN, P_SD):
        planes[:, plane] = without_contrast(planes, plane)
    return planes


def other_foot_at(lesion_free_mean):
    def replaced(net, inputs):
        planes = inputs[0].clone()
        planes[:, R] = lesion_free_mean * planes[:, R_VALID]
        return planes
    return replaced


def take_away(part, net, lesion_free, lesion_free_mean):
    """Changes what the net, or one of its decoder blocks, reads on every later call."""
    if part in SKIPS_OF:
        encoded = block_outputs(net, lesion_free)[0]
        for level in SKIPS_OF[part]:
            net.up[len(SKIPS) - 1 - level].register_forward_pre_hook(skip_at(encoded[level].mean((0, 2, 3))))
    if part == 'lesion-free reference':
        net.register_forward_pre_hook(reference_without_contrast)
    if part == "person's other foot":
        net.register_forward_pre_hook(other_foot_at(lesion_free_mean))


def located_without(directory, reading, part):
    """The share of lesions located with one part of every net taken away, the thresholds set on its own lesion-free
    readings."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    reads = main_reads(stored_reads(directory))
    feet = {foot: stored_cells(directory, foot, reads=rows) for foot, rows in reads.items()}
    for fold in nets:
        of_fold = [foot for foot in reads if person_folds()[foot] == fold]
        lesion_free = torch.cat([read_planes(feet[foot], populations[fold], reading)[0][:1] for foot in of_fold])
        for net, _, _ in nets[fold]:
            take_away(part, net, lesion_free, populations[fold][0])

    scores = []
    for foot, rows in reads.items():
        outputs = foot_scores(feet[foot], [person_folds()[foot]], nets, populations, reading, 'cpu')
        scores.append(outputs.assign(dataset='INAOE', foot=foot, cache_row=rows))
    table = C.tables(directory)
    table = table.drop(columns=[reading, f'{reading}_cm']).merge(pd.concat(scores), on=C.KEY)
    lesions = C.lesion_reads(table)
    return C.located_share(C.located_by(C.free_units(table), lesions, [reading])[reading], lesions)


# separation

def largest_outputs(output, region, cm, count):
    """The cells of the count largest outputs over the region, each at least PEAKS_APART_CM from the ones before."""
    grid, values, peaks = np.indices(output.shape), np.where(region, output, -np.inf), []
    for _ in range(count):
        peak = np.unravel_index(values.argmax(), values.shape)
        peaks.append(peak)
        values[np.hypot((grid[0] - peak[0]) * cm[0], (grid[1] - peak[1]) * cm[1]) < PEAKS_APART_CM] = -np.inf
    return peaks


def person_groups():
    """The probe's group of each foot's person."""
    return np.unique(inaoe_pairs()[0]['subject'], return_inverse=True)[1] % PERSON_GROUPS


def position_features(row, col, shape):
    y, x = row / shape[0], col / shape[1]
    return np.array([y, x, y ** 2, x ** 2, y * x])


def peak_cells(directory, reading, folds=range(N_FOLDS)):
    """One row per lesion's largest output and per largest output of a lesion-free foot: fold, the person's group, the lesion's
    condition, the output, the cell's position, and each level's features there, all of the first seed net of the foot's fold."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    groups, out = person_groups(), []
    for foot, fold, label, planes, zone, cm in each_read(directory, LESIONS_PER_FOOT, populations, reading, folds):
        net, mean, sd = nets[fold][0]
        levels, output = block_outputs(net, planes)
        output = ((output[0] - mean) / sd).numpy()
        for row, col in largest_outputs(output, zone, cm, FREE_PEAKS if label == LESION_FREE else 1):
            at = [level[0, :, row * level.shape[2] // output.shape[0], col * level.shape[3] // output.shape[1]].numpy() for level in levels]
            out.append(dict(fold=fold, group=groups[foot], label=label, output=output[row, col], position=position_features(row, col, output.shape)) | dict(zip(LEVELS, at)))
    return pd.DataFrame(out)


def auc(score, lesion):
    return mannwhitneyu(score[lesion], score[~lesion]).statistic / (lesion.sum() * (~lesion).sum())


def ridge(features, lesion, penalty):
    features = np.c_[features, np.ones(len(features))]
    return np.linalg.solve(features.T @ features + penalty * len(features) * np.eye(features.shape[1]), features.T @ np.where(lesion, 1.0, -1.0))


def fitted_probe(features, lesion, group, held_out):
    """The ridge probe that scores cells by their features, fitted without one group of people, its penalty chosen on another."""
    training, choice = group != held_out, group == (held_out + 1) % PERSON_GROUPS
    mean, sd = features[training].mean(0), features[training].std(0)
    standardized = lambda cells: (cells - mean) / np.maximum(sd, SD_FLOOR * np.median(sd))
    score = lambda z, weights: np.c_[z, np.ones(len(z))] @ weights
    z, fitted = standardized(features), training & ~choice
    penalty = max(PENALTIES, key=lambda p: auc(score(z[choice], ridge(z[fitted], lesion[fitted], p)), lesion[choice]))
    weights = ridge(z[training], lesion[training], penalty)
    return lambda cells: score(standardized(cells), weights)


def probe(features, lesion, group):
    """A ridge probe's score of each cell, fitted on the other groups of people."""
    scores = np.zeros(len(lesion))
    for held_out in range(PERSON_GROUPS):
        test = group == held_out
        scores[test] = fitted_probe(features, lesion, group, held_out)(features[test])
    return scores


def separation_readout(directory, reading):
    """{condition: the AUC of the output, of a probe of the cell's place alone and of each level's probe, which reads the place and the features},
    the mean over the folds' nets weighted by their cells."""
    cells, out = peak_cells(directory, reading), {}
    for condition in CONDITIONS:
        folds = [part for _, part in cells[cells.label.isin([condition, LESION_FREE])].groupby('fold')]
        lesion = lambda part: (part.label == condition).to_numpy()
        mean_auc = lambda score: np.average([auc(score(part), lesion(part)) for part in folds], weights=[len(part) for part in folds])
        of_place = lambda part: probe(np.stack(part.position), lesion(part), part.group.to_numpy())
        of_level = lambda part, level: probe(np.c_[np.stack(part.position), np.stack(part[level])], lesion(part), part.group.to_numpy())
        out[condition] = dict(output=mean_auc(lambda part: part.output.to_numpy()), place=mean_auc(of_place)) | {level: mean_auc(partial(of_level, level=level)) for level in LEVELS}
    return out


def channel_readout(directory, reading, condition='pre_ulcer'):
    """{level: {quantile: the AUC, at least 0.5, of one channel's value alone}} over the channels of the folds' nets."""
    cells, aucs = peak_cells(directory, reading), {level: [] for level in LEVELS}
    for _, part in cells[cells.label.isin([condition, LESION_FREE])].groupby('fold'):
        lesion = (part.label == condition).to_numpy()
        for level in LEVELS:
            aucs[level] += [max(value, 1 - value) for value in (auc(channel, lesion) for channel in np.stack(part[level]).T)]
    return {level: {f'{q:g}': np.quantile(values, q) for q in CHANNEL_QUANTILES} for level, values in aucs.items()}


def level_maps(directory, reading, foot, planes, condition='pre_ulcer'):
    """What each level of the foot's net holds for a lesion of a condition at every cell of one read of the foot: the level's probe, fitted on
    other people, in SDs over the cells of the foot."""
    fold, held_out = person_folds()[foot], person_groups()[foot]
    cells = peak_cells(directory, reading, [fold])
    cells = cells[cells.label.isin([condition, LESION_FREE])]
    (net, _, _), valid = fold_nets(WEIGHTS / reading, 'cpu')[0][fold][0], planes[0, D_VALID].numpy() > 0
    rows, cols = np.indices(valid.shape)
    position = np.stack(position_features(rows.ravel(), cols.ravel(), valid.shape), 1)
    out = {}
    for level, features in zip(LEVELS, block_outputs(net, planes)[0]):
        held = features[0].numpy()[:, rows.ravel() * features.shape[2] // len(rows), cols.ravel() * features.shape[3] // cols.shape[1]].T
        score = fitted_probe(np.c_[np.stack(cells.position), np.stack(cells[level])], (cells.label == condition).to_numpy(), cells.group.to_numpy(), held_out)
        values = score(np.c_[position, held]).reshape(valid.shape)
        out[level] = (values - values[valid].mean()) / values[valid].std()
    return out


def computed(directory, task):
    readout, *arguments = task
    return readout(directory, *arguments)


def internal_readouts(directory, workers=6):
    tasks = [(input_reads, reading, fold) for reading in READINGS for fold in range(N_FOLDS)]
    tasks += [(readout, reading) for reading in READINGS for readout in (response_readout, separation_readout, channel_readout)]
    tasks += [(located_without, reading, part) for reading in READINGS for part in PARTS[reading]]
    with get_context('spawn').Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:      # autograd does not run in a fork
        done = dict(zip(tasks, pool.imap(partial(computed, directory), tasks)))
    shares = lambda reading: pd.concat([done[input_reads, reading, fold] for fold in range(N_FOLDS)]).groupby('label', sort=False).mean().to_dict('index')
    return C.plain({reading: dict(input=shares(reading), response=done[response_readout, reading], separation=done[separation_readout, reading], channels=done[channel_readout, reading],
                                  located_without={part: done[located_without, reading, part] for part in PARTS[reading]}) for reading in READINGS})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(internal_readouts(REPORTED / 'test'), indent=1) + '\n')
    print('wrote', RESULTS)
