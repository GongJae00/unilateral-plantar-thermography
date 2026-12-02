"""Where in the model a lesion's information comes from and where it is represented, in each of its two readings, on INAOE's
people with diabetes and the lesions at RISE.

  input            the share of the output that each temperature input carries, by integrated gradients from the same inputs
                   without contrast: at the largest output inside a lesion, and at the largest output of a lesion-free foot,
                   where its false alarm would sit
  response         the gradient of the output with respect to the foot's own temperature, by distance from the cell that is
                   read: positive inside a spot and negative in the ring of skin around it. With both feet, also the share of
                   a small rise that the same rise at the mirrored place takes back
  located_without  the share of lesions located once one part of the model is taken away, the thresholds set again: a skip
                   connection at its mean over lesion-free feet, the lesion-free reference at its mean over the foot, or the
                   person's other foot at the mean of lesion-free feet
  separation       how well the features of one level of the U-Net, with the cell's position, tell a lesion's largest output
                   from the largest outputs of lesion-free feet (AUC of a ridge probe held out by person), and how well the
                   output itself does, for one seed net, since the features of two nets do not correspond

The input and the separation leave out the few lesions, most of them on the lesser toes, with no cell in the reading region.

Writes results/internals.json:
    OMP_NUM_THREADS=1 uv run python -m comparison.internals
"""
import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

from alarm.net import OTHER_FOOT, READINGS, alarm_map, foot_planes, scored_region
from alarm.score import WEIGHTS, fold_nets, foot_scores
from comparison import criteria as C
from data.inaoe import REPORTED
from layer.cells import inaoe_pairs, person_folds
from lesions.build import main_reads, stored_cells, stored_reads

RESULTS = Path('results/internals.json')
SEED = 20261203

OWN, VALID, REFERENCE = 0, 1, [4, 5]               # input planes (alarm.net.alarm_planes), beside OTHER_FOOT
OTHER, OTHER_VALID = OTHER_FOOT
TEMPERATURES = {'own foot': OWN, 'other foot': OTHER, 'lesion-free mean': REFERENCE[0], 'lesion-free SD': REFERENCE[1]}

PATH_STEPS = 32                                    # of the integrated gradients
LESIONS_PER_FOOT = 2
CELLS_PER_FOOT = 30                                # of the response
SMALL_RISE_FWHM_CM = 1.5
RINGS_CM = np.arange(0, 6.5, 0.5)

SKIPS = ['full resolution', 'half', 'quarter']     # the resolutions a skip connection joins
LEVELS = [*(f'encoder, {s}' for s in [*SKIPS, 'eighth']), *(f'decoder, {s}' for s in SKIPS[::-1])]      # net.down, then net.up
SKIPS_OF = {f'skip, {s}': [level] for level, s in enumerate(SKIPS)} | {'all skips': [0, 1, 2]}
PARTS = dict(two_foot=['nothing', *SKIPS_OF, 'lesion-free reference', "person's other foot"],
             one_foot=['nothing', *SKIPS_OF, 'lesion-free reference'])

FREE_PEAKS, PEAKS_APART_CM = 5, 2.0                # cells read on a lesion-free foot
PERSON_GROUPS = 5                                  # the probe's held-out groups of one fold's people
PENALTIES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]          # per training cell
SD_FLOOR = 0.1                                     # a feature's SD is at least this share of the features' median SD


def read_planes(cells, reads, population, reading):
    """The model's input planes of some reads of one foot, and the cells read for each: of its lesion's zone, or of the whole
    foot when it is lesion-free."""
    masks, ref_mask, recipe = cells['mask'][reads], cells['ref_mask'][0], READINGS[reading]
    planes = foot_planes(cells['temp'][reads], masks, cells['ref_temp'][0], ref_mask, cells['cm'][reads[0]], population, recipe)
    return planes, np.stack([scored_region(mask, ref_mask, recipe['reads_other_foot']) for mask in masks]) & cells['zone'][reads]


def without_contrast(planes, plane):
    """One input plane at its mean over the target's valid cells."""
    valid = planes[:, VALID]
    return (planes[:, plane] * valid).sum((-2, -1), keepdim=True) / valid.sum((-2, -1), keepdim=True) * valid


def scaled_output(nets, planes):
    """The model's output on planes that carry gradients: alarm.net.alarm_map keeps none."""
    return sum((net(planes)[0] - mean) / sd for net, mean, sd in nets) / len(nets)


# input

def input_shares(nets, planes, cell):
    """Each temperature input's share of the integrated gradients of the output at a cell, along the straight path from the
    same planes without contrast."""
    start = planes.clone()
    start[:, [OWN, OTHER, REFERENCE[0]]] = 0       # deviations from a foot's mean
    start[:, REFERENCE[1]] = without_contrast(planes, REFERENCE[1])
    steps = ((torch.arange(PATH_STEPS) + 0.5) / PATH_STEPS)[:, None, None, None]
    path = (start + steps * (planes - start)).requires_grad_(True)
    gradient, = torch.autograd.grad(scaled_output(nets, path)[(slice(None), *cell)].sum(), path)
    carried = (gradient.mean(0) * (planes - start)[0]).sum((-2, -1)).abs()[list(TEMPERATURES.values())]
    return (carried / carried.sum()).numpy()


def input_readout(directory, reading):
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    rng, shares = np.random.default_rng(SEED), {'lesion': [], 'lesion-free foot': []}
    for foot, reads in main_reads(stored_reads(directory)).items():
        cells, fold = stored_cells(directory, foot), person_folds()[foot]
        planes, zones = read_planes(cells, reads, populations[fold], reading)
        lesions = 1 + np.flatnonzero(zones[1:].any((1, 2)))
        for k in [0, *rng.choice(lesions, LESIONS_PER_FOOT, replace=False)]:
            output = alarm_map(nets[fold], planes[[k]])[0]
            peak = np.unravel_index(np.where(zones[k], output, -np.inf).argmax(), output.shape)
            shares['lesion' if k else 'lesion-free foot'].append(input_shares(nets[fold], planes[[k]], peak))
    return {at: dict(zip(TEMPERATURES, np.mean(values, 0))) for at, values in shares.items()}


# response

def response_readout(directory, reading):
    """The gradient per cell and degC, the mean over sampled cells of the scored region of every lesion-free foot, and the
    quartiles of the share taken back by the other foot."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    rng, by_distance, taken_back = np.random.default_rng(SEED), [], []
    for foot, reads in main_reads(stored_reads(directory)).items():
        cells, fold = stored_cells(directory, foot), person_folds()[foot]
        planes, (region,) = read_planes(cells, reads[:1], populations[fold], reading)
        planes.requires_grad_(True)
        output = scaled_output(nets[fold], planes)[0]
        valid, other_valid, cm = cells['mask'][reads[0]], cells['ref_mask'][0], cells['cm'][reads[0]]
        grid = np.indices(valid.shape)
        for cell in rng.choice(np.argwhere(region), CELLS_PER_FOOT, replace=False):
            gradient = torch.autograd.grad(output[tuple(cell)], planes, retain_graph=True)[0][0].numpy()
            distance = np.hypot((grid[0] - cell[0]) * cm[0], (grid[1] - cell[1]) * cm[1])
            rings = [valid & (low <= distance) & (distance < high) for low, high in zip(RINGS_CM, RINGS_CM[1:])]
            by_distance.append([gradient[OWN][ring].mean() if ring.any() else np.nan for ring in rings])
            rise = np.exp(-distance ** 2 / (2 * (SMALL_RISE_FWHM_CM / 2.355) ** 2))
            taken_back.append(-(gradient[OTHER] * rise * other_valid).sum() / (gradient[OWN] * rise * valid).sum())
    readout = dict(gradient_by_distance_cm={f'{low:g}-{high:g}': g for low, high, g in zip(RINGS_CM, RINGS_CM[1:], np.nanmean(by_distance, 0))})
    if READINGS[reading]['reads_other_foot']:
        readout['taken_back_by_other_foot'] = dict(zip(('q1', 'median', 'q3'), np.percentile(taken_back, [25, 50, 75])))
    return readout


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
    for plane in REFERENCE:
        planes[:, plane] = without_contrast(planes, plane)
    return planes


def other_foot_at(lesion_free_mean):
    def replaced(net, inputs):
        planes = inputs[0].clone()
        planes[:, OTHER] = lesion_free_mean * planes[:, OTHER_VALID]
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
    feet = {foot: stored_cells(directory, foot) for foot in reads}
    for fold in nets:
        of_fold = [foot for foot in reads if person_folds()[foot] == fold]
        lesion_free = torch.cat([read_planes(feet[foot], reads[foot][:1], populations[fold], reading)[0] for foot in of_fold])
        for net, _, _ in nets[fold]:
            take_away(part, net, lesion_free, populations[fold][0])

    scores = []
    for foot, of_foot in reads.items():
        cells = feet[foot] | {name: feet[foot][name][of_foot] for name in ('temp', 'mask', 'zone', 'cm', 'ref')}
        outputs = foot_scores(cells, [person_folds()[foot]], nets, populations, READINGS[reading], 'cpu').add_prefix(f'{reading}_')
        scores.append(outputs.assign(dataset='INAOE', foot=foot, cache_row=of_foot))
    table = C.tables(directory)
    table = table[[c for c in table if not c.startswith(f'{reading}_')]].merge(pd.concat(scores), on=C.KEY)
    return C.located_by(C.free_units(table, 'INAOE'), C.lesion_reads(table), [reading])[reading].mean()


# separation

def largest_outputs(output, region, cm, count):
    """The cells of the count largest outputs over the region, each at least PEAKS_APART_CM from the ones before."""
    grid, values, peaks = np.indices(output.shape), np.where(region, output, -np.inf), []
    for _ in range(count):
        peak = np.unravel_index(values.argmax(), values.shape)
        peaks.append(peak)
        values[np.hypot((grid[0] - peak[0]) * cm[0], (grid[1] - peak[1]) * cm[1]) < PEAKS_APART_CM] = -np.inf
    return peaks


def peak_cells(directory, reading):
    """One row per lesion's largest output and per largest output of a lesion-free foot: fold, the person's group, whether it
    is a lesion, the output, the cell's position, and each level's features there, all of the first seed net of the foot's
    fold."""
    nets, populations = fold_nets(WEIGHTS / reading, 'cpu')
    person, out = np.unique(inaoe_pairs()[0]['subject'], return_inverse=True)[1], []
    for foot, reads in main_reads(stored_reads(directory)).items():
        cells, fold = stored_cells(directory, foot), person_folds()[foot]
        net, mean, sd = nets[fold][0]
        planes, zones = read_planes(cells, reads, populations[fold], reading)
        for k in np.flatnonzero(zones.any((1, 2))):
            levels, output = block_outputs(net, planes[[k]])
            output = ((output[0] - mean) / sd).numpy()
            for row, col in largest_outputs(output, zones[k], cells['cm'][reads[0]], 1 if k else FREE_PEAKS):
                y, x = row / output.shape[0], col / output.shape[1]
                at = [level[0, :, row * level.shape[2] // output.shape[0], col * level.shape[3] // output.shape[1]].numpy() for level in levels]
                out.append(dict(fold=fold, group=person[foot] % PERSON_GROUPS, lesion=k > 0, output=output[row, col],
                                position=np.array([y, x, y ** 2, x ** 2, y * x])) | dict(zip(LEVELS, at)))
    return pd.DataFrame(out)


def auc(score, lesion):
    return mannwhitneyu(score[lesion], score[~lesion]).statistic / (lesion.sum() * (~lesion).sum())


def ridge(features, lesion, penalty):
    features = np.c_[features, np.ones(len(features))]
    return np.linalg.solve(features.T @ features + penalty * len(features) * np.eye(features.shape[1]), features.T @ np.where(lesion, 1.0, -1.0))


def probe(features, lesion, group):
    """A ridge probe's score of each cell, fitted on the other groups of people, its penalty chosen on one of them."""
    scores = np.zeros(len(lesion))
    score = lambda cells, weights: np.c_[cells, np.ones(len(cells))] @ weights
    for held_out in range(PERSON_GROUPS):
        test, training, choice = group == held_out, group != held_out, group == (held_out + 1) % PERSON_GROUPS
        mean, sd = features[training].mean(0), features[training].std(0)
        z = (features - mean) / np.maximum(sd, SD_FLOOR * np.median(sd))
        fitted = training & ~choice
        penalty = max(PENALTIES, key=lambda p: auc(score(z[choice], ridge(z[fitted], lesion[fitted], p)), lesion[choice]))
        scores[test] = score(z[test], ridge(z[training], lesion[training], penalty))
    return scores


def separation_readout(directory, reading):
    """The AUC of the output and of each level's probe, the mean over the folds' nets weighted by their cells."""
    folds = [part for _, part in peak_cells(directory, reading).groupby('fold')]
    mean_auc = lambda score: np.average([auc(score(part), part.lesion.to_numpy()) for part in folds], weights=[len(part) for part in folds])
    of_level = lambda part, level: probe(np.c_[np.stack(part.position), np.stack(part[level])], part.lesion.to_numpy(), part.group.to_numpy())
    return dict(output=mean_auc(lambda part: part.output.to_numpy())) | {level: mean_auc(partial(of_level, level=level)) for level in LEVELS}


def computed(directory, task):
    readout, *arguments = task
    return readout(directory, *arguments)


def internal_readouts(directory, workers=6):
    readouts = dict(input=input_readout, response=response_readout, separation=separation_readout)
    tasks = [(located_without, reading, part) for reading in READINGS for part in PARTS[reading]]
    tasks += [(readout, reading) for reading in READINGS for readout in readouts.values()]
    with get_context('spawn').Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:      # autograd does not run in a fork
        done = dict(zip(tasks, pool.imap(partial(computed, directory), tasks)))
    return C.plain({reading: {name: done[readout, reading] for name, readout in readouts.items()} |
                             dict(located_without={part: done[located_without, reading, part] for part in PARTS[reading]}) for reading in READINGS})


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(internal_readouts(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
