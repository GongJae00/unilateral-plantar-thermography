"""The located comparison read along the axes the paper reports, beyond the criteria's +2 degC block
(results/alarm.json C6.credits). Every comparison is comparison.criteria's, imported unchanged, on INAOE: the two-foot
model against the strongest two-foot rule and the one-foot model against the strongest one-foot rule (BLOCKS), with
located credit (the foot alarms and the detector's peak lies within LOCATED_CM of the lesion's centre).

  by_rise        the two-foot lead at every peak rise of the focal tables, by zone group and weighted by ulcer site
                 (the criteria hold it at +2 degC only; the one-foot lead by rise is C6.credits.focal.<rise>.gap)
  by_share       both leads at the lower alarm rates of addendum 10(g) and at SHARE, against the rules set at the share:
                 below SHARE the literal rules keep 2.2 degC and so alarm on more, leaving SHARED_RULES for two feet
  matched_rate   the alarm rate at which each model locates as many lesions as its best rule does at SHARE, with its
                 interval over criteria.comparison's person resampling, the best rule chosen again on each draw
  credit_radius  both leads with the peak credited within each of RADII_CM of the lesion's centre. The span holds 2 cm at
                 any pixel size INAOE's thermograms can have, which its release does not state
  reading_region the median share of a lesion-free foot's cells that a detector reads
  model_alone    the share of lesions that the model locates in both readings and neither rule of MARGIN_DETECTORS does
  one_foot_alarm_per_foot   the share of lesion-free feet the one-foot model alarms on at its thresholds, which hold its
                 alarm on either foot of a person at SHARE
  one_foot_against_two_foot_rules   the one-foot model, which reads one foot alone, against the strongest rule that
                 reads both, on the same lesions
  symmetric      both leads without the ASYMMETRIC_SHARE of people whose feet differ most at the six sites on their
                 lesion-free thermogram, who may hold an unrecorded inflammation: neither their reading nor the lesions
                 planted into their feet
  toe_share      the two-foot minus the one-foot model at 0.10 and SHARE, with each model's own toe share of the alarms
                 and with both at 0.12 and 0.20
  by_kind        the leads on each lesion kind of the kinds tables, and on the diffuse kind by half-maximum diameter
  on_the_foot    both leads on focal lesions when an alarm anywhere on the foot counts, without location
  margins        each detector's reading as its margin over its threshold in lesion-free interquartile ranges (IQR):
                 lesion-free subjects' sole-wide reading, and +2 degC lesions' reading in their zone, by region
  territory      across lesion-free people, the rank correlation of each detector's largest reading with the largest
                 left-right difference of the four angiosomes' mean temperatures, each foot's own mean removed, and the
                 strongest rule's correlation minus its model's
  tolerant_terms why the tolerant rule reads a +2 degC lesion below its threshold, from its reading split at the cell
                 that sets it

The module writes results/located.json from the tables comparison.criteria reads:
    uv run python -m comparison.located --tables <folder> --kinds <kinds folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comparison import criteria as C
from comparison.filters import load_cache
from comparison.rules import TOLERANCE_CM, reading_region, tolerant_difference
from data.inaoe import ANGIOSOMES, INAOE_FEET, angiosome_means

RESULTS = Path('results/located.json')
BLOCKS = {'two_foot': ('final', C.RULES), 'one_foot': ('one_net', C.PLACED_RULES)}
SHARED_BLOCKS = {'two_foot': ('final', C.SHARED_RULES), 'one_foot': ('one_net', C.PLACED_RULES)}   # below SHARE
LOW_SHARES = [0.05, 0.10, 0.20]
RADII_CM = [1.0, 2.0, 3.0]
ASYMMETRIC_SHARE = 0.1
SECOND_FOOT_SHARES, MATCHED_TOE_SHARES = [0.10, C.SHARE], [0.12, 0.20]
DIAMETER_BINS_CM = ((1.5, 4), (4, 6), (6, 8))
MARGIN_DETECTORS = ['tolerant', 'final', 'one_hottest', 'one_net']   # the strongest rule and the model of each block
QUANTILES = [5, 25, 50, 75, 95]
SPLIT_TERMS = ['reading', 'rise', 'plain', 'tolerance', 'offset', 'largest_lift']


def everyone(reads):
    return {'all': np.ones(len(reads), bool)}


def regions(reads):
    return {g: reads.zone.isin(z).to_numpy() for g, z in C.ZONE_GROUPS.items()}


def zone_groups(lesions):
    return everyone(lesions) | regions(lesions) | {'ulcer sites': C.ulcer_weights(lesions)}


def toe_groups(lesions):
    return everyone(lesions) | {'toes': lesions.zone.isin(list(C.TOE_ZONES)).to_numpy()}


def leads(free, lesions, groups, share=C.SHARE, credit='located', blocks=BLOCKS):
    return {block: C.comparison(free, lesions, lambda f: share, groups, model, rules, credit=credit) for block, (model, rules) in blocks.items()}


def by_rise(table, free):
    model, rules = BLOCKS['two_foot']
    out = {}
    for amplitude in sorted(table.amplitude[table.read == 'lesion'].unique()):
        lesions = C.lesion_reads(table, 'INAOE', amplitude)
        out[f'{amplitude:g}'] = C.comparison(free, lesions, lambda f: C.SHARE, zone_groups(lesions), model, rules, credit='located')
    return out


def by_share(free, lesions):
    groups = zone_groups(lesions)
    return {f'{share:g}': leads(free, lesions, groups, share, blocks=SHARED_BLOCKS if share < C.SHARE else BLOCKS) for share in [*LOW_SHARES, C.SHARE]}


def matching_rate(free, lesions, weights, model, rules):
    """The smallest alarm rate, in steps of one lesion-free person, at which the model locates as many lesions as the best
    of `rules` does at SHARE, each lesion counted by its weight."""
    located = lambda share, detectors: max((C.alarms(free, lesions, share, [d], credit='located')[d][1] * weights).sum() for d in detectors)
    best = located(C.SHARE, rules)
    return next(k / len(free) for k in range(1, len(free) + 1) if located(k / len(free), [model]) >= best)


def matched_rate(free, lesions):
    """matching_rate of each block with the 95 % percentile interval of criteria.comparison's person resampling."""
    persons = free.person.unique()
    free_rows = {p: np.where(free.person.to_numpy() == p)[0] for p in persons}
    out = {}
    for block, (model, rules) in BLOCKS.items():
        rng = np.random.default_rng(C.SEED)
        rates = []
        for _ in range(C.DRAWS):
            drawn = rng.choice(persons, len(persons))
            weights = lesions.person.map(pd.Series(drawn).value_counts()).fillna(0).to_numpy()
            rates.append(matching_rate(free.iloc[np.concatenate([free_rows[p] for p in drawn])], lesions, weights, model, rules))
        out[block] = dict(rate=matching_rate(free, lesions, np.ones(len(lesions)), model, rules),
                          low=np.percentile(rates, 2.5), high=np.percentile(rates, 97.5))
    return out


def credit_radius(free, lesions):
    """LOCATED_CM is a constant of the pinned criteria, read when a lesion is credited, so each radius is set on the
    module for its comparisons and the nominal 2 cm restored after."""
    nominal_cm = C.LOCATED_CM
    out = {}
    for radius_cm in RADII_CM:
        C.LOCATED_CM = radius_cm
        out[f'{radius_cm:g} cm'] = leads(free, lesions, toe_groups(lesions))
    C.LOCATED_CM = nominal_cm
    return out


def region_share(table, directory):
    """Median over INAOE's lesion-free feet of the share of a foot's valid cells in its reading region."""
    free = table[(table.dataset == 'INAOE') & (table.read == 'free')].drop_duplicates('foot')
    masks = [load_cache(foot, directory)['mask'][row] for foot, row in zip(free.foot, free.cache_row)]
    return np.median([reading_region(mask).sum() / mask.sum() for mask in masks])


def model_alone(free, lesions):
    located = {detector: caught for detector, (_, caught) in C.alarms(free, lesions, C.SHARE, MARGIN_DETECTORS, credit='located').items()}
    return (located['final'] & located['one_net'] & ~located['tolerant'] & ~located['one_hottest']).mean()


def alarm_per_foot(table, free, model):
    feet = table[(table.dataset == 'INAOE') & (table.read == 'free') & table.person.isin(free.person)]
    return C.fires(feet, C.detector_thresholds(free, C.SHARE, model)).mean()


def symmetric(free, lesions):
    asymmetric = free.nlargest(round(ASYMMETRIC_SHARE * len(free)), 'six_site').person
    kept = [reads[~reads.person.isin(asymmetric)].reset_index(drop=True) for reads in (free, lesions)]
    return dict(people=len(kept[0])) | leads(*kept, everyone(kept[1]))


def toe_share(free, lesions):
    groups = toe_groups(lesions)
    out = {}
    for share in SECOND_FOOT_SHARES:
        for toes in [None, *MATCHED_TOE_SHARES]:
            key = f'share {share:g}, toe share ' + ('own' if toes is None else f'{toes:g}')
            out[key] = C.comparison(free, lesions, lambda f: share, groups, 'final', ['one_net'], toe_share=toes, credit='located')
    return out


def by_kind(free, lesions):
    kinds = {kind: (lesions.kind == kind).to_numpy() for kind in sorted(lesions.kind.unique())}
    diffuse = lesions.kind == 'diffuse'
    diameters = {f'diffuse {low:g}-{high:g} cm': (diffuse & (lesions.diameter_cm >= low) & (lesions.diameter_cm < high)).to_numpy()
                 for low, high in DIAMETER_BINS_CM}
    return dict(lesions={g: int(m.sum()) for g, m in (kinds | diameters).items()},
                located=leads(free, lesions, everyone(lesions) | kinds | diameters))


def quantiles(values):
    """QUANTILES percentiles of a reading or margin. A lesion whose zone has no cell of the reading region reads -inf, and
    a percentile that falls among those lesions is None, no reading, rather than an interpolation of -inf."""
    return [float(q) if np.isfinite(q) else None for q in np.percentile(values, QUANTILES)]


def lesion_free_iqr(free, columns):
    return {c: float(np.subtract(*np.percentile(free[c].to_numpy(), [75, 25]))) for c in columns}


def margin(reads, thresholds, iqr):
    """A detector's margin over its threshold in lesion-free IQRs; one with a toe and a body output fires on whichever
    reaches its threshold, so it reads the larger of the two outputs' margins, each on its own output's scale."""
    per_output = [(np.where(np.isnan(reads[c].to_numpy()), -np.inf, reads[c].to_numpy()) - t) / iqr[c] for c, t in thresholds.items()]
    return np.max(per_output, axis=0)


def margins(free, lesions):
    by_region = regions(lesions)
    out = {}
    for name in MARGIN_DETECTORS:
        thresholds = C.detector_thresholds(free, C.SHARE, name)
        iqr = lesion_free_iqr(free, thresholds)
        free_margin, lesion_margin = margin(free, thresholds, iqr), margin(lesions, thresholds, iqr)
        out[name] = dict(thresholds=thresholds, lesion_free_iqr=iqr,
                         lesion_free=dict(quantiles=quantiles(free_margin), alarm=float((free_margin >= 0).mean())),
                         regions={g: dict(quantiles=quantiles(lesion_margin[m]), caught=float((lesion_margin[m] >= 0).mean()),
                                          lesions=int(m.sum()))
                                  for g, m in by_region.items()})
        if len(thresholds) == 1:
            column = next(iter(thresholds))
            out[name]['reading'] = dict(lesion_free=quantiles(free[column]),
                                        regions={g: quantiles(lesions[column].to_numpy()[m]) for g, m in by_region.items()})
    return out


def territory(free):
    """The margin is the larger of a detector's outputs less its threshold, in degC, so its rank is the detector's largest
    reading's where it has one output."""
    means = angiosome_means(INAOE_FEET / 'Plantar Thermogram Database.xlsx').loc[free.person.str[:5]]     # the sheet's ids lack the sex suffix
    contrast = {side: means[side][ANGIOSOMES].sub(means[side].foot, axis=0) for side in 'RL'}
    difference = (contrast['R'] - contrast['L']).abs().max(axis=1).to_numpy()
    margins = {name: np.max([free[c].to_numpy() - t for c, t in C.detector_thresholds(free, C.SHARE, name).items()], axis=0) for name in MARGIN_DETECTORS}
    correlation = lambda name, i: spearmanr(margins[name][i], difference[i])[0]

    rng = np.random.default_rng(C.SEED)
    people = np.arange(len(free))
    draws = [rng.integers(0, len(free), len(free)) for _ in range(C.DRAWS)]
    out = dict(correlation={name: correlation(name, people) for name in MARGIN_DETECTORS})
    for rule, model in [MARGIN_DETECTORS[:2], MARGIN_DETECTORS[2:]]:
        gaps = [correlation(rule, i) - correlation(model, i) for i in draws]
        out[f'{rule} minus {model}'] = dict(gap=correlation(rule, people) - correlation(model, people), low=np.percentile(gaps, 2.5), high=np.percentile(gaps, 97.5))
    return out


def tolerant_map(temp, mask, ref_temp, ref_mask, cm):
    """The tolerant rule's map over the reading region (-inf elsewhere) and the offset it removes, as
    comparison.rules.readouts computes them; rules.py returns only the map's largest value."""
    overlap = mask & ref_mask
    offset = temp[overlap].mean() - ref_temp[overlap].mean()
    return np.where(reading_region(overlap), tolerant_difference(temp, ref_temp, ref_mask, TOLERANCE_CM, *cm) - offset, -np.inf), offset


def tolerant_split(directory, table, lesions):
    """The tolerant rule's reading of each lesion at the cell c where its map peaks inside the lesion's zone, split
    exactly into
        reading = rise + plain + tolerance - offset,
    rise the planted minus the lesion-free target temperature at c, plain the lesion-free target minus the other foot
    at c, tolerance the other foot at c minus its warmest cell within TOLERANCE_CM (<= 0), offset the pair's mean
    target-minus-other difference over their overlap. Beside them: without_lesion, the largest tolerant reading inside
    the zone on the lesion-free read, largest_lift, the largest rise inside the zone, and peak_difference, the target minus
    the other foot at the cell of the largest rise that both feet cover: what one site of the clinical rule would read there. A zone with no cell of the
    reading region reads -inf, and its rise, plain and tolerance are undefined (NaN)."""
    free_row = table[(table.dataset == 'INAOE') & (table.read == 'free')].groupby('foot').cache_row.first()
    terms = []
    for foot, part in lesions.groupby('foot'):
        cache = dict(np.load(directory / 'cache' / f'INAOE_{foot:03d}.npz'))
        f = free_row[foot]
        free_temp = cache['temp'][f]
        free_tolerant, _ = tolerant_map(free_temp, cache['mask'][f], cache['ref_temp'][cache['ref'][f]], cache['ref_mask'][cache['ref'][f]], cache['cm'][f])
        for _, lesion in part.iterrows():
            r = int(lesion.cache_row)
            temp, mask, zone, cm = cache['temp'][r], cache['mask'][r], cache['zone'][r], cache['cm'][r]
            ref_temp, ref_mask = cache['ref_temp'][cache['ref'][r]], cache['ref_mask'][cache['ref'][r]]   # the lesion-free read's reference

            tolerant, offset = tolerant_map(temp, mask, ref_temp, ref_mask, cm)
            c = np.unravel_index(np.where(zone, tolerant, -np.inf).argmax(), zone.shape)
            at_c = dict(rise=temp[c] - free_temp[c], plain=free_temp[c] - ref_temp[c], tolerance=tolerant[c] + offset - temp[c] + ref_temp[c])
            if not np.isfinite(tolerant[c]):   # no cell of the zone is in the reading region, so no cell sets the reading
                at_c = dict.fromkeys(at_c, np.nan)

            both = np.where(zone & mask & ref_mask, temp - free_temp, -np.inf)
            peak = np.unravel_index(both.argmax(), both.shape)
            terms.append(dict(foot=foot, zone=lesion.zone, reading=tolerant[c], **at_c, offset=offset,
                              without_lesion=free_tolerant[zone].max(initial=-np.inf), largest_lift=(temp - free_temp)[zone].max(),
                              peak_difference=temp[peak] - ref_temp[peak]))
    return pd.DataFrame(terms)


def tolerant_terms(terms):
    """Medians by region, each term over the lesions where it is defined; and means over the lesions whose zone has a
    reading, where the split adds up:
    peak rise - reading = (peak rise - largest_lift) + (largest_lift - rise) - (plain - offset) - tolerance."""
    read = terms[np.isfinite(terms.reading)]
    return dict(lesions=len(terms), read=len(read),
                medians={g: terms[m][[*SPLIT_TERMS, 'without_lesion', 'peak_difference']].median().to_dict() for g, m in (everyone(terms) | regions(terms)).items()},
                means=read[SPLIT_TERMS].mean().to_dict())


def located_readouts(directory, kinds_directory):
    focal = C.tables(directory)
    kinds = C.tables(kinds_directory)
    free, lesions = C.free_units(focal, 'INAOE'), C.lesion_reads(focal, 'INAOE')
    kinds_free, kinds_lesions = C.free_units(kinds, 'INAOE'), C.lesion_reads(kinds, 'INAOE')
    return C.plain(dict(by_rise=by_rise(focal, free), by_share=by_share(free, lesions), matched_rate=matched_rate(free, lesions),
                        credit_radius=credit_radius(free, lesions), symmetric=symmetric(free, lesions),
                        reading_region=region_share(focal, directory), model_alone=model_alone(free, lesions),
                        one_foot_alarm_per_foot=alarm_per_foot(focal, free, 'one_net'),
                        one_foot_against_two_foot_rules=C.comparison(free, lesions, lambda f: C.SHARE, everyone(lesions), 'one_net', C.RULES, credit='located')['all'],
                        toe_share=toe_share(free, lesions),
                        by_kind=by_kind(kinds_free, kinds_lesions), on_the_foot=leads(free, lesions, everyone(lesions), credit='on the foot'),
                        margins=margins(free, lesions), territory=territory(free),
                        tolerant_terms=tolerant_terms(tolerant_split(directory, focal, lesions))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=C.TABLES)
    parser.add_argument('--kinds', type=Path, default=C.KINDS_TABLES)
    args = parser.parse_args()
    RESULTS.write_text(json.dumps(located_readouts(args.tables, args.kinds), indent=1) + '\n')
    print('wrote', RESULTS)
