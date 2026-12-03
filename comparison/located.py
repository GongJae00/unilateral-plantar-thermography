"""The lesions each detector locates, along the axes the paper reports. Every comparison is comparison.criteria's on INAOE:
the model with both feet against the strongest two-foot rule, and the model with one foot against the best one-foot rule.

  by_rise        each detector's located share and both leads at every peak rise, over all lesions, by region of the sole
                 and weighted by where ulcers arise
  by_alarm_rate  both leads at LOW_RATES and at ALARM_RATE. Below it the rules are those set at the rate, since a literal rule
                 keeps 2.2 degC and so alarms on more people
  matched_rate   the alarm rate at which each reading of the model locates as many lesions as its best rule does at
                 ALARM_RATE
  credit_radius  both leads with the peak credited within each of RADII_CM of the lesion's center. The span holds 2 cm at
                 any pixel size INAOE's thermograms can have, which its release does not state
  on_the_foot    both leads when an alarm anywhere on the lesion's foot counts
  symmetric      both leads without the ASYMMETRIC_TENTH of people whose feet differ most at the six sites on their
                 lesion-free thermogram, who may hold an unrecorded inflammation: neither their reading nor the lesions
                 planted into their feet
  one_threshold  both leads of the model with one threshold over the whole sole, as the rules have, instead of one for the toe
                 rows and one for the rest
  second_foot    the model with both feet minus the model with one
  one_foot_against_two_foot_rules   the model with one foot against the strongest rule that reads both
  by_kind        both leads on each lesion kind, and on the diffuse kind by diameter
  margins        each detector's reading as its margin over its threshold in lesion-free interquartile ranges (IQR):
                 lesion-free people's reading of the whole sole, and lesions' reading inside their zone, by region
  territory      across lesion-free people, the rank correlation of each detector's largest reading with the largest
                 left-right difference of the four angiosomes' mean temperatures, each foot's own mean removed
  tolerant_terms why the tolerant rule reads a lesion below its threshold, from its reading split at the cell that sets it
  reading_region the median share of a lesion-free foot's cells that a detector reads
  model_alone    the share of lesions that the model locates in both readings and neither rule of MARGIN_DETECTORS does
  one_foot_alarm_per_foot   the share of lesion-free feet the model with one foot alarms on at its thresholds, which hold
                 its alarm on either foot of a person at ALARM_RATE

Writes results/located.json:
    uv run python -m comparison.located
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from comparison import criteria as C
from data.inaoe import ANGIOSOMES, REPORTED, angiosome_means
from detectors.rules import mean_offset, tolerant_map
from layer.cells import reading_region
from lesions.build import stored_cells
from lesions.placement import LINE_ZONES, MIDFOOT_ZONES, TOE_ZONES

RESULTS = Path('results/located.json')
RULES_AT_A_RATE = {reading: [rule for rule in rules if rule not in C.LITERAL_RULES] for reading, rules in C.RULES.items()}
LOW_RATES = [0.05, 0.10, 0.20]
RADII_CM = [1.0, 2.0, 3.0]
ASYMMETRIC_TENTH = 0.1
DIAMETER_BINS_CM = ((1.5, 4), (4, 6), (6, 8))
MARGIN_DETECTORS = ['tolerant', 'two_foot', 'one_hottest', 'one_foot']   # each reading's best rule and the model
QUANTILES = [5, 25, 50, 75, 95]
REGIONS = dict(toes=list(TOE_ZONES), heads=list(LINE_ZONES), midfoot=list(MIDFOOT_ZONES), heel=['heel'])
# Incident plantar ulcers by site, Ledoux et al. 2013 (J Diabetes Complications 27:621, Table 2; 47 ulcers): hallux 19,
# lesser toes 5, first head 3, second to fourth heads 5, fifth head 4, lateral midfoot 1, medial midfoot 0, heel 10.
# The five on the second to fourth heads are split between the MTH2 and MTH3_4 zones by head count, 1:2.
ULCER_SITES = {'hallux': 19, 'toes2_5': 5, 'MTH1': 3, 'MTH2': 5 / 3, 'MTH3_4': 10 / 3, 'MTH5': 4,
               'midfoot_lateral': 1, 'midfoot_central': 0, 'heel': 10}


def ulcer_weights(lesions):
    """Each lesion's weight, so that every zone counts in proportion to its incident ulcers (ULCER_SITES)."""
    per_zone = lesions.zone.value_counts()
    return lesions.zone.map(lambda z: ULCER_SITES[z] / per_zone[z]).to_numpy()


def regions(reads):
    return {region: reads.zone.isin(zones).to_numpy() for region, zones in REGIONS.items()}


def zone_groups(lesions):
    return C.everyone(lesions) | regions(lesions) | {'ulcer sites': ulcer_weights(lesions)}


def by_rise(table, free):
    out = {}
    for rise in sorted(table.amplitude[table.read == 'lesion'].unique()):
        lesions = C.lesion_reads(table, rise)
        found = C.located_by(free, lesions, C.DETECTORS)
        out[f'{rise:g}'] = dict(located={d: f.mean() for d, f in found.items()}, **C.leads(free, lesions, zone_groups(lesions)))
    return out


def by_alarm_rate(free, lesions):
    return {f'{rate:g}': C.leads(free, lesions, C.everyone(lesions), RULES_AT_A_RATE if rate < C.ALARM_RATE else C.RULES, rate=rate)
            for rate in [*LOW_RATES, C.ALARM_RATE]}


def matching_rate(free, lesions, weights, model, rules):
    """The smallest alarm rate, in steps of one lesion-free person, at which the model locates as many lesions as the best
    of `rules` does at ALARM_RATE, each lesion counted by its weight."""
    most = lambda detectors, rate: max((found * weights).sum() for found in C.located_by(free, lesions, detectors, rate).values())
    best = most(rules, C.ALARM_RATE)
    return next(k / len(free) for k in range(1, len(free) + 1) if most([model], k / len(free)) >= best)


def matched_rate(free, lesions):
    """matching_rate of each reading with its interval over people."""
    out = {}
    for reading, rules in C.RULES.items():
        rates = [matching_rate(units, lesions, weights, reading, rules) for units, weights in C.resamples(free, lesions)]
        out[reading] = dict(rate=matching_rate(free, lesions, np.ones(len(lesions)), reading, rules),
                            low=np.percentile(rates, 2.5), high=np.percentile(rates, 97.5))
    return out


def symmetric(free, lesions):
    asymmetric = free.nlargest(round(ASYMMETRIC_TENTH * len(free)), 'six_site').person
    free, lesions = (reads[~reads.person.isin(asymmetric)].reset_index(drop=True) for reads in (free, lesions))
    return dict(people=len(free)) | C.leads(free, lesions, C.everyone(lesions))


def by_kind(free, lesions):
    kinds = {kind: (lesions.kind == kind).to_numpy() for kind in sorted(lesions.kind.unique())}
    diameters = {f'diffuse {low:g}-{high:g} cm': kinds['diffuse'] & ((lesions.diameter_cm >= low) & (lesions.diameter_cm < high)).to_numpy()
                 for low, high in DIAMETER_BINS_CM}
    return dict(lesions={g: m.sum() for g, m in (kinds | diameters).items()}, located=C.leads(free, lesions, C.everyone(lesions) | kinds | diameters))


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
        thresholds = C.detector_thresholds(free, name)
        iqr = lesion_free_iqr(free, thresholds)
        free_margin, lesion_margin = margin(free, thresholds, iqr), margin(lesions, thresholds, iqr)
        out[name] = dict(thresholds=thresholds, lesion_free_iqr=iqr,
                         lesion_free=dict(quantiles=quantiles(free_margin), alarm=float((free_margin >= 0).mean())),
                         regions={g: dict(quantiles=quantiles(lesion_margin[m]), alarm=float((lesion_margin[m] >= 0).mean()),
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
    means = angiosome_means().loc[free.person.str[:5]]     # the sheet's ids lack the sex suffix
    contrast = {side: means[side][ANGIOSOMES].sub(means[side].foot, axis=0) for side in 'RL'}
    difference = (contrast['R'] - contrast['L']).abs().max(axis=1).to_numpy()
    margins = {name: np.max([free[c].to_numpy() - t for c, t in C.detector_thresholds(free, name).items()], axis=0) for name in MARGIN_DETECTORS}
    correlation = lambda name, i: spearmanr(margins[name][i], difference[i])[0]

    rng = np.random.default_rng(C.SEED)
    people = np.arange(len(free))
    draws = [rng.integers(0, len(free), len(free)) for _ in range(C.DRAWS)]
    out = dict(correlation={name: correlation(name, people) for name in MARGIN_DETECTORS})
    for rule, model in [MARGIN_DETECTORS[:2], MARGIN_DETECTORS[2:]]:
        gaps = [correlation(rule, i) - correlation(model, i) for i in draws]
        out[f'{rule} minus {model}'] = dict(gap=correlation(rule, people) - correlation(model, people),
                                            low=np.percentile(gaps, 2.5), high=np.percentile(gaps, 97.5))
    return out


def tolerant_split(directory, table, lesions):
    """The tolerant rule's reading of each lesion at the cell c where its map peaks inside the lesion's zone, split
    exactly into
        reading = rise + plain + tolerance - offset,
    rise the planted minus the lesion-free target temperature at c, plain the lesion-free target minus the other foot
    at c, tolerance the other foot at c minus its maximum within TOLERANCE_CM (<= 0), offset the pair's mean
    target-minus-other difference over the cells both cover. Beside them: largest_lift, the largest rise inside the zone, and
    peak_difference, the target minus the other foot at the cell of the largest rise that both feet cover: what one site of
    the clinical rule would read there. A zone with no cell of the reading region reads -inf, and its rise, plain and
    tolerance are undefined (NaN)."""
    free_row = table[(table.dataset == 'INAOE') & (table.read == 'free')].groupby('foot').cache_row.first()
    terms = []
    for foot, part in lesions.groupby('foot'):
        cells = stored_cells(directory, foot)
        free_temp, ref_temp, ref_mask = cells['temp'][free_row[foot]], cells['ref_temp'][0], cells['ref_mask'][0]
        for row in part.cache_row:
            temp, mask, zone, cm = (cells[name][row] for name in ('temp', 'mask', 'zone', 'cm'))
            offset = mean_offset(temp, mask, ref_temp, ref_mask)
            tolerant = np.where(reading_region(mask & ref_mask), tolerant_map(temp, mask, ref_temp, ref_mask, cm), -np.inf)
            c = np.unravel_index(np.where(zone, tolerant, -np.inf).argmax(), zone.shape)
            at_c = dict(rise=temp[c] - free_temp[c], plain=free_temp[c] - ref_temp[c], tolerance=tolerant[c] + offset - temp[c] + ref_temp[c])
            if not np.isfinite(tolerant[c]):   # no cell of the zone is in the reading region, so no cell sets the reading
                at_c = dict.fromkeys(at_c, np.nan)

            both = np.where(zone & mask & ref_mask, temp - free_temp, -np.inf)
            peak = np.unravel_index(both.argmax(), both.shape)
            terms.append(dict(reading=tolerant[c], **at_c, offset=offset, largest_lift=(temp - free_temp)[zone].max(),
                              peak_difference=temp[peak] - ref_temp[peak]))
    return pd.DataFrame(terms)


def tolerant_terms(terms):
    """Medians of the terms, each over the lesions where it is defined, and means over the lesions whose zone has a reading,
    where the split adds up:
    peak rise - reading = (peak rise - largest_lift) + (largest_lift - rise) - (plain - offset) - tolerance."""
    read = terms[np.isfinite(terms.reading)]
    return dict(lesions=len(terms), read=len(read), medians=terms.median().to_dict(), means=read.mean().to_dict())


def region_share(table, directory):
    """Median over INAOE's lesion-free feet of the share of a foot's valid cells in its reading region."""
    free = table[(table.dataset == 'INAOE') & (table.read == 'free')]
    masks = [stored_cells(directory, foot)['mask'][row] for foot, row in zip(free.foot, free.cache_row)]
    return np.median([reading_region(mask).sum() / mask.sum() for mask in masks])


def model_alone(found):
    """Whether the model locates each lesion in both readings and neither rule of MARGIN_DETECTORS does."""
    tolerant, two_foot, one_hottest, one_foot = (found[name] for name in MARGIN_DETECTORS)
    return two_foot & one_foot & ~tolerant & ~one_hottest


def one_foot_alarm_per_foot(table, free):
    feet = table[(table.dataset == 'INAOE') & (table.read == 'free')]
    return C.fires(feet, C.detector_thresholds(free, 'one_foot')).mean()


def located_readouts(directory, kinds_directory):
    focal, kinds = C.tables(directory), C.tables(kinds_directory)
    free, lesions = C.free_units(focal, 'INAOE'), C.lesion_reads(focal)
    return C.plain(dict(by_rise=by_rise(focal, free), by_alarm_rate=by_alarm_rate(free, lesions), matched_rate=matched_rate(free, lesions),
                        credit_radius={f'{cm:g} cm': C.leads(free, lesions, C.everyone(lesions), radius_cm=cm) for cm in RADII_CM},
                        on_the_foot=C.leads(free, lesions, C.everyone(lesions), radius_cm=np.inf),
                        symmetric=symmetric(free, lesions),
                        one_threshold={reading: C.lead(free, lesions, name, C.RULES[reading]) for name, reading in C.ONE_THRESHOLD.items()},
                        second_foot=C.lead(free, lesions, 'two_foot', ['one_foot']),
                        one_foot_against_two_foot_rules=C.lead(free, lesions, 'one_foot', C.RULES['two_foot']),
                        by_kind=by_kind(C.free_units(kinds, 'INAOE'), C.lesion_reads(kinds)),
                        margins=margins(free, lesions), territory=territory(free),
                        tolerant_terms=tolerant_terms(tolerant_split(directory, focal, lesions)),
                        reading_region=region_share(focal, directory), model_alone=model_alone(C.located_by(free, lesions, MARGIN_DETECTORS)).mean(),
                        one_foot_alarm_per_foot=one_foot_alarm_per_foot(focal, free)))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(located_readouts(REPORTED / 'lesions', REPORTED / 'kinds'), indent=1) + '\n')
    print('wrote', RESULTS)
