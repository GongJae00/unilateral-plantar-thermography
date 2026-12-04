"""The pre-ulcerative lesions each detector locates, along the axes the paper reports. Every comparison is comparison.criteria's on
INAOE: the model with one foot against the best one-foot rule, and the model with both feet against the best form of the rule.

  by_rise        at every peak rise, the share of the lesions that reach it, each detector's located share, and both leads over all
                 lesions, by region of the sole and by the lesion's width
  by_alarm_rate  both leads at LOW_RATES and at ALARM_RATE. Below it the rules are those set at the rate, since a literal rule
                 keeps 2.2 degC and so alarms on more people
  matched_rate   the alarm rate at which each reading of the model locates as many lesions as its best rule does at ALARM_RATE
  credit_radius  both leads with the mark credited within each of RADII_CM of the lesion's center. The span holds 2 cm at any pixel
                 size INAOE's thermograms can have, which its release does not state
  on_the_foot    both leads when an alarm anywhere on the lesion's foot counts
  symmetric      both leads without the ASYMMETRIC_TENTH of people whose feet differ most at the six sites on their lesion-free
                 thermogram, who may hold an unrecorded inflammation: neither their reading nor the lesions planted into their feet
  second_foot    the model with both feet minus the model with one
  one_foot_against_two_foot_rules   the model with one foot against the best of the rules that read both

Writes results/located.json:
    uv run python -m comparison.located
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED
from lesions.build import RISE, RISES
from lesions.placement import LINE_ZONES, MIDFOOT_ZONES, TOE_ZONES

RESULTS = Path('results/located.json')
RULES_AT_A_RATE = {reading: [rule for rule in rules if rule not in C.LITERAL_RULES] for reading, rules in C.RULES.items()}
LOW_RATES = [0.05, 0.10, 0.20]
RADII_CM = [1.0, 2.0, 3.0]
ASYMMETRIC_TENTH = 0.1
REGIONS = dict(hallux=['hallux'], lesser_toes=[zone for zone in TOE_ZONES if zone != 'hallux'], heads=list(LINE_ZONES), midfoot=list(MIDFOOT_ZONES), heel=['heel'])
WIDTHS_CM = {'under 2 cm': (0, 2), '2 to 3 cm': (2, 3), '3 to 4 cm': (3, 4), '4 to 6 cm': (4, np.inf)}      # no lesion is wider than 6 cm


def groups(lesions):
    regions = {region: lesions.zone.isin(zones).to_numpy() for region, zones in REGIONS.items()}
    widths = {width: ((lesions.width_cm >= low) & (lesions.width_cm < high)).to_numpy() for width, (low, high) in WIDTHS_CM.items()}
    return C.everyone(lesions) | regions | widths


def by_rise(table, free):
    out, feet = {}, table[(table.dataset == 'INAOE') & (table.read == 'free')].foot.nunique()
    for rise in RISES:
        lesions = C.lesion_reads(table, rise)
        found = C.located_by(free, lesions, C.DETECTORS)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions), located={d: C.located_share(f, lesions) for d, f in found.items()},
                                **C.leads(free, lesions, groups(lesions)))
    return out


def by_alarm_rate(free, lesions):
    return {f'{rate:g}': C.leads(free, lesions, C.everyone(lesions), RULES_AT_A_RATE if rate < C.ALARM_RATE else C.RULES, rate=rate)
            for rate in [*LOW_RATES, C.ALARM_RATE]}


def matching_rate(free, lesions, drawn, model, rules):
    """The smallest alarm rate, in steps of one lesion-free person, at which the model locates as many lesions as the best
    of `rules` does at ALARM_RATE, each lesion counted as often as its person was drawn."""
    weights = drawn * lesions.weight.to_numpy()
    most = lambda detectors, rate: max((found * weights).sum() for found in C.located_by(free, lesions, detectors, rate).values())
    best = most(rules, C.ALARM_RATE)
    return next(k / len(free) for k in range(1, len(free) + 1) if most([model], k / len(free)) >= best)


def matched_rate(free, lesions):
    """matching_rate of each reading with its interval over people."""
    out = {}
    for reading, rules in C.RULES.items():
        rates = [matching_rate(units, lesions, drawn, reading, rules) for units, drawn in C.resamples(free, lesions)]
        out[reading] = dict(rate=matching_rate(free, lesions, np.ones(len(lesions)), reading, rules),
                            low=np.percentile(rates, 2.5), high=np.percentile(rates, 97.5))
    return out


def symmetric(free, lesions):
    asymmetric = free.nlargest(round(ASYMMETRIC_TENTH * len(free)), 'six_site').person
    free, lesions = (reads[~reads.person.isin(asymmetric)].reset_index(drop=True) for reads in (free, lesions))
    return dict(people=len(free)) | C.leads(free, lesions, C.everyone(lesions))


def located_readouts(directory):
    table = C.tables(directory)
    free, lesions = C.free_units(table), C.lesion_reads(table, RISE)
    return C.plain(dict(by_rise=by_rise(table, free), by_alarm_rate=by_alarm_rate(free, lesions), matched_rate=matched_rate(free, lesions),
                        credit_radius={f'{cm:g} cm': C.leads(free, lesions, C.everyone(lesions), radius_cm=cm) for cm in RADII_CM},
                        on_the_foot=C.leads(free, lesions, C.everyone(lesions), radius_cm=np.inf), symmetric=symmetric(free, lesions),
                        second_foot=C.lead(free, lesions, 'two_foot', ['one_foot']),
                        one_foot_against_two_foot_rules=C.lead(free, lesions, 'one_foot', C.RULES['two_foot'])))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(located_readouts(REPORTED / 'test'), indent=1) + '\n')
    print('wrote', RESULTS)
