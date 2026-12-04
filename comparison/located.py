"""The pre-ulcerative lesions each detector locates, along the axes the paper reports. Every comparison is comparison.criteria's on
INAOE: the model with one foot against the best one-foot rule, and the model with both feet against the best form of the rule.

  by_rise        at every peak rise, the share of the lesions that reach it, each detector's located share, what the other foot adds to
                 the model, and both leads over all lesions, by region of the sole and by the lesion's width at the skin
  by_alarm_rate  both leads at LOW_RATES and at ALARM_RATE. Below it the rules are those set at the rate, since a literal rule
                 keeps 2.2 degC and so alarms on more people
  matched_rate   the alarm rate at which each reading of the model locates as many lesions as its best rule does at ALARM_RATE
  unread         the share of the lesions without a cell that the model reads with one foot, by region, and how many of them it locates
  missed_by_the_rule   why the best rule of a reading misses the lesions that the model locates there
  one_foot_against_two_foot_rules   the model with one foot against the best of the rules that read both

Writes results/located.json:
    uv run python -m comparison.located
"""
import json
from pathlib import Path

import numpy as np

from comparison import criteria as C
from data.inaoe import REPORTED
from layer.cells import inaoe_pairs, reading_region
from lesions.build import RISE, RISES, stored_cells
from lesions.placement import LINE_ZONES, MIDFOOT_ZONES, TOE_ZONES

RESULTS = Path('results/located.json')
RULES_AT_A_RATE = {reading: [rule for rule in rules if rule not in C.LITERAL_RULES] for reading, rules in C.RULES.items()}
LOW_RATES = [0.05, 0.10, 0.20]
REGIONS = dict(hallux=['hallux'], lesser_toes=[zone for zone in TOE_ZONES if zone != 'hallux'], heads=list(LINE_ZONES), midfoot=list(MIDFOOT_ZONES), heel=['heel'])
WIDTHS_CM = {'under 2 cm': (0, 2), '2 to 3 cm': (2, 3), '3 to 4 cm': (3, 4), 'over 4 cm': (4, np.inf)}


def width_at_skin(lesions):
    """The diameter of the disc with the area of each lesion's half-peak zone on the cells."""
    cell_cm2 = inaoe_pairs()[1].prod(1)
    return 2 * np.sqrt(lesions.zone_cells * cell_cm2[lesions.foot] / np.pi)


def groups(lesions):
    regions = {region: lesions.zone.isin(zones).to_numpy() for region, zones in REGIONS.items()}
    at_skin = width_at_skin(lesions)
    widths = {width: ((at_skin >= low) & (at_skin < high)).to_numpy() for width, (low, high) in WIDTHS_CM.items()}
    return C.everyone(lesions) | regions | widths


def by_rise(table, free):
    out, feet = {}, table[(table.dataset == 'INAOE') & (table.read == 'free')].foot.nunique()
    for rise in RISES:
        lesions = C.lesion_reads(table, rise)
        found = C.located_by(free, lesions, C.DETECTORS)
        out[f'{rise:g}'] = dict(reached=lesions.weight.sum() / feet, lesions=len(lesions), located={d: C.located_share(f, lesions) for d, f in found.items()},
                                second_foot=C.second_foot(free, lesions), **C.leads(free, lesions, groups(lesions)))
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


def unread(free, lesions, directory):
    none_read = np.zeros(len(lesions), bool)
    for foot, of_foot in lesions.groupby('foot'):
        cells = stored_cells(directory, foot, reads=of_foot.cache_row)
        none_read[of_foot.index] = [not (reading_region(mask) & zone).any() for mask, zone in zip(cells['mask'], cells['zone'])]
    regions = {region: member for region, member in groups(lesions).items() if region in REGIONS}
    return dict(by_region={region: C.located_share(none_read[member], lesions[member]) for region, member in regions.items()},
                lesions=none_read.sum(), located=(C.located_by(free, lesions, ['one_foot'])['one_foot'] & none_read).sum())


def missed_by_the_rule(free, lesions):
    """Of the lesions that the model locates and the best rule of its reading does not, the share whose highest reading by the rule lies on the
    lesion under the rule's threshold, the share where it lies elsewhere under it, and the share where the rule alarms elsewhere."""
    out = {}
    for reading, rules in C.RULES.items():
        found = C.located_by(free, lesions, [reading, *rules])
        rule = max(rules, key=lambda rule: C.located_share(found[rule], lesions))
        thresholds, only = C.detector_thresholds(free, rule), found[reading] & ~found[rule]
        alarmed, on_lesion = C.fires(lesions, thresholds), C.located(lesions, dict.fromkeys(thresholds, -np.inf))
        of_them = lambda part: C.located_share(part & only, lesions) / C.located_share(only, lesions)
        out[reading] = dict(rule=rule, lesions=C.located_share(only, lesions), on_lesion=of_them(on_lesion), elsewhere=of_them(~on_lesion & ~alarmed),
                            alarm_elsewhere=of_them(~on_lesion & alarmed))
    return out


def located_readouts(directory):
    table = C.tables(directory)
    free, lesions = C.free_units(table), C.lesion_reads(table, RISE)
    return C.plain(dict(by_rise=by_rise(table, free), by_alarm_rate=by_alarm_rate(free, lesions), matched_rate=matched_rate(free, lesions),
                        unread=unread(free, lesions, directory), missed_by_the_rule=missed_by_the_rule(free, lesions), one_foot_against_two_foot_rules=C.lead(free, lesions, 'one_foot', C.RULES['two_foot'])))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(located_readouts(REPORTED / 'test'), indent=1) + '\n')
    print('wrote', RESULTS)
