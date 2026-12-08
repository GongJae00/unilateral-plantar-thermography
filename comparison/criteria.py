"""The operating point, the credit and the comparison of two detectors, which every module of comparison/ reads.

Operating point. The unit of a lesion-free alarm is a person, read on both feet, and for another camera a capture. A unit
alarms when any of its lesion-free reads reaches the detector's threshold. Every detector is set on INAOE's lesion-free
people with diabetes to alarm on ALARM_RATE of them, the share the clinical rule alarms on (comparison/alarm_rate.py), except
the literal rules, which keep 2.2 degC. A detector then locates more lesions only by reading the images better, not by alarming
more often. The model, and every detector put in its place (configs/detectors.json), also alarms on a foot that is warm as a
whole, within the same rate. With both feet that is a foot whole_foot_c warmer than the other (configs/alarm.json), the criterion
for an active Charcot foot. With one foot it is a foot warmer than its own pattern leads one to expect (alarm/whole_foot.py), by as
much as gives it the share of the alarms that the criterion takes with both feet at ALARM_RATE. The rules do without this alarm.
Those that keep the difference between the feet see a warm foot at their sites, and for those that remove it the alarm would take
from those that locate spots.

Credit. A lesion is located when the detector alarms on its foot and marks it: the cell or site of its largest value lies on the
lesion, where its own warmth is at least half of its peak, or within LOCATED_CM of the lesion's center.

Lesions. A share of lesions counts each by its weight (lesions/planting/build.py), so that a condition's lesions lie on the sole where
the condition occurs.

Comparison. The model with one foot is set against the best of RULES['one_foot'] and the model with both feet against the
best of RULES['two_foot'], the rule that locates the most of the lesions compared:
  one_range, one_atlas, one_hottest, one_itr, one_level   the one-foot rules (detectors/rules.py)
  literal, matched             the six-site difference at 2.2 degC and at the alarm rate
  anatomic_literal, anatomic   the same at the foot's own landmarks
  offset                       the six-site difference without the pair's mean offset
  tolerant                     the largest offset-removed difference to the other foot's maximum nearby
The interval is the 2.5-97.5 percentile of DRAWS resamples of people with replacement. On each draw the thresholds are
set again on the people drawn and the best rule is chosen again. CINVESTAV's captures name no person, so a session
of consecutive captures of a foot stands for one and is read on its first capture (comparison/generalization/sessions.py).

As a script the module writes results/alarm.json: the units and lesions read, each detector's thresholds and the share of
lesion-free people it alarms on.
    uv run python -m comparison.criteria
Like every module of comparison/ it reads the run in data.sets.inaoe.REPORTED. The tables of a lesions build are the lesions'
rows.csv (lesions/planting/build.py), the rules' rules.csv (detectors/rules.py) and the model's model.csv (alarm/score.py), keyed by
dataset, foot and cache_row.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm.net import READINGS
from data.sets.inaoe import REPORTED
from detectors.images.angiosomes import ANGIOSOME_DETECTORS
from detectors.rules import RULE_DEGC, STATISTICS
from lesions.planting.build import RISE, stored_reads

RESULTS = Path('results/alarm.json')
ALARM_RATE = round(json.loads(Path('results/alarm_rate.json').read_text())['alarm_rate'], 4)

# The rules by the model's reading each is set against.
RULES = dict(one_foot=['one_range', 'one_atlas', 'one_hottest', 'one_itr', 'one_level'],
             two_foot=['literal', 'matched', 'offset', 'tolerant', 'anatomic', 'anatomic_literal'])
LITERAL_RULES = {'literal', 'anatomic_literal'}
STATISTIC = dict(literal='six_site', matched='six_site', offset='six_offset', anatomic_literal='anatomic')      # of detectors/rules.py, where its name is another
DETECTORS = [*READINGS, *RULES['one_foot'], *RULES['two_foot']]     # the model's two readings are two detectors
OTHER_DETECTORS = {name: spec['reading'] for name, spec in json.loads(Path('configs/detectors.json').read_text())['detectors'].items()}
# The model and the detectors put in its place, by the reading whose operating point they take. The rules have their own, without the alarm of the whole foot.
READ_AS = {reading: reading for reading in READINGS} | OTHER_DETECTORS

KEY = ['dataset', 'foot', 'cache_row']
LOCATED_CM = 2.0
DRAWS = 2000
SEED = 20261111


def value_at_rank(values, k):
    """The kth largest value, so that k units are at or above it; above every value when k is 0."""
    ordered = np.sort(values)[::-1]
    return ordered[k - 1] if k > 0 else np.nextafter(ordered[0], np.inf)


def fires(reads, thresholds):
    """Whether a detector's output or the rise of the whole foot reaches its threshold, per read or unit."""
    return np.logical_or.reduce([np.zeros(len(reads), bool), *(reads[c].to_numpy() >= t for c, t in thresholds.items())])


def whole_foot_threshold(free, reading, rate):
    """{column: threshold} of a reading's alarm of the whole foot: the criterion with both feet, and with one foot the rise above the foot's own
    pattern that as many lesion-free units reach, in proportion to the alarm rate."""
    both = {'two_foot_whole_c': READINGS['two_foot']['whole_foot_c']}
    return both if reading == 'two_foot' else {'one_foot_whole_c': value_at_rank(free.one_foot_whole_c, round(fires(free, both).sum() * rate / ALARM_RATE))}


def beside_whole_foot(free, column, whole_foot, rate=ALARM_RATE):
    """The thresholds of the whole foot's alarm with that of a detector's output, which has the alarms that the first leaves of the alarm rate."""
    alarmed = fires(free, whole_foot)
    return whole_foot | {column: value_at_rank(free[column].to_numpy()[~alarmed], max(round(rate * len(free)) - alarmed.sum(), 0))}


def detector_thresholds(free, name, rate=ALARM_RATE):
    """{column: threshold} of one detector set on the lesion-free units at an alarm rate, the alarms of the whole foot counted in
    it; a literal rule keeps 2.2 degC."""
    column = STATISTIC.get(name, name)
    if name in LITERAL_RULES:
        return {column: RULE_DEGC}
    return beside_whole_foot(free, column, whole_foot_threshold(free, READ_AS[name], rate) if name in READ_AS else {}, rate)


def all_thresholds(free):
    return {detector: detector_thresholds(free, detector) for detector in DETECTORS}


def located(lesions, thresholds, radius_cm=LOCATED_CM):
    """Whether a detector alarms on each lesion's foot with its mark on the lesion or within radius_cm of the lesion's center; an
    infinite radius credits an alarm anywhere on the foot."""
    if np.isinf(radius_cm):
        return fires(lesions, thresholds)
    output, = [column for column in thresholds if f'{column}_cm' in lesions]      # the alarm of the whole foot has no place
    return fires(lesions, thresholds) & (np.nan_to_num(lesions[f'{output}_cm'].to_numpy(float), nan=np.inf) <= radius_cm)


def located_by(free, lesions, detectors, rate=ALARM_RATE, radius_cm=LOCATED_CM):
    """{detector: whether it locates each lesion} at the thresholds the lesion-free units set."""
    return {d: located(lesions, detector_thresholds(free, d, rate), radius_cm) for d in detectors}


def located_share(found, lesions):
    return (found * lesions.weight).sum() / lesions.weight.sum()


def resamples(free, lesions):
    """DRAWS resamples of people with replacement: the lesion-free units of the people drawn, and how often each lesion's person was drawn."""
    persons = free.person.unique()
    units, of_lesion = [np.flatnonzero(free.person == person) for person in persons], pd.Index(persons).get_indexer(lesions.person)
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        drawn = rng.choice(len(persons), len(persons))
        yield free.iloc[np.concatenate([units[person] for person in drawn])], np.bincount(drawn, minlength=len(persons))[of_lesion]


def comparison(free, lesions, groups, method, against, rate=ALARM_RATE, radius_cm=LOCATED_CM, thresholds=None):
    """Located share of `method` and of the best of `against` on each lesion group and their difference, with the interval of each. The thresholds are set on every
    resample at the alarm rate, or are the given ones on all of them. free: one row per lesion-free unit with its person; a group is a
    membership per lesion."""
    fixed = thresholds and {detector: located(lesions, thresholds[detector], radius_cm) for detector in (method, *against)}

    def group_leads(units, drawn):
        found = fixed or located_by(units, lesions, [method, *against], rate, radius_cm)
        out = {}
        for group, member in groups.items():
            w = drawn * member * lesions.weight.to_numpy()
            sensitivity = {d: (f * w).sum() / w.sum() for d, f in found.items()}
            best = max(against, key=sensitivity.get)
            out[group] = (sensitivity[method], sensitivity[best], best)
        return out

    shares = {group: [] for group in groups}
    for units, drawn in resamples(free, lesions):
        for group, (m, b, _) in group_leads(units, drawn).items():
            shares[group].append((m, b, m - b))
    ends = {group: np.percentile(drawn, [2.5, 97.5], 0).T.tolist() for group, drawn in shares.items()}
    return {group: dict(method=m, method_ends=ends[group][0], best=b, best_ends=ends[group][1], rule=rule, gap=m - b, low=ends[group][2][0], high=ends[group][2][1])
            for group, (m, b, rule) in group_leads(free, np.ones(len(lesions))).items()}


def everyone(reads):
    return {'all': np.ones(len(reads), bool)}


def lead(free, lesions, method, against, **operating_point):
    """comparison over all the lesions."""
    return comparison(free, lesions, everyone(lesions), method, against, **operating_point)['all']


def leads(free, lesions, groups, rules=RULES, **operating_point):
    """{reading: the model in that reading against the best of its rules on each group}."""
    return {reading: comparison(free, lesions, groups, reading, of_reading, **operating_point) for reading, of_reading in rules.items()}


def overall_leads(free, lesions, **operating_point):
    """{reading: the model in that reading against the best of its rules over all the lesions}."""
    return {reading: groups['all'] for reading, groups in leads(free, lesions, everyone(lesions), **operating_point).items()}


def second_foot(free, lesions, **operating_point):
    """What the other foot adds over all the lesions: the model with both feet against the model with one."""
    return lead(free, lesions, 'two_foot', ['one_foot'], **operating_point)


def tables(directory):
    """Every read of a lesions build with its rule statistics, the model's output in its two readings, and the person it is
    resampled with."""
    rows = stored_reads(directory).merge(pd.read_csv(directory / 'rules.csv'), on=KEY, how='left').merge(pd.read_csv(directory / 'model.csv'), on=KEY, how='left')
    rows['person'] = rows.unit
    cinvestav = rows.dataset == 'CINVESTAV'
    if cinvestav.any():
        session = pd.read_csv(directory / 'cinvestav_sessions.csv', index_col='name').session
        rows.loc[cinvestav, 'person'] = 'session ' + session.loc[rows.name[cinvestav]].astype(str).to_numpy()
        rows = rows[~cinvestav | rows.name.isin(session.reset_index().groupby('session').name.min())]
    return rows.reset_index(drop=True)


def free_units(table, dataset='INAOE'):
    """Largest lesion-free readout of each unit, over both feet as targets: an INAOE person, or another camera's
    capture."""
    part = table[(table.dataset == dataset) & (table.read == 'free')]
    readouts = [c for c in [*STATISTICS, *ANGIOSOME_DETECTORS, *READ_AS, *(f'{reading}_whole_c' for reading in READINGS)] if c in table]
    return part.groupby('unit' if dataset == 'INAOE' else 'name').agg({c: 'max' for c in readouts} | {'person': 'first'}).reset_index()


def lesion_reads(table, rise=RISE, dataset='INAOE', condition='pre_ulcer'):
    """A dataset's lesions of one condition at one peak rise."""
    return table[(table.read == 'lesion') & (table.dataset == dataset) & (table.condition == condition) & (table.rise_c == rise)].reset_index(drop=True)


def plain(value):
    """numpy scalars as Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def operating_point(directory):
    reads, table = stored_reads(directory), tables(directory)
    free, free_feet = free_units(table), table[(table.read == 'free') & (table.dataset == 'INAOE')]
    thresholds = all_thresholds(free)
    lesions = table[(table.read == 'lesion') & (table.dataset == 'INAOE')]
    return plain(dict(people=len(free), feet=lesions.foot.nunique(),
                      lesions={condition: {f'{rise:g}': len(part) for rise, part in of.groupby('rise_c')} for condition, of in lesions.groupby('condition')},
                      captures=reads.groupby('dataset').name.nunique().to_dict(),
                      cinvestav_sessions=table.person[table.dataset == 'CINVESTAV'].nunique(),
                      thresholds=thresholds, lesion_free_alarm={d: fires(free, t).mean() for d, t in thresholds.items()},
                      lesion_free_foot_alarm={d: fires(free_feet, t).mean() for d, t in thresholds.items()}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(operating_point(REPORTED / 'test'), indent=1) + '\n')
    print('wrote', RESULTS)
