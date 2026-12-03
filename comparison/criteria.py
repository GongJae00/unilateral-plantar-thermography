"""The operating point, the credit and the comparison of two detectors, which every module of this folder reads.

Operating point. The unit of a lesion-free alarm is a person, read on both feet, and for another camera a capture. A unit
alarms when any of its lesion-free reads reaches the detector's threshold. Every detector is set on INAOE's lesion-free
people with diabetes to alarm on ALARM_RATE of them (alarm/thresholds.py), the share the clinical rule alarms on
(comparison/alarm_rate.py), except the literal rules, which keep 2.2 degC. A detector with a toe and a body output has a
threshold for each.

Credit. A lesion is located when the detector alarms on its foot and the detector's peak, the cell of the output that
exceeds its threshold more or the rule's site or cell, lies within LOCATED_CM of the lesion's center.

Comparison. The model with both feet is set against the strongest of RULES['two_foot'] and the model with one foot
against the best of RULES['one_foot'], the rule that locates the most of the lesions compared:
  literal, matched             the six-site difference at 2.2 degC and at the alarm rate
  anatomic_literal, anatomic   the same at the foot's own landmarks
  offset                       the six-site difference without the pair's mean offset
  tolerant                     the largest offset-removed difference to the other foot's maximum nearby
  one_range, one_atlas, one_hottest, one_itr   the one-foot rules (detectors/rules.py)
The interval is the 2.5-97.5 percentile of DRAWS resamples of people with replacement. On each draw the thresholds are
set again on the people drawn and the strongest rule is chosen again. CINVESTAV's captures name no person, so a session
of consecutive captures of a foot stands for one and is read on its first capture (comparison/sessions.py).

As a script the module writes results/alarm.json: the units and lesions read, each detector's thresholds and the share of
lesion-free people it alarms on.
    uv run python -m comparison.criteria
Like every module of this folder it reads the run in data.inaoe.REPORTED. The tables of a lesions build are the lesions'
rows.csv (lesions/build.py), the rules' rules.csv (detectors/rules.py) and the model's alarm_two_foot.csv and
alarm_one_foot.csv (alarm/score.py), keyed by dataset, foot and cache_row.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm.net import READINGS
from alarm.thresholds import split_thresholds, threshold
from data.inaoe import REPORTED
from detectors.angiosomes import ANGIOSOME_DETECTORS
from detectors.rules import RULE_DEGC, STATISTICS
from lesions.build import RISE, stored_reads

RESULTS = Path('results/alarm.json')
ALARM_RATE = round(json.loads(Path('results/alarm_rate.json').read_text())['alarm_rate'], 4)

# The rules by the model's reading each is set against, each with the statistic of detectors/rules.py it thresholds.
RULES = dict(two_foot=dict(literal='six_site', matched='six_site', offset='six_offset', tolerant='tolerant', anatomic='anatomic', anatomic_literal='anatomic'),
             one_foot=dict(one_range='one_range', one_atlas='one_atlas', one_hottest='one_hottest', one_itr='one_itr'))
LITERAL_RULES = {'literal', 'anatomic_literal'}
RULE_STATISTIC = RULES['two_foot'] | RULES['one_foot'] | {name: name for name in ANGIOSOME_DETECTORS}
DETECTORS = [*READINGS, *RULES['one_foot'], *RULES['two_foot']]     # the model's two readings are two detectors
# The other detectors, each with a toe and a body output as the model has, by the reading each is compared with, whose
# toe alarm rate it takes; 'flat' is the two-foot reading with a flat other foot (comparison/conditions.py).
OTHER_DETECTORS = {name: spec['reading'] for name, spec in json.loads(Path('configs/detectors.json').read_text())['detectors'].items()}
READ_AS = dict(two_foot='two_foot', one_foot='one_foot', flat='two_foot') | OTHER_DETECTORS
TOE_ALARM_RATE = {name: READINGS[reading]['toe_alarm_rate'] for name, reading in READ_AS.items()}
ONE_THRESHOLD = {f'{reading}_one_threshold': reading for reading in READINGS}       # the model with one threshold over the whole sole

KEY = ['dataset', 'foot', 'cache_row']
DATASETS = ['INAOE', 'IAC', 'CINVESTAV']
LOCATED_CM = 2.0
DRAWS = 2000
SEED = 20261111


def detector_thresholds(free, name, rate=ALARM_RATE):
    """{column: threshold} of one detector set on the lesion-free units at an alarm rate: a detector with two outputs gives
    the toe output the part its TOE_ALARM_RATE is of ALARM_RATE, the model of ONE_THRESHOLD sets both outputs at one, and a
    literal rule keeps 2.2 degC."""
    if name in ONE_THRESHOLD:
        toe, body = f'{ONE_THRESHOLD[name]}_toe', f'{ONE_THRESHOLD[name]}_body'
        return dict.fromkeys([toe, body], threshold(np.maximum(free[toe], free[body]).to_numpy(), rate))
    if name in TOE_ALARM_RATE:
        toe, body = f'{name}_toe', f'{name}_body'
        return dict(zip([toe, body], split_thresholds(free[toe].to_numpy(), free[body].to_numpy(), rate, TOE_ALARM_RATE[name] / ALARM_RATE)))
    column = RULE_STATISTIC[name]
    return {column: RULE_DEGC if name in LITERAL_RULES else threshold(free[column].to_numpy(), rate)}


def fires(reads, thresholds):
    """Whether any of a detector's outputs reaches its threshold, per read or unit."""
    return np.logical_or.reduce([reads[c].to_numpy() >= t for c, t in thresholds.items()])


def peak_cm(lesions, thresholds):
    """Distance in cm from a detector's peak to each lesion's center: the peak of whichever output reaches furthest over
    its threshold anywhere on the foot."""
    margins = np.stack([lesions[f'{c}_foot'].to_numpy() - t for c, t in thresholds.items()], 1)
    distances = np.stack([lesions[f'{c}_peak_cm'].to_numpy() for c in thresholds], 1)
    return np.take_along_axis(distances, margins.argmax(1)[:, None], 1)[:, 0]


def located(lesions, thresholds, radius_cm=LOCATED_CM):
    """Whether a detector alarms on each lesion's foot with its peak within radius_cm of the lesion's center; an infinite
    radius credits an alarm anywhere on the foot."""
    return fires(lesions, {f'{c}_foot': t for c, t in thresholds.items()}) & (peak_cm(lesions, thresholds) <= radius_cm)


def located_by(free, lesions, detectors, rate=ALARM_RATE, radius_cm=LOCATED_CM):
    """{detector: whether it locates each lesion} at the thresholds the lesion-free units set."""
    return {d: located(lesions, detector_thresholds(free, d, rate), radius_cm) for d in detectors}


def resamples(free, lesions, size=None):
    """DRAWS resamples of people with replacement, as many as there are or `size`: the lesion-free units of the people drawn,
    and how often each lesion's person was drawn."""
    persons = free.person.unique()
    size = size or len(persons)
    units = {person: np.flatnonzero(free.person == person) for person in persons}
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        drawn = rng.choice(persons, size)
        yield free.iloc[np.concatenate([units[person] for person in drawn])], lesions.person.map(pd.Series(drawn).value_counts()).fillna(0).to_numpy()


def comparison(free, lesions, groups, method, against, **operating_point):
    """Located share of `method` minus that of the best of `against` on each lesion group, with its interval, at
    located_by's operating point. free: one row per lesion-free unit with its person; a group is a membership or a weight
    per lesion."""
    def group_leads(units, weights):
        found = located_by(units, lesions, [method, *against], **operating_point)
        out = {}
        for group, member in groups.items():
            w = weights * member
            sensitivity = {d: (f * w).sum() / w.sum() for d, f in found.items()}
            best = max(against, key=sensitivity.get)
            out[group] = (sensitivity[method], sensitivity[best], best)
        return out

    gaps = {group: [] for group in groups}
    for units, weights in resamples(free, lesions):
        for group, (m, b, _) in group_leads(units, weights).items():
            gaps[group].append(m - b)
    return {group: dict(method=m, best=b, rule=rule, gap=m - b, low=np.percentile(gaps[group], 2.5), high=np.percentile(gaps[group], 97.5))
            for group, (m, b, rule) in group_leads(free, np.ones(len(lesions))).items()}


def everyone(reads):
    return {'all': np.ones(len(reads), bool)}


def lead(free, lesions, method, against):
    """comparison over all the lesions."""
    return comparison(free, lesions, everyone(lesions), method, against)['all']


def leads(free, lesions, groups, rules=RULES, **operating_point):
    """{reading: the model in that reading against the best of its rules}."""
    return {reading: comparison(free, lesions, groups, reading, of_reading, **operating_point) for reading, of_reading in rules.items()}


def tables(directory):
    """Every read of a lesions build with its rule statistics and the model's outputs in its two readings (columns
    two_foot_ and one_foot_), and the person it is resampled with."""
    rows = stored_reads(directory).merge(pd.read_csv(directory / 'rules.csv'), on=KEY, how='left')
    for reading in READINGS:
        outputs = pd.read_csv(directory / f'alarm_{reading}.csv').rename(columns=lambda c: c if c in KEY else f'{reading}_{c}')
        rows = rows.merge(outputs, on=KEY, how='left')
    rows['person'] = rows.unit
    cinvestav = rows.dataset == 'CINVESTAV'
    if cinvestav.any():
        session = pd.read_csv(directory / 'cinvestav_sessions.csv', index_col='name').session
        rows.loc[cinvestav, 'person'] = 'session ' + session.loc[rows.name[cinvestav]].astype(str).to_numpy()
        rows = rows[~cinvestav | rows.name.isin(session.reset_index().groupby('session').name.min())]
    return rows.reset_index(drop=True)


def free_units(table, dataset):
    """Largest lesion-free readout of each unit, over both feet as targets: an INAOE person, or another camera's
    capture."""
    part = table[(table.dataset == dataset) & (table.read == 'free')]
    outputs = [f'{name}_{part}' for name in TOE_ALARM_RATE for part in ('toe', 'body')]
    readouts = [c for c in [*STATISTICS, *ANGIOSOME_DETECTORS, *outputs] if c in table]
    return part.groupby('unit' if dataset == 'INAOE' else 'name').agg({c: 'max' for c in readouts} | {'person': 'first'}).reset_index()


def lesion_reads(table, rise=RISE, dataset='INAOE'):
    """A dataset's lesion reads at one peak rise."""
    return table[(table.read == 'lesion') & (table.dataset == dataset) & (table.amplitude == rise)].reset_index(drop=True)


def plain(value):
    """numpy scalars as Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def operating_point(directory):
    reads, table = stored_reads(directory), tables(directory)
    free, lesions = free_units(table, 'INAOE'), lesion_reads(table)
    used = reads.groupby('dataset').name.nunique()
    left_out = pd.read_csv(directory / 'excluded.csv').dataset.value_counts().reindex(DATASETS, fill_value=0)
    thresholds = {d: detector_thresholds(free, d) for d in DETECTORS}
    return plain(dict(people=len(free), feet=lesions.foot.nunique(), lesions_per_rise=len(lesions),
                      captures={d: dict(used=used[d], left_out=left_out[d]) for d in DATASETS},
                      cinvestav_sessions=table.person[table.dataset == 'CINVESTAV'].nunique(),
                      toe_alarm_rate={reading: TOE_ALARM_RATE[reading] for reading in READINGS},
                      thresholds=thresholds, lesion_free_alarm={d: fires(free, t).mean() for d, t in thresholds.items()}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(operating_point(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
