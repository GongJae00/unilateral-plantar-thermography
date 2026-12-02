"""The operating point, the credit and the comparison of two detectors, which every module of this folder reads.

Operating point. The unit of a lesion-free alarm is a person, read on both feet, and for another camera a capture. A unit
alarms when any of its lesion-free reads reaches the detector's threshold. Every detector is set on INAOE's lesion-free
people with diabetes to alarm on SHARE of them (alarm/thresholds.py), except the literal rules, which keep 2.2 degC. A
detector with a toe and a body output has a threshold for each.

Credit. A lesion is located when the detector alarms on its foot and the detector's peak, the cell of the output that
exceeds its threshold more or the rule's site or cell, lies within LOCATED_CM of the lesion's center.

Comparison. The model with both feet is set against the strongest of RULES['two_foot'] and the model with one foot
against the best of RULES['one_foot'], the rule that locates the most of the lesions compared:
  literal, matched             the six-site difference at 2.2 degC and at the alarm rate
  anatomic_literal, anatomic   the same at the foot's own landmarks
  offset                       the six-site difference without the pair's mean offset
  tolerant                     the largest offset-removed difference to the other foot's warmest cell nearby
  one_range, one_atlas, one_hottest, one_itr   the one-foot rules (detectors/rules.py)
The interval is the 2.5-97.5 percentile of DRAWS resamples of people with replacement. On each draw the thresholds are
set again on the people drawn and the strongest rule is chosen again. CINVESTAV's captures name no person, so a session
of consecutive captures of a foot stands for one and is read on its first capture (data/sessions.py).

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

from alarm.net import CONFIG, READINGS
from alarm.thresholds import split_thresholds, threshold
from data.inaoe import REPORTED
from detectors.rules import RULE_DEGC, STATISTICS
from lesions.build import RISE, stored_reads

SHARE = CONFIG['alarm_share']
RESULTS = Path('results/alarm.json')

RULES = dict(two_foot=['literal', 'matched', 'offset', 'tolerant', 'anatomic', 'anatomic_literal'],     # by the model's reading each is set against
             one_foot=['one_range', 'one_atlas', 'one_hottest', 'one_itr'])
LITERAL_RULES = {'literal', 'anatomic_literal'}
RULE_COLUMN = dict(literal='six_site', matched='six_site', offset='six_offset', anatomic_literal='anatomic')   # where it is not the name
DETECTORS = [*READINGS, *RULES['one_foot'], *RULES['two_foot']]     # the model's two readings are two detectors
# the other detectors, each with a toe and a body output as the model has, by the reading each is compared with
OTHER_DETECTORS = {name: spec['reading'] for name, spec in json.loads(Path('configs/detectors.json').read_text())['detectors'].items()}
# the share of people the toe output alarms on; 'flat' is the two-foot reading with a flat other foot (comparison/conditions.py)
TOE_SHARE = {reading: recipe['toe_share'] for reading, recipe in READINGS.items()}
TOE_SHARE |= {name: TOE_SHARE[reading] for name, reading in (OTHER_DETECTORS | dict(flat='two_foot')).items()}

KEY = ['dataset', 'foot', 'cache_row']
DATASETS = ['INAOE', 'IAC', 'CINVESTAV']
LOCATED_CM = 2.0
DRAWS = 2000
SEED = 20261111


def detector_thresholds(free, share, name, toe_share=None):
    """{column: threshold} of one detector set on the lesion-free units at one share: the two outputs of a detector that
    splits its alarms at toe_share, a literal rule at 2.2 degC, any other rule at the share."""
    if name in TOE_SHARE:
        toe, body = (f'{name}_{part}' for part in ('toe', 'body'))
        toe_share = TOE_SHARE[name] if toe_share is None else toe_share
        return dict(zip([toe, body], split_thresholds(free[toe].to_numpy(), free[body].to_numpy(), share, toe_share, SHARE)))
    column = RULE_COLUMN.get(name, name)
    return {column: RULE_DEGC if name in LITERAL_RULES else threshold(free[column].to_numpy(), share)}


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


def located_by(free, lesions, detectors, share=SHARE, toe_share=None, radius_cm=LOCATED_CM):
    """{detector: whether it locates each lesion} at the thresholds the lesion-free units set."""
    return {d: located(lesions, detector_thresholds(free, share, d, toe_share), radius_cm) for d in detectors}


def comparison(free, lesions, groups, method, against, share=SHARE, toe_share=None, radius_cm=LOCATED_CM):
    """Located share of `method` minus that of the best of `against` on each lesion group, with its interval. free: one
    row per lesion-free unit with its person; a group is a membership or a weight per lesion."""
    persons = free.person.unique()
    free_rows = {p: np.where(free.person.to_numpy() == p)[0] for p in persons}

    def leads(units, weights):
        found = located_by(units, lesions, [method, *against], share, toe_share, radius_cm)
        out = {}
        for group, member in groups.items():
            w = weights * member
            sensitivity = {d: (f * w).sum() / w.sum() for d, f in found.items()}
            best = max(against, key=sensitivity.get)
            out[group] = (sensitivity[method], sensitivity[best], best)
        return out

    point = leads(free, np.ones(len(lesions)))
    rng = np.random.default_rng(SEED)
    spread = {g: [] for g in groups}
    for _ in range(DRAWS):
        drawn = rng.choice(persons, len(persons))
        weights = lesions.person.map(pd.Series(drawn).value_counts()).fillna(0).to_numpy()
        for g, (m, b, _) in leads(free.iloc[np.concatenate([free_rows[p] for p in drawn])], weights).items():
            spread[g].append(m - b)
    return {g: dict(method=m, best=b, rule=r, gap=m - b, low=np.percentile(spread[g], 2.5), high=np.percentile(spread[g], 97.5))
            for g, (m, b, r) in point.items()}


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


def free_units(table, dataset, outline=None):
    """Largest lesion-free readout of each unit, over both feet as targets: an INAOE person, or another camera's capture
    on one outline."""
    part = table[(table.dataset == dataset) & (table.read == 'free')]
    if outline:
        part = part[part.outline == outline]
    outputs = [f'{name}_{part}' for name in TOE_SHARE for part in ('toe', 'body')]
    readouts = [c for c in [*STATISTICS, *outputs] if c in table]
    return part.groupby('unit' if dataset == 'INAOE' else 'name').agg({c: 'max' for c in readouts} | {'person': 'first'}).reset_index()


def lesion_reads(table, rise=RISE):
    """INAOE's lesion reads at one peak rise."""
    return table[(table.read == 'lesion') & (table.dataset == 'INAOE') & (table.amplitude == rise)].reset_index(drop=True)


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
    thresholds = {d: detector_thresholds(free, SHARE, d) for d in DETECTORS}
    return plain(dict(people=len(free), feet=lesions.foot.nunique(), lesions_per_rise=len(lesions),
                      captures={d: dict(used=used[d], left_out=left_out[d]) for d in DATASETS},
                      cinvestav_sessions=table.person[table.dataset == 'CINVESTAV'].nunique(),
                      alarm_share=SHARE, toe_share={reading: TOE_SHARE[reading] for reading in READINGS},
                      thresholds=thresholds, lesion_free_alarm={d: fires(free, t).mean() for d, t in thresholds.items()}))


if __name__ == '__main__':
    RESULTS.write_text(json.dumps(operating_point(REPORTED / 'lesions'), indent=1) + '\n')
    print('wrote', RESULTS)
