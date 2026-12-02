"""The final comparison: the learned alarm against the clinical rule's strongest form on the same virtual lesions, read
as the criteria C1-C6 and C8, which were written down before the comparison was run. The reading region, the toe shares
and the threshold refit they are read on are those of records/real_lesion_protocol.json, addendum 9. Writes
results/alarm.json.

Units: an INAOE subject with diabetes (two feet, each the target against the other); an external capture (both feet as
targets) for alarms, its person for resampling (IAC person; malh12 session, since the set gives no persons and repeats feet over consecutive captures: comparison/sessions.py groups its captures into sessions, and a session is read on its first capture). A unit alarms
when any of its lesion-free reads reaches the threshold; a lesion is caught when the readout in its zone does. The
one-foot block (C6 credits) also credits a lesion in two other ways, at the same thresholds: on the foot, when the
readout anywhere on the foot reaches the threshold, and located, when it does and the detector's peak lies within
LOCATED_CM of the lesion's centre (the centroid of its zone's cells). A net's peak is the cell of whichever output has
the larger margin over its threshold, a rule's the cell or site where its statistic is taken (comparison/rules.py).

Every detector alarms on the same share of INAOE's lesion-free subjects with diabetes, the 2.2 degC six-site rule's own
share on the registered grid, 0.3197, fixed before the layer (alarm.thresholds; on the cells the rule alarms on 0.279, 34 of 122),
except the literal rules, which keep 2.2 degC. At an external site's own threshold (C4) the
share is the literal rule's share of that site's lesion-free captures. The strongest rule is the best of RULES for each
comparison and each resample, chosen after the fact, which favours the rule:
  literal, matched   the six-site statistic at 2.2 degC and at the share
  offset, tolerant   the six-site statistic on the offset-removed difference, and the tolerant pixel rule, at the share
  anatomic, anatomic_literal   the six-site statistic at the foot's own landmarks, at the share and at 2.2 degC
The final alarm is the two-foot net with its toe and body outputs (alarm.thresholds.split_thresholds); the one-foot net is
split the same way and set against the one-foot rules one_range and one_atlas, and in the one-foot block also against
the hottest cell and Lavery 2019's range of six sites of one foot (PLACED_RULES).
Intervals: paired resampling of persons (DRAWS draws), thresholds refit on each draw's lesion-free units and the
strongest rule chosen again on each draw; 2.5-97.5 percentiles. malh12 is resampled by session; if one person came for several
sessions, its intervals are too narrow. C1 counts every capture the lesions build kept, before the sessions.

The tables, keyed by dataset, foot and cache_row, are the lesions build's rows.csv (the reads and their lesions), the
rule statistics rules.csv (comparison/rules.py) and the nets' readouts net_<folder>.csv and net_<folder>_one_foot.csv
(alarm/score.py), the folders those of configs/alarm.json. The default folder holds the stored reads lesion_v3
(lesions/build.py reproduces them) with the rule statistics and net readouts over the layer's reading region, each also
over the foot with its peak. This stage is run as
    uv run python -m comparison.criteria --tables <folder>
and README.md gives the order of all the stages, from the frozen layer to the figures.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alarm.net import mode_recipes
from alarm.score import table_name
from alarm.thresholds import split_thresholds, threshold
from comparison.rules import RULE_DEGC, STATISTICS
from lesions.placement import TOE_ZONES, ZONES

CONFIG = json.loads(Path('configs/alarm.json').read_text())
SHARE = CONFIG['alarm_share']
ALARM = mode_recipes(CONFIG)     # the one net's two modes, whose tables the reported numbers read
STOCK = CONFIG['stock']          # the retired pair of nets, whose tables the explore records before the one net read
MODE_OF = {'final': 'two_foot', 'one_net': 'one_foot'}   # each mode's detector name in the tables, the stock pair's too
TOE_SHARE = {net: ALARM[mode]['toe_share'] for net, mode in MODE_OF.items()}   # each mode's toe share of the units
RUNS = Path(__file__).resolve().parents[1] / 'runs'
TABLES = RUNS / 'explore_2026-12-02/outline_port_N367/focal'
KINDS_TABLES = TABLES.parent / 'kinds'
STOCK_TABLES = RUNS / 'explore_2026-11-11/lesion_v3_reading_peaks'   # the build on the outline before N364's, whose stock-pair tables the explore records read
RESULTS = Path('results/alarm.json')

AMPLITUDE = 2.0          # degC, the peak rise the criteria read
RULES = ['literal', 'matched', 'offset', 'tolerant', 'anatomic', 'anatomic_literal']
RULE_COLUMN = dict(literal='six_site', matched='six_site', offset='six_offset', tolerant='tolerant', anatomic='anatomic',
                   anatomic_literal='anatomic')
LITERAL_RULES = {'literal', 'anatomic_literal'}
RULE_ZONES = ['hallux', 'MTH1', 'MTH3_4', 'MTH5', 'midfoot_lateral', 'heel']   # the six clinical sites
SPLIT = {'final': 'net', 'one_net': 'one'}       # two-output detectors and their column prefix
ONE_FOOT_RULES = ['one_range', 'one_atlas']
PLACED_RULES = [*ONE_FOOT_RULES, 'one_hottest', 'one_itr']   # the one-foot rules of the one-foot block
CREDITS = ['at the lesion', 'on the foot', 'located']
LOCATED_CM = 2.0
NEAR_CM = [1.0, LOCATED_CM]
ZONE_GROUPS = dict(toes=list(TOE_ZONES), heads=['MTH1', 'MTH2', 'MTH3_4', 'MTH5'], midfoot=['midfoot_central', 'midfoot_lateral'],
                   heel=['heel'])
DETECTOR_COLUMNS = [*STATISTICS, 'net_toe', 'net_body', 'one_toe', 'one_body']
DATASETS = ['INAOE', 'IAC', 'malh12']
OUTLINES = ['consensus', 'given']
DRAWS = 2000
SEED = 20261111
TRANSFER = ['final', 'matched', 'anatomic']   # the detectors read after few-image threshold transfer
TRANSFER_SIZES = [5, 10, 20]
TRANSFER_DRAWS = 500
TOE_BUDGET = [0.0, 0.06, 0.09, 0.12, 0.16, 0.20, 0.24, 0.28]   # the toe output's share of the units, for the budget curve
SHARES = [0.05, 0.067, 0.10, 0.16, 0.20, 0.25, SHARE]    # alarm rates for the lead's dependence on the operating point
DETECTORS = ['final', 'one_net', *PLACED_RULES, *RULES]   # the model in both modes and every rule, in the records' order
SHARED_RULES = [r for r in RULES if r not in LITERAL_RULES]   # the rules set at the share, not at 2.2 degC
# Incident plantar ulcers by site, Ledoux et al. 2013 (J Diabetes Complications 27:621, Table 2; 47 ulcers): hallux 19,
# lesser toes 5, first head 3, second to fourth heads 5, fifth head 4, lateral midfoot 1, medial midfoot 0, heel 10.
# The five on the second to fourth heads are split between the MTH2 and MTH3_4 zones by head count, 1:2.
ULCER_SITES = {'hallux': 19, 'toes2_5': 5, 'MTH1': 3, 'MTH2': 5 / 3, 'MTH3_4': 10 / 3, 'MTH5': 4,
               'midfoot_lateral': 1, 'midfoot_central': 0, 'heel': 10}


def detector_thresholds(free, share, name, toe_share=None):
    """{column: threshold} of one detector set on the lesion-free units at one share: a two-output net split between its
    toe and body outputs, a literal rule at 2.2 degC, any other statistic at the share."""
    if name in SPLIT:
        toe, body = f'{SPLIT[name]}_toe', f'{SPLIT[name]}_body'
        toe_share = TOE_SHARE[name] if toe_share is None else toe_share
        return dict(zip([toe, body], split_thresholds(free[toe].to_numpy(), free[body].to_numpy(), share, toe_share, SHARE)))
    column = RULE_COLUMN.get(name, name)
    return {column: RULE_DEGC if name in LITERAL_RULES else threshold(free[column].to_numpy(), share)}


def fires(reads, thresholds):
    """Whether any of a detector's outputs reaches its threshold, per read or unit."""
    return np.logical_or.reduce([reads[c].to_numpy() >= t for c, t in thresholds.items()])


def peak_cm(lesions, thresholds):
    """Distance in cm from a detector's peak to each lesion's centre: the peak of whichever output reaches furthest over
    its threshold anywhere on the foot."""
    margins = np.stack([lesions[f'{c}_foot'].to_numpy() - t for c, t in thresholds.items()], 1)
    distances = np.stack([lesions[f'{c}_peak_cm'].to_numpy() for c in thresholds], 1)
    return np.take_along_axis(distances, margins.argmax(1)[:, None], 1)[:, 0]


def credited(lesions, thresholds, credit):
    """Whether a detector is credited with each lesion (CREDITS): its readout in the lesion's zone reaches the threshold,
    its readout anywhere on the foot does, or that and its peak lies within LOCATED_CM of the lesion's centre."""
    if credit == 'at the lesion':
        return fires(lesions, thresholds)
    on_foot = fires(lesions, {f'{c}_foot': t for c, t in thresholds.items()})
    if credit == 'on the foot':
        return on_foot
    return on_foot & (peak_cm(lesions, thresholds) <= LOCATED_CM)


def alarms(free, lesions, share, detectors, toe_share=None, credit='at the lesion'):
    """{detector: (lesion-free unit alarms, lesions caught)} as boolean arrays at one share."""
    out = {}
    for name in detectors:
        thresholds = detector_thresholds(free, share, name, toe_share)
        out[name] = (fires(free, thresholds), credited(lesions, thresholds, credit))
    return out


def comparison(free, lesions, share_of, groups, method, against, draws=DRAWS, seed=SEED, toe_share=None, credit='at the lesion'):
    """Catch of `method` minus the best of `against` on each lesion group: point value and resampled interval.
    free: one row per unit with its person; lesions with their person; share_of(free) gives the alarm rate; a group is
    a membership or a weight per lesion."""
    persons = free.person.unique()
    free_rows = {p: np.where(free.person.to_numpy() == p)[0] for p in persons}

    def gaps(f, weights):
        caught = alarms(f, lesions, share_of(f), [method, *against], toe_share, credit)
        out = {}
        for group, member in groups.items():
            w = weights * member
            catch = {d: (caught[d][1] * w).sum() / w.sum() for d in [method, *against]}
            best = max(against, key=lambda d: catch[d])
            out[group] = (catch[method], catch[best], best)
        return out

    point = gaps(free, np.ones(len(lesions)))
    rng = np.random.default_rng(seed)
    spread = {g: [] for g in groups}
    for _ in range(draws):
        drawn = rng.choice(persons, len(persons))
        counts = pd.Series(drawn).value_counts()
        weights = lesions.person.map(counts).fillna(0).to_numpy()
        for g, (m, b, _) in gaps(free.iloc[np.concatenate([free_rows[p] for p in drawn])], weights).items():
            spread[g].append(m - b)
    return {g: dict(method=m, best=b, rule=r, gap=m - b, low=np.percentile(spread[g], 2.5), high=np.percentile(spread[g], 97.5))
            for g, (m, b, r) in point.items()}


def located_gap(free, lesions, method, against):
    """comparison over all lesions with located credit at the rule's alarm rate: the paper's lead of one detector."""
    return comparison(free, lesions, lambda units: SHARE, {'all': np.ones(len(lesions), bool)}, method, against, credit='located')['all']


def transfer(free, inaoe_free, thresholds, size, draws=TRANSFER_DRAWS, seed=SEED):
    """Few-image threshold transfer (protocol addendum 6) on one site's lesion-free captures: each draw takes `size`
    captures as a new clinic's lesion-free images, shifts each output's INAOE threshold by the median of their maxima
    minus the median of INAOE's lesion-free subject maxima, and reads the alarm rate on the other captures.
    thresholds: {detector: {column: INAOE threshold}}. {detector: realised alarm per draw}. No lesion and no label of
    the site enters."""
    rng = np.random.default_rng(seed)
    inaoe_median = {c: np.median(inaoe_free[c]) for th in thresholds.values() for c in th}
    largest = {c: free[c].to_numpy() for c in inaoe_median}
    realised = {d: [] for d in thresholds}
    for _ in range(draws):
        pick = rng.choice(len(free), size, replace=False)
        rest = np.setdiff1d(np.arange(len(free)), pick)
        for d, th in thresholds.items():
            shifted = {c: t + np.median(largest[c][pick]) - inaoe_median[c] for c, t in th.items()}
            realised[d].append(np.logical_or.reduce([largest[c][rest] >= t for c, t in shifted.items()]).mean())
    return {d: np.array(v) for d, v in realised.items()}


def tables(directory, recipes=ALARM):
    """Every read of rows.csv with its rule statistics and the readouts of the recipes' two-foot and one-foot nets (net_
    and one_ before the score columns)."""
    # lesion_v3's rows.csv also holds the rule statistics its build read; the ones read here are rules.csv's
    rows = pd.read_csv(directory / 'rows.csv', keep_default_na=False, low_memory=False, usecols=lambda c: c not in STATISTICS)
    rows = rows[rows.read.isin(['free', 'lesion']) & (rows.cache_row != '')].astype({'cache_row': int, 'foot': int})
    key = ['dataset', 'foot', 'cache_row']
    for path, prefix in [(directory / 'rules.csv', ''),
                         (directory / table_name(recipes['two_foot']), 'net_'),
                         (directory / table_name(recipes['one_foot']), 'one_')]:
        scores = pd.read_csv(path)
        rows = rows.merge(scores.rename(columns={c: prefix + c for c in scores.columns if c not in key}), on=key, how='left')
    numeric = ['amplitude', 'diameter_cm', 'aspect', 'n_lobes']
    rows[numeric] = rows[numeric].apply(pd.to_numeric, errors='coerce')
    # malh12 gives no subject and repeats feet: a session is its person, read on the session's first capture
    session = pd.read_csv(directory / 'malh12_sessions.csv').set_index('name').session
    malh12 = rows.dataset == 'malh12'
    assert rows.name[malh12].isin(session.index).all(), 'malh12_sessions.csv does not cover every capture: rerun comparison/sessions.py'
    rows['person'] = rows.unit.where(~malh12, 'malh12 session ' + rows.name.map(session).astype('Int64').astype(str))
    first_capture = session.reset_index().groupby('session').name.min()
    return rows[~malh12 | rows.name.isin(first_capture)].reset_index(drop=True)


def free_units(table, dataset, outline=None):
    """Largest lesion-free readout of each unit: an INAOE subject over its two feet, an external capture over both
    feet as targets, on one outline."""
    part = table[(table.dataset == dataset) & (table.read == 'free')]
    if outline:
        part = part[part.outline == outline]
    unit = 'unit' if dataset == 'INAOE' else 'name'
    return part.groupby(unit).agg({**{c: 'max' for c in DETECTOR_COLUMNS}, 'person': 'first'}).reset_index()


def lesion_reads(table, dataset, amplitude=AMPLITUDE):
    """A dataset's lesion reads at one peak rise."""
    return table[(table.read == 'lesion') & (table.dataset == dataset) & (table.amplitude == amplitude)].reset_index(drop=True)


def site_share(free):
    """The literal rule's share of a site's lesion-free captures, at least one capture."""
    return max(float((free.six_site >= RULE_DEGC).mean()), 1 / len(free))


def placement(directory):
    """C1: lesion centres placed, captures kept, draws per centre, warming kept on foot pixels, per dataset."""
    raw = pd.read_csv(directory / 'rows.csv', keep_default_na=False, low_memory=False)
    placed = raw[raw.read == 'lesion'].drop_duplicates(['dataset', 'foot', 'zone', 'k'])
    excluded = pd.read_csv(directory / 'excluded.csv')
    out = {}
    for dataset in DATASETS:
        part = placed[placed.dataset == dataset]
        kept = part.name.nunique()
        total = kept + int((excluded.dataset == dataset).sum())
        share_placed = part.placed.astype(str).eq('True').mean()
        valid_share = pd.to_numeric(part.valid_share, errors='coerce')
        out[dataset] = dict(centres_placed=share_placed, captures_kept=kept, captures=total, draws_per_centre=part.tries.astype(float).mean(),
                            warming_kept_median=valid_share.median(), warming_kept_p10=valid_share.quantile(0.1),
                            lesions_at_fine_plane_edge=int((pd.to_numeric(part.fine_edge_share, errors='coerce') > 0.03).sum()),
                            passed=bool(share_placed == 1 and kept / total >= 0.95))
    return out


def ulcer_weights(lesions):
    """Each lesion's weight, so that every zone counts in proportion to its incident ulcers (ULCER_SITES)."""
    per_zone = lesions.zone.value_counts()
    return lesions.zone.map(lambda z: ULCER_SITES[z] / per_zone[z]).to_numpy()


def in_source(table):
    """C2, C3 and C8 on INAOE's +2 degC lesions, and the lesion-free alarm and catch of every detector."""
    free = free_units(table, 'INAOE')
    lesions = lesion_reads(table, 'INAOE')
    caught = alarms(free, lesions, SHARE, [*RULES, 'final', 'smoothed'])
    out = dict(lesions=len(lesions), feet=lesions.foot.nunique(), subjects=len(free),
               lesion_free_alarm={d: v[0].mean() for d, v in caught.items()}, catch={d: v[1].mean() for d, v in caught.items()})

    # C8: lesions ranked by how far their shape departs from the round 1-3 cm family the net was trained on
    departure = pd.DataFrame(dict(diameter=np.abs(np.log(lesions.diameter_cm / lesions.diameter_cm.clip(1.0, 3.0))),
                                  aspect=lesions.aspect - 1, lobes=lesions.n_lobes - 1))
    score = departure.rank(pct=True).sum(axis=1)
    far = (score >= score.quantile(2 / 3)).to_numpy()
    near = (score <= score.quantile(1 / 3)).to_numpy()

    # one paired resampling for every group: the draws depend only on the persons, each group's best rule on its own
    groups = {'all': np.ones(len(lesions), bool), 'rule zones': lesions.zone.isin(RULE_ZONES).to_numpy()}
    groups |= {z: (lesions.zone == z).to_numpy() for z in ZONES} | {'far': far, 'near': near, 'ulcer sites': ulcer_weights(lesions)}
    result = comparison(free, lesions, lambda f: SHARE, groups, 'final', RULES)
    out['C2'] = result['all'] | dict(passed=bool(result['all']['gap'] >= 0.20 and result['all']['low'] > 0))
    out['C2 rule zones'] = result['rule zones'] | dict(lesions=int(groups['rule zones'].sum()))
    out['C3'] = {}
    for z in ZONES:
        bar = 0.10 if z in TOE_ZONES else 0.0
        graded = z in [*RULE_ZONES, 'toes2_5']
        out['C3'][z] = result[z] | dict(bar=bar if graded else None, passed=bool(result[z]['gap'] >= bar) if graded else None)
    out['ulcer sites'] = result['ulcer sites']
    out['C8'] = dict(far=result['far'], near=result['near'], passed=bool(result['far']['gap'] >= 0.15),
                     far_lesions=dict(median_diameter_cm=lesions.diameter_cm[far].median(), median_aspect=lesions.aspect[far].median(),
                                      share_with_lobes=float(np.mean(lesions.n_lobes[far] > 1))))
    return out


def carried_over(table):
    """C5: each external site's lesion-free alarm at INAOE's thresholds, unchanged and after few-image transfer."""
    inaoe_free = free_units(table, 'INAOE')
    thresholds = {d: detector_thresholds(inaoe_free, SHARE, d) for d in ['final', 'matched', 'literal', 'anatomic']}
    out = dict(thresholds=dict(six_site_matched=thresholds['matched']['six_site'], final_toe=thresholds['final']['net_toe'],
                               final_body=thresholds['final']['net_body'], anatomic=thresholds['anatomic']['anatomic']), sites={})
    rng = np.random.default_rng(SEED)
    for dataset in DATASETS[1:]:
        for outline in OUTLINES:
            f = free_units(table, dataset, outline)
            alarm = {d: fires(f, th).mean() for d, th in thresholds.items()}

            # the final alarm's excess over the matched rule, units resampled by person (malh12 by session)
            excess = fires(f, thresholds['final']).astype(float) - fires(f, thresholds['matched']).astype(float)
            persons = f.person.unique()
            rows = {p: np.where(f.person.to_numpy() == p)[0] for p in persons}
            spread = [excess[np.concatenate([rows[p] for p in rng.choice(persons, len(persons))])].mean() for _ in range(DRAWS)]
            realised = {size: transfer(f, inaoe_free, {d: thresholds[d] for d in TRANSFER}, size) for size in TRANSFER_SIZES}
            out['sites'][f'{dataset} {outline}'] = dict(
                captures=len(f), persons=len(persons), alarm=alarm,
                excess=dict(final_minus_matched=excess.mean(), low=np.percentile(spread, 2.5), high=np.percentile(spread, 97.5)),
                passed=bool(alarm['final'] <= 0.32 and alarm['final'] <= alarm['matched'] + 0.05),
                transfer={d: {size: dict(mean=realised[size][d].mean(), p5=np.percentile(realised[size][d], 5),
                                         p95=np.percentile(realised[size][d], 95)) for size in TRANSFER_SIZES} for d in TRANSFER},
                captures_needed={d: next((size for size in TRANSFER_SIZES if abs(realised[size][d].mean() - SHARE) <= 0.05), None) for d in TRANSFER})
    return out


def one_foot(table):
    """C6: the one-foot net's in-source catch against the one-foot rules, and its carried-over lesion-free alarm."""
    free = free_units(table, 'INAOE')
    lesions = lesion_reads(table, 'INAOE')
    r = comparison(free, lesions, lambda f: SHARE, {'all': np.ones(len(lesions), bool)}, 'one_net', ONE_FOOT_RULES)['all']
    catch_passed = bool(r['method'] >= 0.40 and r['gap'] >= 0.15)
    thresholds = detector_thresholds(free, SHARE, 'one_net')
    alarm = {}
    for dataset in DATASETS[1:]:
        for outline in OUTLINES:
            f = free_units(table, dataset, outline)
            share = fires(f, thresholds).mean()
            alarm[f'{dataset} {outline}'] = dict(captures=len(f), alarm=share, passed=bool(share <= 0.32))
    return dict(catch=r | dict(passed=catch_passed), thresholds=dict(toe=thresholds['one_toe'], body=thresholds['one_body']), alarm=alarm,
                passed=catch_passed and all(a['passed'] for a in alarm.values()))


def credits(table):
    """The one-foot block by credit (CREDITS) on INAOE's lesions at every peak rise the table holds: each detector's
    catch; the one-foot net minus the best one-foot rule, over all lesions, weighted by ulcer site and by zone group;
    the share of the lesions a detector alarms on whose peak lies within NEAR_CM; and at +AMPLITUDE degC the two-foot
    net minus the one-foot net, and the located catch of the two-foot net minus the best two-foot rule."""
    free = free_units(table, 'INAOE')
    out = {}
    for amplitude in sorted(table.amplitude[table.read == 'lesion'].unique()):
        lesions = lesion_reads(table, 'INAOE', amplitude)
        zone_groups = {'all': np.ones(len(lesions), bool)} | {g: lesions.zone.isin(z).to_numpy() for g, z in ZONE_GROUPS.items()}
        groups = zone_groups | {'ulcer sites': ulcer_weights(lesions)}
        entry = dict(lesions=len(lesions), catch={}, gap={}, peak_within={})
        for credit in CREDITS:
            entry['catch'][credit] = {d: caught.mean() for d, (_, caught) in alarms(free, lesions, SHARE, DETECTORS, credit=credit).items()}
            entry['gap'][credit] = comparison(free, lesions, lambda f: SHARE, groups, 'one_net', PLACED_RULES, credit=credit)

        for d in DETECTORS:
            thresholds = detector_thresholds(free, SHARE, d)
            alarmed, distance = credited(lesions, thresholds, 'on the foot'), peak_cm(lesions, thresholds)
            entry['peak_within'][d] = {f'{cm:g} cm': {g: (alarmed & member & (distance <= cm)).sum() / (alarmed & member).sum()
                                                      for g, member in zone_groups.items()} for cm in NEAR_CM}

        if amplitude == AMPLITUDE:
            entry['two_foot_minus_one_foot'] = {credit: comparison(free, lesions, lambda f: SHARE, groups, 'final', ['one_net'], credit=credit)
                                                for credit in CREDITS}
            entry['two_foot_rules_located'] = comparison(free, lesions, lambda f: SHARE, groups, 'final', RULES, credit='located')
        out[f'{amplitude:g}'] = entry
    return out


def own_threshold(table):
    """C4: catch on each external site's own lesions, thresholds from its own lesion-free captures at its literal share."""
    out = {}
    for dataset in DATASETS[1:]:
        f = free_units(table, dataset, 'consensus')
        lesions = lesion_reads(table, dataset)
        r = comparison(f, lesions, site_share, {'all': np.ones(len(lesions), bool)}, 'final', RULES)['all']
        width = r['high'] - r['low']
        decidable = width / 2 < 0.15     # only then must the interval clear 0
        out[dataset] = r | dict(captures=len(f), persons=f.person.nunique(), share=site_share(f), width=width, decidable=decidable,
                                passed=bool(r['gap'] >= 0.15 and (r['low'] > 0 or not decidable)))
    return out


def catch_by_amplitude(table):
    """Every detector's catch at each peak rise: in-source at the share, external at its own literal share."""
    detectors = [*RULES, 'final', 'one_net', *ONE_FOOT_RULES, 'smoothed']
    curve = []
    for dataset in DATASETS:
        f = free_units(table, dataset, None if dataset == 'INAOE' else 'consensus')
        share = SHARE if dataset == 'INAOE' else site_share(f)
        for a, l in table[(table.read == 'lesion') & (table.dataset == dataset)].groupby('amplitude'):
            caught = alarms(f, l.reset_index(drop=True), share, detectors)
            curve.append(dict(dataset=dataset, amplitude=a, share=share, catch={d: caught[d][1].mean() for d in detectors}))
    return curve


def rises(curve):
    """The peak rise at which each detector finds 0.5 and 0.9 of INAOE's lesions, linear between the amplitudes read;
    None when it does not reach that share."""
    inaoe = sorted((c for c in curve if c['dataset'] == 'INAOE'), key=lambda c: c['amplitude'])
    amplitudes = np.array([c['amplitude'] for c in inaoe])
    out = {}
    for d in inaoe[0]['catch']:
        catch = np.maximum.accumulate([c['catch'][d] for c in inaoe])
        out[d] = {level: float(np.interp(level, catch, amplitudes)) if catch[-1] >= level else None for level in (0.5, 0.9)}
    return out


def share_dependence(table):
    """The +2 degC lead, over all lesions and weighted by ulcer site, at each alarm rate in SHARES, against the rules
    set at the rate."""
    free = free_units(table, 'INAOE')
    lesions = lesion_reads(table, 'INAOE')
    groups = {'all': np.ones(len(lesions)), 'ulcer sites': ulcer_weights(lesions)}
    return {share: comparison(free, lesions, lambda f, s=share: s, groups, 'final', SHARED_RULES, draws=DRAWS // 2) for share in SHARES}


def toe_budget(table):
    """The final alarm's +2 degC catch at the toes and on the body, and its carried-over lesion-free alarm on IAC's
    consensus outline, as the toe output's share of the alarm budget changes."""
    free = free_units(table, 'INAOE')
    lesions = lesion_reads(table, 'INAOE')
    toes = lesions.zone.isin(list(TOE_ZONES)).to_numpy()
    iac = free_units(table, 'IAC', 'consensus')
    weights = {'ulcer sites': ulcer_weights(lesions)}
    out = dict(toe_share=TOE_BUDGET, toe_catch=[], body_catch=[], iac_alarm=[], ulcer_gap=[])
    for toe_share in TOE_BUDGET:
        thresholds = dict(zip(['net_toe', 'net_body'], split_thresholds(free.net_toe.to_numpy(), free.net_body.to_numpy(), SHARE, toe_share, SHARE)))
        caught = fires(lesions, thresholds)
        out['toe_catch'].append(caught[toes].mean())
        out['body_catch'].append(caught[~toes].mean())
        out['iac_alarm'].append(fires(iac, thresholds).mean())
        out['ulcer_gap'].append(comparison(free, lesions, lambda f: SHARE, weights, 'final', RULES, DRAWS // 4, toe_share=toe_share)['ulcer sites'])
    return out


def lesion_kinds(directory, recipes=ALARM):
    """The generator stress: both nets against their rules on tables built with lesions/build.py --kinds, by lesion
    kind, at +AMPLITUDE degC and at the largest rise built; thresholds from these tables' own lesion-free INAOE feet."""
    table = tables(directory, recipes)
    free = free_units(table, 'INAOE')
    out = {}
    for amplitude in [AMPLITUDE, float(table.amplitude.max())]:
        lesions = lesion_reads(table, 'INAOE', amplitude)
        toes = lesions.zone.isin(list(TOE_ZONES))
        groups = {'all': np.ones(len(lesions), bool), 'ulcer sites': ulcer_weights(lesions)}
        for kind in sorted(lesions.kind.unique()):
            groups |= {kind: (lesions.kind == kind).to_numpy(), f'{kind} toes': ((lesions.kind == kind) & toes).to_numpy()}
        out[f'{amplitude:g}'] = dict(lesions=len(lesions), two_foot=comparison(free, lesions, lambda f: SHARE, groups, 'final', RULES),
                                     one_foot=comparison(free, lesions, lambda f: SHARE, groups, 'one_net', ONE_FOOT_RULES))
    return out


def plain(value):
    """numpy scalars as Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def criteria(directory, kinds=None, recipes=ALARM):
    table = tables(directory, recipes)
    curve = catch_by_amplitude(table)
    by_credit = dict(focal=credits(table)) | (dict(kinds=credits(tables(kinds, recipes))) if kinds else {})
    nets = {mode: recipe['nets'] for mode, recipe in recipes.items()}
    return plain((dict(lesion_kinds=lesion_kinds(kinds, recipes)) if kinds else {}) | dict(nets=nets, alarm_share=SHARE, toe_share={net: TOE_SHARE[net] for net in MODE_OF}, amplitude=AMPLITUDE, C1=placement(directory),
                      in_source=in_source(table), C5=carried_over(table), C6=one_foot(table) | dict(credits=by_credit), C4=own_threshold(table),
                      catch_by_amplitude=curve, rises=rises(curve), share_dependence=share_dependence(table), toe_budget=toe_budget(table)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tables', type=Path, default=TABLES)
    parser.add_argument('--kinds', type=Path, default=KINDS_TABLES, help='tables built with lesions/build.py --kinds, scored like --tables')
    a = parser.parse_args()
    result = criteria(a.tables, a.kinds)
    RESULTS.write_text(json.dumps(result, indent=1) + '\n')
    s = result['in_source']
    print(f"C2 final {s['C2']['method']:.3f} vs {s['C2']['rule']} {s['C2']['best']:.3f}: {s['C2']['gap']:+.3f} [{s['C2']['low']:+.3f}, {s['C2']['high']:+.3f}]")
    for zone, r in s['C3'].items():
        print(f"C3 {zone:16s} final {r['method']:.3f} vs {r['rule']} {r['best']:.3f}: {r['gap']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]")
    for site, r in result['C5']['sites'].items():
        print(f"C5 {site:18s} final {r['alarm']['final']:.3f} | matched {r['alarm']['matched']:.3f} | literal {r['alarm']['literal']:.3f}")
    r = result['C6']['credits']['focal'][f'{AMPLITUDE:g}']['gap']['located']['all']
    print(f"C6 located one_net {r['method']:.3f} vs {r['rule']} {r['best']:.3f}: {r['gap']:+.3f} [{r['low']:+.3f}, {r['high']:+.3f}]")
    print('wrote', RESULTS)
