"""Real marked lesions scored as records/real_lesion_protocol.json sets out in addenda 10-13: the located sensitivity
of each net minus that of the strongest of its rules, at the alarm share its lesion-free units fix, the two primaries
in the fixed order of addendum 11, with the non-learned rivals of 11(e), the shares of 10(g), the reference-standard
origins of 11(f) and the reported rows of 10(c), 10(e) and 11(c).

A source folder holds three tables, written by the source's adapter from the reads of alarm/score.py and
comparison/rules.py (and of the rival scripts pinned in runs/protocol_addendum_11_pin/rivals/):
  free.csv           one row per lesion-free unit, an image of a person with no mark on either foot: unit, person,
                     kind ('two', an image with both feet, the unit alarming when either foot does; 'one', a native
                     one-foot reading of addendum 11(c), the unit a foot), literal_site (kind 'two': the largest
                     literal_site_difference over the image's two feet; empty for kind 'one'), and each detector
                     column's largest value over the unit (comparison.criteria DETECTOR_COLUMNS, and <rival>_toe,
                     <rival>_body for every rival)
  lesions.csv        one row per mark: mark, person, kind, origin (ORIGINS), diameter_cm (equivalent diameter),
                     mirrored (True when the other foot has a mark at the mirrored site), other_toe_amputation (True
                     when the other foot has a toe or ray amputation), and for every detector column c its largest
                     value on the mark's foot,
                     c_foot, and the distance from that cell to the centroid of the mark's cells (mark_zone), c_peak_cm
  unmarked_feet.csv  one row per unmarked foot of a marked person's image with both feet: person and each detector
                     column's largest value on that foot
A mark is credited when its detector alarms on the mark's foot and the peak lies within comparison.criteria
LOCATED_CM of the mark's centre (comparison.criteria.credited, 'located'). Each kind's thresholds are fit on its own
lesion-free units: images at the literal rule's share of them, one-foot readings at ONE_FOOT_SHARE. A primary is a
claim only when every kind among its marks has SMALL_SOURCE lesion-free units or more; below that addendum 6 reads the
kind at INAOE's thresholds as a transfer, which a later addendum adds before such a source is scored.

Intervals follow addendum 10(f): on each of DRAWS draws the persons with a mark are drawn with replacement, then the
lesion-free persons, each within one kind; thresholds are refit on the drawn units and the strongest rule is chosen
again.
    PYTHONPATH=. uv run python -m comparison.real_lesions --source <folder>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from alarm.thresholds import split_thresholds
from comparison import criteria as C
from comparison.rules import site_rule, site_spots
from data.inaoe import GRID

SITE_EROSION_PX = 2                # the literal rule's region: both feet's masks eroded by 2 grid pixels (records/s5_spec.json)
ONE_FOOT_SHARE = 49 / 244          # the one-foot net's per-foot share at INAOE's subject thresholds (10(c))
DECIDABLE_HALF_WIDTH = 0.15        # C4's half-width bound (10(f))
TWO_FOOT_FLOOR = 61                # marks on images with both feet below which the first primary is not read (11(b))
SMALL_SOURCE = 20                  # lesion-free units of a kind below which it is read as a transfer (threshold, addendum 6)
HOME_SHARES = [0.05, 0.10, 0.20]   # the lead at the shares home programmes sustain (10(g)); 10(h) acts on the first two
WITHIN_CM = C.NEAR_CM[0]           # addendum 1's credit radius, a secondary readout (10(e))
ORIGINS = ['examination', 'later ulcer', 'thermogram', 'unknown']    # how each mark was made (11(f))
INDEPENDENT_ORIGINS = ORIGINS[:2]  # made without the thermogram, read first
BOTH_FEET = 'images with both feet'
NET = {'first': 'final', 'second': 'one_net'}
RULES = {'first': C.RULES, 'second': C.PLACED_RULES}
RIVALS = {'first': ['dog_lr', 'null_lr', 'null_dog_lr', 'two_plain_w5_f1'],     # addenda 12 and 13
          'second': ['dog_own', 'null_dog_own', 'one_w10_f1']}
RIVAL_NET = {rival: NET[primary] for primary, names in RIVALS.items() for rival in names}


def literal_site_difference(temp, ref_temp, mask, ref_mask):
    """The literal six-site statistic of one foot on the registered grid (data.inaoe.to_grid, register), as 84ae267 read
    INAOE's 0.3197 (detection/alarms.py, detection/mda.py 'site_point'): the largest temperature minus the registered
    other foot's at the clinical sites inside the region; -inf when the region covers none."""
    region = ndimage.binary_erosion(mask & ref_mask, iterations=SITE_EROSION_PX)
    return site_rule(temp - ref_temp, region, site_spots(region, 1, 1, 0))


def mark_zone(mark, cells):
    """A mark's layer cells (10(e)): those whose centre falls inside the mark, or for a mark that covers no cell centre
    the cell holding its pixel centroid. mark: a boolean image in the frame the cells were fit in, so a foot mirrored
    to left-foot geometry carries its mark mirrored; cells: layer.atlas.cell_points of the foot's outline, centres at
    origin + ((i + 0.5) / GRID) @ basis. A centroid beyond the grid takes the edge cell along each grid axis."""
    points, basis = cells
    zone = ndimage.map_coordinates(mark.astype(float), points.T, order=0).reshape(GRID) > 0.5
    if zone.any():
        return zone
    origin = points[0] - (0.5 / np.array(GRID)) @ basis
    cell = np.floor((np.argwhere(mark).mean(0) - origin) @ np.linalg.inv(basis) * GRID).astype(int)
    zone[tuple(np.clip(cell, 0, np.array(GRID) - 1))] = True
    return zone


def thresholds(free, shares, name):
    """{kind: {column: threshold}} of one detector, each kind's set on that kind's lesion-free units at shares[kind]: a
    rival split between its toe and body outputs at the toe share of the net it shadows, as N263 and N264 set it; any
    other detector as comparison.criteria sets it."""
    out = {}
    for kind, share in shares.items():
        units = free[free.kind == kind]
        if name in RIVAL_NET:
            toe, body = f'{name}_toe', f'{name}_body'
            out[kind] = dict(zip([toe, body], split_thresholds(units[toe].to_numpy(), units[body].to_numpy(), share,
                                                               C.TOE_SHARE[RIVAL_NET[name]], C.SHARE)))
        else:
            out[kind] = C.detector_thresholds(units, share, name)
    return out


def kind_marks(lesions, kinds):
    """{kind: (which marks are of that kind, those marks)}."""
    return {k: ((lesions.kind == k).to_numpy(), lesions[lesions.kind == k]) for k in kinds}


def mark_reads(marks, fit, count):
    """Per mark: whether the detector alarms on the mark's foot, and the distance in cm from its peak to the mark's
    centre (comparison.criteria.peak_cm), at the thresholds fit for the mark's kind. marks: kind_marks of the count marks."""
    on_foot, distance = np.zeros(count, bool), np.zeros(count)
    for kind, (on, these) in marks.items():
        on_foot[on] = C.credited(these, fit[kind], 'on the foot')
        distance[on] = C.peak_cm(these, fit[kind])
    return on_foot, distance


def literal_share(units):
    """The literal six-site rule's share of the drawn images, at least one image, the registered-grid counterpart of
    comparison.criteria.site_share."""
    return max(float((units.literal_site >= C.RULE_DEGC).mean()), 1 / len(units))


def fixed_share(share):
    return lambda units: share


def all_marks(lesions):
    return {'all': np.ones(len(lesions), bool)}


def located_gap(free, lesions, share_of, method, against, groups, draw='separate', draws=C.DRAWS, seed=C.SEED):
    """Sensitivity of `method` minus the strongest of `against` on each group of marks (a membership or a weight per
    mark), at the point and on every draw, with its 95 % percentile interval. share_of: {kind: share of that kind's
    drawn units}. 'separate' draws the marked persons, then the lesion-free persons of each kind in share_of's order,
    a person with units of several kinds drawn once, with all of them, among the last such kind; a group's interval
    is read over the draws that hold its marks. 'joint'
    draws the lesion-free persons once and weights each mark by its person's draws, as comparison.criteria.comparison
    does; the reader test reads INAOE's planted lesions with it, whose persons are all lesion-free units too."""
    groups = {g: m for g, m in groups.items() if np.any(m)}
    detectors = [method, *against]
    marks = kind_marks(lesions, share_of)

    def sensitivity(units, weights):
        shares = {k: s(units[units.kind == k]) for k, s in share_of.items()}
        caught = {}
        for d in detectors:
            on_foot, distance = mark_reads(marks, thresholds(units, shares, d), len(lesions))
            caught[d] = on_foot & (distance <= C.LOCATED_CM)
        out = {}
        for group, member in groups.items():
            w = weights * member
            if not w.sum():
                continue
            catch = {d: (caught[d] * w).sum() / w.sum() for d in detectors}
            best = max(against, key=lambda d: catch[d])
            out[group] = (catch[method], catch[best], best)
        return out

    joint = draw == 'joint'
    person = free.person.to_numpy()
    rows_of = {p: np.flatnonzero(person == p) for p in pd.unique(person)}
    stratum = free.groupby('person', sort=False).kind.agg(lambda kinds: max(kinds, key=list(share_of).index))
    pools = [list(rows_of)] if joint else [list(stratum.index[stratum == k]) for k in share_of]
    marked = free.person.unique() if joint else lesions.person.unique()

    point = sensitivity(free, np.ones(len(lesions)))
    rng = np.random.default_rng(seed)
    spread = {g: [] for g in groups}
    for _ in range(draws):
        marked_draw = rng.choice(marked, len(marked))
        drawn = [marked_draw] if joint else [rng.choice(pool, len(pool)) for pool in pools]
        rows = np.concatenate([rows_of[p] for persons in drawn for p in persons])
        weights = lesions.person.map(pd.Series(marked_draw).value_counts()).fillna(0).to_numpy()
        for g, (m, b, _) in sensitivity(free.iloc[rows], weights).items():
            spread[g].append(m - b)

    out = {}
    for g, (m, b, rule) in point.items():
        low, high = np.percentile(spread[g], [2.5, 97.5])
        out[g] = dict(method=m, best=b, rule=rule, gap=m - b, low=low, high=high, decidable=bool((high - low) / 2 < DECIDABLE_HALF_WIDTH),
                      draws_with_marks=len(spread[g]), draws=np.array(spread[g]))
    return out


def verdict(result):
    if not result['decidable']:
        return 'undecided'
    return 'supported' if result['low'] > 0 else 'not supported'


def mark_groups(marks):
    """The strata every primary is also read on: origin (11(f)), size and mirrored marks (secondary_readouts), the
    other foot's toe or ray amputation (11(c)) and the kind of image (10(h))."""
    groups = {'all': np.ones(len(marks), bool), 'examination or later ulcer': marks.origin.isin(INDEPENDENT_ORIGINS).to_numpy()}
    groups |= {f'origin: {o}': (marks.origin == o).to_numpy() for o in ORIGINS}
    groups |= {'below 2 cm': (marks.diameter_cm < 2).to_numpy(), '2 cm or larger': (marks.diameter_cm >= 2).to_numpy()}
    groups |= {'mirrored': marks.mirrored.to_numpy(bool), 'not mirrored': ~marks.mirrored.to_numpy(bool)}
    groups |= {'other foot toe or ray amputation': marks.other_toe_amputation.to_numpy(bool)}
    return groups | {BOTH_FEET: (marks.kind == 'two').to_numpy(), 'one-foot readings': (marks.kind == 'one').to_numpy()}


def detector_rows(free, lesions, unmarked_feet, shares, detectors):
    """Point readouts of every detector at the primary's thresholds: its alarm share on the lesion-free units and on
    the unmarked feet of marked persons (10(c)), its located and 1 cm catch (10(e)), and the median distance from its
    peak to the mark's centre over the marks it alarms on (secondary_readouts)."""
    marks = kind_marks(lesions, shares)
    rows = {}
    for d in detectors:
        fit = thresholds(free, shares, d)
        on_foot, distance = mark_reads(marks, fit, len(lesions))
        rows[d] = dict(lesion_free_alarm=np.concatenate([C.fires(free[free.kind == k], t) for k, t in fit.items()]).mean(),
                       unmarked_feet_alarm=C.fires(unmarked_feet, fit['two']).mean() if 'two' in fit and len(unmarked_feet) else None,
                       located=(on_foot & (distance <= C.LOCATED_CM)).mean(),
                       within_1_cm=(on_foot & (distance <= WITHIN_CM)).mean(),
                       median_peak_cm=float(np.median(distance[on_foot])) if on_foot.any() else None)
    return rows


def planted_focal():
    """INAOE's planted located results at the registered amplitude (results/alarm.json C6.credits.focal)."""
    return json.loads(C.RESULTS.read_text())['C6']['credits']['focal'][f'{C.AMPLITUDE:g}']


def planted_leads():
    """The planted located leads, whose quarter anchors each primary's point gain on images with both feet (11(d),
    10(h))."""
    focal = planted_focal()
    return dict(first=focal['two_foot_rules_located']['all']['gap'], second=focal['gap']['located']['all']['gap'])


def primary(free, lesions, unmarked_feet, share_of, name):
    """One primary of addendum 11(a): its gap by stratum, its verdict, the anchor of 10(h) or 11(d) on images with both
    feet, the gap at the shares of 10(g) against the rules set at the share (a literal rule stays at 2.2 degC), the
    rivals of 11(e) and the detector rows."""
    net, rules = NET[name], RULES[name]
    result = located_gap(free, lesions, share_of, net, rules, mark_groups(lesions))

    at_shares = {}
    shared_rules = [r for r in rules if r not in C.LITERAL_RULES]
    for share in HOME_SHARES:
        r = located_gap(free, lesions, {k: fixed_share(share) for k in share_of}, net, shared_rules, all_marks(lesions))['all']
        at_shares[f'{share:g}'] = r | dict(shown=bool(r['low'] > 0))

    rivals = {}
    for rival in RIVALS[name]:
        r = located_gap(free, lesions, share_of, rival, [net], all_marks(lesions))['all']
        rivals[rival] = r | dict(reaches_net=bool(r['decidable'] and r['high'] >= 0))

    shares = {k: s(free[free.kind == k]) for k, s in share_of.items()}
    both_feet = result.get(BOTH_FEET)
    return dict(gap=result, verdict=verdict(result['all']), shares=shares,
                below_quarter_of_planted_lead=bool(both_feet['gap'] < planted_leads()[name] / 4) if both_feet else None,
                at_shares=at_shares, rivals=rivals, detectors=detector_rows(free, lesions, unmarked_feet, shares, [net, *rules, *RIVALS[name]]))


def score_source(free, lesions, unmarked_feet, inaoe_one_foot_thresholds):
    """Every readout of addenda 10 and 11 on one source. inaoe_one_foot_thresholds: the one-foot net's thresholds on
    INAOE's subjects at the share, at which its alarm on native one-foot lesion-free feet is read (11(c)). Marks of a
    kind without lesion-free units wait for addendum 6's transfer and are only counted."""
    units_of = free.kind.value_counts().to_dict()
    kinds = [k for k in ['two', 'one'] if k in units_of]
    two_feet, two_feet_marks = free[free.kind == 'two'], lesions[lesions.kind == 'two'].reset_index(drop=True)
    first = primary(two_feet, two_feet_marks, unmarked_feet, {'two': literal_share}, 'first') if len(two_feet_marks) and 'two' in kinds else None
    share_of = {'two': literal_share, 'one': fixed_share(ONE_FOOT_SHARE)}
    second = primary(free, lesions[lesions.kind.isin(kinds)].reset_index(drop=True), unmarked_feet, {k: share_of[k] for k in kinds}, 'second')

    one_feet, one_marks = free[free.kind == 'one'], lesions[lesions.kind == 'one'].reset_index(drop=True)
    native = dict(alarm_at_inaoe_thresholds=C.fires(one_feet, inaoe_one_foot_thresholds).mean()) if len(one_feet) else {}
    if len(one_feet) and len(one_marks):
        native |= located_gap(one_feet, one_marks, {'one': fixed_share(ONE_FOOT_SHARE)}, 'one_net', C.PLACED_RULES, all_marks(one_marks))['all']

    # 11(a), 11(b): the first is a claim when it is read; the second is a claim once the first is supported, or when the
    # first is not read; a primary with a kind of marks below SMALL_SOURCE lesion-free units is not the primary test
    # (threshold, addendum 6); otherwise each is reported with its interval
    full = {k for k in kinds if units_of[k] >= SMALL_SOURCE}
    first_read = len(two_feet_marks) >= TWO_FOOT_FLOOR
    first_claim = first['verdict'] if first_read and 'two' in full else 'reported'
    second_claim = second['verdict'] if set(lesions.kind) <= full and (first_claim == 'supported' or not first_read) else 'reported'
    return {'lesion_free_units': units_of, 'two_feet_marks': len(two_feet_marks), 'marks_without_units': int((~lesions.kind.isin(kinds)).sum()),
            'order': ['first', 'second'] if first_read else ['second'], 'claims': dict(first=first_claim, second=second_claim),
            'first': first, 'second': second, 'native one-foot': native or None}


def plain(value):
    """A JSON-ready copy: the draws dropped, numpy scalars as numbers."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items() if k != 'draws'}
    return value.item() if isinstance(value, np.generic) else value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    a = parser.parse_args()
    one_foot = {f'one_{part}': t for part, t in json.loads(C.RESULTS.read_text())['C6']['thresholds'].items()}
    # flags parse as bool, so a blank flag fails rather than reading True; literal_site is blank for kind 'one'
    columns = dict(free={'person': str, 'literal_site': float}, lesions={'person': str, 'mirrored': bool, 'other_toe_amputation': bool},
                   unmarked_feet={'person': str})
    tables = {name: pd.read_csv(a.source / f'{name}.csv', dtype=dtype) for name, dtype in columns.items()}
    result = score_source(tables['free'], tables['lesions'], tables['unmarked_feet'], one_foot)
    (a.source / 'scored.json').write_text(json.dumps(plain(result), indent=1) + '\n')
    print('wrote', a.source / 'scored.json')
