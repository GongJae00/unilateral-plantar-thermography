"""The paper's tables as LaTeX, from the stored records. Table 1: the sources of the thermograms. Table 2: the six conditions the
planted lesions are drawn after. Table 3: the procedure, as pseudocode, for one foot and with the other foot beside it. Table 4: the
model against the best rule on lesions of another simulation and on the three other cameras. Table 5: the pre-ulcerative lesions at
RISE that each detector locates and the model's difference from it, one block per property that sets the detectors apart. Wherever
both readings stand, one foot comes first. Table 2 reads the widths of the planted lesions from the reported run, the others need the stored
records and the data sets' lists of people alone.

    uv run python -m figures.tables [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from alarm.whole_foot import BLOCK
from comparison import cameras, conditions, criteria, rivals, standup
from data.external import CINVESTAV_PEOPLE, iac_metadata, iac_people, standup_listing
from comparison.located import width_at_skin
from data.inaoe import REPORTED, demographics
from detectors.filters import CENTER_SURROUND
from detectors.rules import RULE_DEGC
from figures.style import FEET, NAMES
from lesions import law
from lesions.build import RISE, stored_reads

MINUS = '\N{MINUS SIGN}'
ALARM, RIVALS, CAMERAS, CONDITIONS, STANDUP = (json.loads(module.RESULTS.read_text()) for module in (criteria, rivals, cameras, conditions, standup))


def latex(text):
    return text.replace('%', r'\%').replace(' °C', r'\,°C').replace(MINUS, r'$-$')


def table(caption, label, columns, rows, note, tabular='tabular*', size=r'\small'):
    """A LaTeX table in booktabs rules: rows holds its header and body, note the lines under it."""
    return '\n'.join([r'\begin{table}', rf'\caption{{{latex(caption)}}}', rf'\label{{tab:{label}}}', size,
                      rf'\begin{{{tabular}}}{columns}', r'\toprule', *rows, r'\bottomrule', rf'\end{{{tabular}}}', r'\par\smallskip\footnotesize',
                      *note, r'\end{table}']) + '\n'


STANDUP_WOMEN_AND_AGE = 91, 63     # by Bouallal et al. 2022, doi:10.12688/openreseurope.14706.1
CHILD_AGE = 10                     # years, below which an age that IAC-TecMed enters for its adult volunteers is an error

def sources():
    captures = ALARM['captures']
    sheet = demographics()
    with_diabetes, without_diabetes = (sheet[sheet.group == group] for group in ('DM', 'CG'))
    def people(group):
        age = group.age.astype(float)
        return [len(group), (group.sex == 'F').sum(), f'{age.mean():.1f} ({age.std():.1f})']
    iac = [iac_metadata(person) for person in iac_people()]
    [iac_diabetes] = {fields['Diabetic'] for fields in iac}
    iac_ages = np.array([float(fields['Age']) for fields in iac])
    iac_ages = iac_ages[iac_ages > CHILD_AGE]
    risk, none = standup_listing().risk.value_counts(), '---'
    groups = [
        [r'\multirow{2}{*}{INAOE}', r'\multirow{2}{*}{FLIR E60 or E6}', 'Yes', *people(with_diabetes), captures['INAOE']],
        ['', '', 'No', *people(without_diabetes), len(without_diabetes)],
        ['IAC-TecMed', 'Thermal Expert TE-Q1 Plus', iac_diabetes, len(iac), sum(fields['Sex'] == 'Woman' for fields in iac), f'{iac_ages.mean():.1f} ({iac_ages.std(ddof=1):.1f})', captures['IAC']],
        ['CINVESTAV', 'Fluke Ti32', 'Both', CINVESTAV_PEOPLE, none, none, captures['CINVESTAV']],
        ['STANDUP', 'FLIR ONE Pro', 'Yes', risk.sum(), *STANDUP_WOMEN_AND_AGE, risk.sum()]]
    rows = [r' & & & \multicolumn{3}{c}{People} & \\', r'\cmidrule(lr){4-6}',
            r'Source & Camera & Diabetes & Number & Women & Age, y & Thermograms \\', r'\midrule',
            *(' & '.join(map(str, group)) + r' \\' for group in groups)]
    note = latex(
        f"Ages are means (SD), and a dash is a value not reported. IAC-TecMed's age is that of {len(iac_ages)} people, since one is entered as {min(float(fields['Age']) for fields in iac):.0f} years. CINVESTAV names no person, so one thermogram from each of {ALARM['cinvestav_sessions']} runs of the same feet counted as a person. "
        f"STANDUP gives no SD, and its people have type 2 diabetes, {risk['R0']} without neuropathy or ischemia, {risk['R1']} with neuropathy alone and {risk['R2']} at high risk.")
    return table('Data Sources.', 'data', r'{\textwidth}{@{\extracolsep{\fill}}lllrrlr@{}}', rows, [note, 'Abbreviation: SD, standard deviation.'],
                 size=r'\small\setlength{\tabcolsep}{4pt}')


SOURCES = dict(pre_ulcer='bus2013,bus2021,stess1986,nishide2009,oe2017,renero2018,bougrine2022,schuster2017', deep_injury='higashino2014,koerner2019',
               ulcer='bus2013,bus2021,stess1986,holman2024,collins2025', infection='bus2013,bus2021,hutting2020,vannetten2013,collins2025',
               osteomyelitis='hutting2020,vannetten2013,collins2025', charcot='bradley2025,giurato2026,vannetten2013')      # of a condition's sites, widths, wounds and warmth of the foot


def lesion_conditions():
    """What the law of lesions/law.py draws for each condition beside the sites of Figure 3: how wide its lesions at RISE are at the skin, beside the widths in
    published thermograms, how deep they lie, and the shares with a callus, a wound and a warm foot and of those that can reach RISE."""
    rows = stored_reads(REPORTED / 'test')
    planted = rows[(rows.dataset == 'INAOE') & (rows.rise_c == RISE)]

    def span(values, decimals=1):
        return '\N{EN DASH}'.join(f'{value:.{decimals}f}' for value in sorted({min(values), max(values)}))

    def row(condition, name):
        limits, shares, lesions = law.CONDITIONS[condition], law.sites(condition), planted[planted.condition == condition]
        widths, order = width_at_skin(lesions).to_numpy(), np.argsort(width_at_skin(lesions).to_numpy())
        middle = widths[order][np.searchsorted(np.cumsum(lesions.weight.to_numpy()[order]) / lesions.weight.sum(), [0.05, 0.95])]
        published = limits.get('published_widths_cm', dict(widths=[]))['widths']
        tops = np.array([*(limits['deep_top_mm'].values() if 'deep_top_mm' in limits else []), *([[law.CONFIG['dermis_top_mm']] * 2] if limits['deep_share'] < 1 else [])])
        wounds = limits.get('wound', dict(share=0))['share']
        calluses = (1 - wounds) * limits['callus'] * sum(share * law.CONFIG['callus']['site_share'][zone] for zone, share in shares.items())
        reached = CONDITIONS['by_condition'][condition][f'{RISE:g}']['reached']
        return ' & '.join([name, span(middle), span(published) if published else '---', '\N{EN DASH}'.join(f'{top:g}' for top in sorted({tops.min(), tops.max()})),
                           percent(calluses), percent(wounds), percent(limits.get('whole_foot', dict(share=0))['share']), percent(reached), rf'\cite{{{SOURCES[condition]}}}']) + r' \\'

    header = [r' & \multicolumn{2}{c}{Width, cm} & & \multicolumn{4}{c}{Lesions, \%} & \\', r'\cmidrule(lr){2-3}\cmidrule(lr){5-8}',
              latex(rf'Condition & Planted & Published & Depth, mm & Callus & Wound & Warm foot & Reach {RISE:g} °C & Sources \\'), r'\midrule']
    note = latex(
        f"The width is that of the skin at half of the peak rise or more, for the middle 90% of the planted lesions of {RISE:g} °C and in one to four published thermograms of a condition \\cite{{renero2018,koerner2019,bougrine2022,hutting2020}}. A dash marks a condition without one. "
        f"The depth is that of the top of the inflamed tissue. In a warm foot the rest of the foot warms by at least half of the peak rise. "
        'Depths, the shares with a callus or a wound, the sites of deep tissue injury and osteomyelitis and Charcot widths were assumed.')
    return table('Conditions of the Planted Lesions.', 'conditions', r'{\textwidth}{@{\extracolsep{\fill}}llllrrrr@{\hspace{10pt}}l@{}}', [*header, *(row(*named) for named in NAMES.items())], [note],
                 size=r'\small\setlength{\tabcolsep}{3pt}')


def procedure():
    whole_foot = {reading: ALARM['thresholds'][reading][f'{reading}_whole_c'] for reading in FEET}
    steps = [
        ('1', r"$f \leftarrow$ weighted mean of the pixels in each cell of the sole map"),
        ('2', r"$d \leftarrow f$ minus the foot's mean"),
        ('3', r"$p \leftarrow$ mean and SD of $d$ per cell of lesion-free feet"),
        ('4', r"\textbf{if} this foot alone is imaged:"),
        ('5', r"\quad $r \leftarrow 0$"),
        ('6', r"\quad $w \leftarrow$ rise above the mean expected from its pattern"),
        ('7', r"\quad $t, t_w \leftarrow$ the one-foot thresholds"),
        ('8', r"\textbf{else}:"),
        ('9', r"\quad $r \leftarrow$ the other foot's $d$, mirrored"),
        ('10', r"\quad $w \leftarrow$ the foot's mean minus the other foot's"),
        ('11', r"\quad $t, t_w \leftarrow$ the two-foot thresholds"),
        ('12', r"$m \leftarrow M(d, p, r)$, standardized over lesion-free feet"),
        ('13', r"alarm $\leftarrow$ $\max m \geq t$ \textbf{or} $w \geq t_w$"),
        ('14', r"mark $\leftarrow$ the cell of $\max m$")]
    note = latex(
        'Lesion-free feet are those of other people. In $r$, a cell of the toes holds the highest $d$ nearby. '
        'With one foot, $w = \\mathbf{1}^{\\top}\\Sigma^{-1}(f - \\mu)/\\mathbf{1}^{\\top}\\Sigma^{-1}\\mathbf{1}$ '
        f"over blocks of {BLOCK} $\\times$ {BLOCK} cells, where $\\mu$ and $\\Sigma$ are the mean and the covariance of lesion-free feet. "
        f"On INAOE, $t_w$ is {whole_foot['one_foot']:.1f} °C with one foot and {whole_foot['two_foot']:g} °C with both. The supplement gives the settings of the U-Net $M$.")
    return table('Alarm and Mark for One Foot or Both Feet.', 'procedure', r'{@{}r@{\hspace{0.8em}}p{\dimexpr\textwidth-1.9em\relax}@{}}',
                 [f'{number} & {step} ' + r'\\' for number, step in steps],
                 [note, 'Abbreviation: SD, standard deviation.'], tabular='tabular', size=r'\small\renewcommand{\arraystretch}{1.15}')


def percent(value):
    return f'{round(100 * value)}'.replace('-', MINUS)


def bound(value):
    """An interval's bound in points, with a decimal where none would round it to zero and hide which side of zero it lies on."""
    return f'{100 * value:.1f}'.replace('-', MINUS) if 0.0005 <= abs(value) < 0.005 else percent(value)


def difference(lead):
    """The model's located percentage minus the detector's, in points, with its interval, the units digits under each other."""
    return f"{r'\phantom{0}' if 0 <= lead['gap'] < 0.095 else ''}{percent(lead['gap'])} [{bound(lead['low'])}, {bound(lead['high'])}]"


def against(reading, names):
    """The detector among names that located the most lesions, which favors it: the feet it alarmed on, the lesions it located, and the model's difference from it."""
    if not names:
        return ['---'] * 3
    lead = max((RIVALS['test'][reading][name] for name in names), key=lambda lead: lead['best'])
    return [percent(lead['on_the_foot']['best']), percent(lead['best']), difference(lead)]


def detectors():
    def row(name, one_foot, two_foot):
        return latex(' & '.join([name, *against('one_foot', one_foot), *against('two_foot', two_foot)])) + r' \\'
    def block(name):
        return [r'\midrule', rf'\multicolumn{{7}}{{@{{}}l}}{{{name}}} \\']
    model = [RIVALS['test'][reading]['best rule'] for reading in FEET]
    free = [side for of in RIVALS['test'].values() for name, lead in of.items() if name != 'literal' for side in lead['lesion_free_foot'].values()]
    rows = [r' & \multicolumn{3}{c}{One foot} & \multicolumn{3}{c}{Both feet} \\', r'\cmidrule(r){2-4}\cmidrule{5-7}',
            r'Detector & Alarmed, \% & Located, \% & Difference & Alarmed, \% & Located, \% & Difference \\',
            *block('Temperature rules'),
            row(rf'\quad Six sites at {RULE_DEGC} °C', [], ['literal']),
            row(r'\quad Best rule', ['best rule'], ['best rule']),
            *block('Classical'),
            row(r'\quad Angiosome estimator', ['angiosome_one_foot'], ['angiosome_two_foot']),
            row(r'\quad Whitened matched filter', ['whitened_one_foot'], ['whitened_two_foot']),
            row(r'\quad Center-surround filter', *([name for name in CENTER_SURROUND if name.endswith(reading)] for reading in FEET)),
            *block('Learned from lesion-free feet alone'),
            row(r'\quad PaDiM', ['padim'], []),
            row(r'\quad PatchCore', ['patchcore'], []),
            row(r'\quad Normative inpainting', ['inpainting'], []),
            row(r'\quad Denoising autoencoder', ['denoising_one_foot'], ['denoising_two_foot']),
            *block('Trained on planted lesions'),
            row(r'\quad Linear model', ['linear_one_foot'], ['linear_two_foot']),
            row(r'\quad Model retrained without mean and SD', ['no_people_one_foot'], ['no_people_two_foot']),
            r'\quad Model & ' + ' & '.join(f"{percent(lead['on_the_foot']['method'])} & {percent(lead['method'])} & Reference" for lead in model) + r' \\']
    note = latex(
        "Alarmed counts an alarm anywhere on the foot with the lesion, and located one at the lesion. "
        "Differences are in percentage points, the model's located percentage minus the detector's, with 95% CIs. "
        f"All alarm on {percent(criteria.ALARM_RATE)}% of lesion-free people and {percent(min(free))}% to {percent(max(free))}% of lesion-free feet, "
        f"but the sole map's six sites at {RULE_DEGC} °C on {percent(ALARM['lesion_free_alarm']['literal'])}% and {percent(ALARM['lesion_free_foot_alarm']['literal'])}%. "
        'PaDiM reads features of DINOv2 \\cite{oquab2023} and PatchCore those of ResNet-50 \\cite{he2016}. A dash marks a reading the detector lacks.')
    return table(f'Alarms on Feet with Pre-Ulcerative Lesions of {RISE:g} °C and Lesions Located, by Detector.', 'detectors', r'{\textwidth}{@{\extracolsep{\fill}}lrr@{\hspace{8pt}}l@{\hspace{14pt}}rr@{\hspace{8pt}}l@{}}', rows, [note],
                 size=r'\small\setlength{\tabcolsep}{3pt}')


def outside_training():
    """The model against its best rule on INAOE's feet with the lesions of the second simulation and on each other camera, in each reading, at the
    camera's own thresholds and at INAOE's."""
    records = dict(STANDUP=STANDUP[f'{RISE:g}']) | CAMERAS | dict(INAOE=dict(own_thresholds=CONDITIONS['second_simulation'][f'{RISE:g}']))
    names = dict(STANDUP='STANDUP', IAC='IAC-TecMed', CINVESTAV='CINVESTAV', INAOE='Second simulation')

    def at(thresholds, record, reading):
        if thresholds not in record:
            return ['---'] * 5
        lead = record[thresholds][reading]
        return [percent(lead['best']), percent(lead['method']), difference(lead), *(percent(lead[share]) for share in ('best_alarm', 'method_alarm') if thresholds == 'inaoe_thresholds')]

    rows = [r" & & \multicolumn{3}{c}{Own thresholds} & \multicolumn{5}{c}{INAOE's thresholds} \\", r'\cmidrule(lr){3-5}\cmidrule(l){6-10}',
            r' & & \multicolumn{2}{c}{Located, \%} & & \multicolumn{2}{c}{Located, \%} & & \multicolumn{2}{c}{Alarm rate, \%} \\', r'\cmidrule(lr){3-4}\cmidrule(lr){6-7}\cmidrule(l){9-10}',
            r'Test & Feet & Rule & Model & Difference & Rule & Model & Difference & Rule & Model \\']
    for camera, record in records.items():
        rows.append(r'\midrule' if camera == 'STANDUP' else r'\addlinespace')
        rows += [latex(' & '.join([rf'\multirow{{2}}{{*}}{{{names[camera]}}}' if reading == 'one_foot' else '', feet, *at('own_thresholds', record, reading), *at('inaoe_thresholds', record, reading)])) + r' \\'
                 for reading, feet in FEET.items()]
    iac, cinvestav, at_risk = (records[camera] for camera in ('IAC', 'CINVESTAV', 'STANDUP'))
    own_rates = sorted({percent(round(criteria.ALARM_RATE * of['captures']) / of['captures']) for of in (iac, cinvestav, at_risk)})      # the rate nearest to INAOE's among so many captures
    note = latex(
        "The rule is the best one of each test. Differences are in percentage points, the model's percentage minus the rule's, with 95% CIs. "
        f"Alarm rates are of the same thermograms without planted lesions, and own thresholds set them to {' or '.join(own_rates)}%. INAOE's thresholds were carried over, with one foot without the alarm of the whole foot, since the expected mean depends on the camera and the room. A dash marks INAOE's own feet. "
        f"The lesions are {at_risk['lesions']:,} on STANDUP, {iac['lesions']:,} on IAC-TecMed, {cinvestav['lesions']:,} on CINVESTAV and {CONDITIONS['second_simulation'][f'{RISE:g}']['lesions']:,} of the second simulation on INAOE's feet.")
    return table(f'Lesions of {RISE:g} °C Located Outside the Model\u2019s Training.', 'cameras', r'{\textwidth}{@{\extracolsep{\fill}}llrrlrrlrr@{}}', rows, [note],
                 size=r'\small\setlength{\tabcolsep}{3pt}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in dict(table1=sources(), table2=lesion_conditions(), table3=procedure(), table4=outside_training(), table5=detectors()).items():
        (out / f'{name}.tex').write_text(text)
