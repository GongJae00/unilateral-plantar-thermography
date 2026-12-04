"""The paper's tables as LaTeX, from the stored records. Table 1: the sources of the thermograms. Table 2: the six conditions the
planted lesions are drawn after. Table 3: the procedure, as pseudocode, for one foot and with the other foot beside it. Table 4: the
model against the best rule on lesions of another simulation and on the three other cameras. Table 5: the pre-ulcerative lesions at
RISE that each detector locates and the model's difference from it, one block per property that sets the detectors apart. Wherever
both readings stand, one foot comes first.

    uv run python -m figures.tables [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from alarm import train
from alarm.net import CONFIG, IN_PLANES, UNet
from alarm.whole_foot import BLOCK, SHRINKAGE
from comparison import cameras, conditions, criteria, rivals, standup
from comparison.located import REGIONS
from data.external import CINVESTAV_PEOPLE, ONE_FOOT, STANDUP_FOOT_CM, iac_metadata, iac_people, standup_listing
from data.inaoe import demographics
from detectors.filters import CENTER_SURROUND
from detectors.rules import RULE_DEGC, TOLERANCE_CM
from figures.style import FEET, NAMES
from layer.cells import EDGE_MM, GATE_DROP_C
from lesions import heat, law
from lesions.build import RISE, RISES

MINUS = '\N{MINUS SIGN}'
ALARM, RIVALS, CAMERAS, CONDITIONS, STANDUP = (json.loads(module.RESULTS.read_text()) for module in (criteria, rivals, cameras, conditions, standup))
COUNTS = {4: 'four', 5: 'five', 6: 'six'}


def latex(text):
    return text.replace('%', r'\%').replace(' °C', r'\,°C').replace(MINUS, r'$-$')


def table(caption, label, columns, rows, note, tabular='tabular*', size=r'\small'):
    """A LaTeX table in booktabs rules: rows holds its header and body, note the lines under it."""
    return '\n'.join([r'\begin{table}', rf'\caption{{{latex(caption)}}}', rf'\label{{tab:{label}}}', size,
                      rf'\begin{{{tabular}}}{columns}', r'\toprule', *rows, r'\bottomrule', rf'\end{{{tabular}}}', r'\par\smallskip\footnotesize',
                      *note, r'\end{table}']) + '\n'


def sources():
    captures = ALARM['captures']
    sheet = demographics()
    with_diabetes, without_diabetes = (sheet[sheet.group == group] for group in ('DM', 'CG'))
    def people(group):
        age = group.age.astype(float)
        return [len(group), (group.sex == 'F').sum(), f'{age.mean():.1f} ({age.std():.1f})']
    iac = [iac_metadata(person) for person in iac_people()]
    [iac_diabetes] = {fields['Diabetic'] for fields in iac}
    risk, none = standup_listing().risk.value_counts(), '---'
    groups = [
        [r'\multirow{2}{*}{INAOE}', r'\multirow{2}{*}{FLIR E60 or E6}', 'Yes', *people(with_diabetes), captures['INAOE']],
        ['', '', 'No', *people(without_diabetes), len(without_diabetes)],
        ['IAC-TecMed', 'Thermal Expert TE-Q1 Plus', iac_diabetes, len(iac), sum(fields['Sex'] == 'Woman' for fields in iac), none, captures['IAC']],
        ['CINVESTAV', 'Fluke Ti32', 'Both', CINVESTAV_PEOPLE, none, none, captures['CINVESTAV']],
        ['STANDUP', 'FLIR ONE Pro', 'Yes', risk.sum(), none, none, risk.sum()]]
    rows = [r' & & & \multicolumn{3}{c}{People} & \\', r'\cmidrule(lr){4-6}',
            r'Source & Camera & Diabetes & Number & Women & Age, y & Thermograms \\', r'\midrule',
            *(' & '.join(map(str, group)) + r' \\' for group in groups)]
    note = latex(
        'The model was trained on INAOE alone. Age as mean (SD). A dash marks a value that the release does not give reliably. INAOE, the INAOE plantar thermogram database, one thermogram of both feet per person at 1~m. '
        'IAC-TecMed, volunteers without foot disease, four thermograms each. CINVESTAV, the CINVESTAV foot-sole set \\cite{maldonado2020}, '
        f'without its {COUNTS[len(ONE_FOOT)]} thermograms of a single foot. Its number of people is from a review \\cite{{teixeira2026}}. Its thermograms name no person, so each of the '
        f"{ALARM['cinvestav_sessions']} sessions, runs of consecutive thermograms of the same feet, was read once and resampled as one person. "
        "STANDUP \\cite{bouallal2022}, people with type 2 diabetes without an ulcer or an amputation, one thermogram each, taken before their feet were cooled and scaled so that the two feet average "
        f"INAOE's {STANDUP_FOOT_CM} cm, since the release gives no scale, "
        f"{risk['R0']} of them in the set's group without neuropathy or ischemia, {risk['R1']} in that with neuropathy alone and {risk['R2']} in its high-risk group, which includes those with ischemia.")
    return table('Data Sources.', 'data', r'{\textwidth}{@{\extracolsep{\fill}}lllrrlr@{}}', rows, [note, 'Abbreviation: SD, standard deviation.'],
                 size=r'\small\setlength{\tabcolsep}{4pt}')


def lesion_conditions():
    """What the law of lesions/law.py draws for each condition, with the share of its lesions that can reach RISE."""
    sites = {'Toes': ['hallux', 'lesser_toes'], 'Heads': ['heads'], 'Midfoot': ['midfoot'], 'Heel': ['heel']}

    def row(condition, name):
        limits, shares = law.CONDITIONS[condition], law.sites(condition)
        tops = np.array([*(limits['deep_top_mm'].values() if 'deep_top_mm' in limits else []), *([[law.CONFIG['dermis_top_mm']] * 2] if limits['deep_share'] < 1 else [])])
        foot = limits.get('whole_foot', dict(share=0))
        of_foot = f"{percent(foot['of_rise'][0])}\N{EN DASH}{percent(foot['of_rise'][1])}" if foot['share'] else '---'
        wounds = limits.get('wound', dict(share=0))['share']
        calluses = (1 - wounds) * limits['callus'] * sum(share * law.CONFIG['callus']['site_share'][zone] for zone, share in shares.items())
        return ' & '.join([name, *(percent(sum(shares.get(zone, 0) for region in regions for zone in REGIONS[region])) for regions in sites.values()),
                           '\N{EN DASH}'.join(f'{top:g}' for top in sorted({tops.min(), tops.max()})), percent(calluses), percent(wounds),
                           percent(CONDITIONS['by_condition'][condition][f'{RISE:g}']['reached']), of_foot]) + r' \\'

    rows = [r' & \multicolumn{4}{c}{Site, \%} & Depth, & \multicolumn{3}{c}{Lesions, \%} & Whole foot, \\', r'\cmidrule(lr){2-5}\cmidrule(lr){7-9}',
            r'Condition & Toes & Heads & Midfoot & Heel & mm & Callus & Wound & ' + latex(f'Reach {RISE:g} °C') + r' & \% of rise \\', r'\midrule',
            *(row(*named) for named in NAMES.items())]
    rises = [f'{rise:g}' for rise in RISES]
    shallow = {condition: percent(1 - limits['deep_share']) for condition, limits in law.CONDITIONS.items()}
    warmer = {condition: percent(limits['whole_foot']['share']) for condition, limits in law.CONDITIONS.items() if 'whole_foot' in limits}
    note = latex(
        f"Two lesions per site for pre-ulcerative inflammation and one for the others, in each of the {ALARM['feet']} feet of the INAOE people with diabetes, each at the peak rises of "
        f"{', '.join(rises[:-1])} and {rises[-1]} °C that it reaches within {1 + heat.MOST_PERFUSION / heat.DERMIS[1]:g} times the perfusion of normal skin. Site, of all lesions drawn. Heads, the metatarsal heads. "
        f"Depth, of the top of the inflamed tissue, {law.CONFIG['dermis_top_mm']} mm in {shallow['pre_ulcer']}% of pre-ulcerative inflammation, all ulcers, {shallow['infection']}% of infections and {shallow['osteomyelitis']}% of "
        'osteomyelitis. Callus and wound, the lesions under a callus, which cools the skin over it, and with an open wound, whose bed is cooler than the skin '
        f"around it. Whole foot, the part of the rise by which the rest of the foot warms as well, in {warmer['infection']}% of infections, {warmer['osteomyelitis']}% of osteomyelitis and all Charcot feet. "
        'Sources: the sites of pre-ulcerative inflammation, ulcers and infection \\cite{bus2013,bus2021} and of Charcot feet \\cite{bradley2025,giurato2026}, and the width, wound and warmth of the foot in '
        'pre-ulcerative inflammation \\cite{stess1986,nishide2009,oe2017,renero2018,bougrine2022,schuster2017}, deep tissue injury \\cite{higashino2014,koerner2019}, ulcers '
        '\\cite{stess1986,holman2024,collins2025}, infection and osteomyelitis \\cite{hutting2020,vannetten2013,collins2025} and Charcot feet \\cite{vannetten2013}. The sites of deep tissue injury and '
        'osteomyelitis, the shapes, depths and calluses and the width in Charcot feet are our choice.')
    return table('Conditions After Which the Lesions Were Drawn.', 'conditions', r'{\textwidth}{@{\extracolsep{\fill}}lrrrr@{\hspace{9pt}}rrrrr@{}}', rows, [note],
                 size=r'\small\setlength{\tabcolsep}{2.5pt}')


def procedure():
    whole_foot = {reading: ALARM['thresholds'][reading][f'{reading}_whole_c'] for reading in FEET}
    steps = [
        ('1', r"$f \leftarrow$ weighted mean of the pixels in each cell of the sole map"),
        ('2', r"$d \leftarrow f$ minus the foot's mean"),
        ('3', r"$p \leftarrow$ mean and SD of $d$ in each cell over other people's lesion-free feet"),
        ('4', r"\textbf{if} this foot alone is imaged:"),
        ('5', r"\quad $r \leftarrow 0$"),
        ('6', r"\quad $w \leftarrow$ how much warmer the foot is than its own pattern leads one to expect"),
        ('7', r"\quad $t, t_w \leftarrow$ the one-foot thresholds"),
        ('8', r"\textbf{else}:"),
        ('9', r"\quad $r \leftarrow$ the other foot's $d$, mirrored, its toe rows the highest $d$ nearby"),
        ('10', r"\quad $w \leftarrow$ the foot's mean minus the other foot's"),
        ('11', r"\quad $t, t_w \leftarrow$ the two-foot thresholds"),
        ('12', r"$m \leftarrow M(d, p, r)$, the lesion's rise in each cell, standardized over lesion-free feet"),
        ('13', r"alarm $\leftarrow$ $\max m \geq t$ \textbf{or} $w \geq t_w$"),
        ('14', r"mark $\leftarrow$ the cell of $\max m$")]
    training = law.CONFIG['training']
    note = latex(
        f'In $f$, the weight of a pixel rises from 0 at the outline to 1 at {EDGE_MM:g} mm inside it and is 0 on a steep edge more than {GATE_DROP_C} °C colder than the skin around, as between toes. '
        'With one foot, $w$ is $\\mathbf{1}^{\\top}\\Sigma^{-1}(f - \\mu)/\\mathbf{1}^{\\top}\\Sigma^{-1}\\mathbf{1}$, the generalized least squares estimate of a rise that all places of the foot share, '
        f"over blocks of {BLOCK} × {BLOCK} cells, with the mean $\\mu$ and the covariance $\\Sigma$, shrunk by {percent(SHRINKAGE)}% to its diagonal, of other people's lesion-free feet. The threshold $t_w$ is {whole_foot['two_foot']:g} °C with both feet and, with one foot, "
        f"the {whole_foot['one_foot']:.1f} °C that as many lesion-free people reach. The threshold $t$ is then set for each reading on lesion-free thermograms so that the alarm rate is met. The inputs of $M$ also mark "
        "the valid cells and give the cell size. The output of each training of $M$ is centered and divided by its SD over the lesion-free feet of the people with diabetes on whom the model was chosen, and the trainings are then averaged. "
        f"$M$ is a U-Net of {sum(weight.numel() for weight in UNet(IN_PLANES, CONFIG['model']['width'], 1).parameters()):,} parameters. It "
        f"learned the planted rise by squared error, in which the cells where a lesion exceeds a tenth of its peak share the weight of {train.LESION_WEIGHT:,.0f} cells whatever its area, over {CONFIG['model']['steps']:,} batches of "
        f"{train.BATCH} feet, half of them without a lesion, with AdamW at a rate that fell from {train.LEARNING_RATE} to 0 as a cosine. Each training foot carried {training['lesions_per_foot']} lesions of its own, all pre-ulcerative and "
        f"{percent(training['toe_share'])}% of them on the toes, at a peak rise drawn anew each time from {training['rise_c'][0]} to {training['rise_c'][1]:g} °C, whatever perfusion it needs. "
        f"On {100 * train.CAMERA_P:g}% of the training thermograms the temperatures were varied as another camera might read them, with the contrast scaled by "
        f"{train.CAMERA_GAIN[0]} to {train.CAMERA_GAIN[1]}, noise with an SD of up to {train.CAMERA_NOISE_C} °C and, in {100 * train.BLUR_P:g}% of the batches, a blur. "
        f"As lesion-free feet differ from one another, the toes were offset by up to {train.REGION_C['toes']:g} °C and slopes of up to {train.REGION_C['length']:g} °C from heel to toe and {train.REGION_C['width']:g} °C from side "
        f"to side were added, each on {100 * train.REGION_P:g}%. "
        f"On {100 * train.EDGE_P:g}% the outermost cells were mixed with a background of {train.SURROUND_C[0]:g} to {train.SURROUND_C[1]:g} °C, as a blurred or misplaced outline mixes them.")
    return table('Procedure for One Foot, With the Other Foot Where It Is Imaged.', 'procedure', r'{@{}r@{\hspace{0.8em}}p{\dimexpr\textwidth-1.9em\relax}@{}}',
                 [f'{number} & {step} ' + r'\\' for number, step in steps],
                 [note, 'Abbreviation: SD, standard deviation.'], tabular='tabular', size=r'\small\renewcommand{\arraystretch}{1.15}')


def percent(value):
    return f'{round(100 * value)}'.replace('-', MINUS)


def bound(value):
    """An interval's bound in points, with a decimal where none would round it to zero and hide which side of zero it lies on."""
    return f'{100 * value:.1f}'.replace('-', MINUS) if 0.0005 <= abs(value) < 0.005 else percent(value)


def difference(lead):
    """The model's located percentage minus the detector's, in points, with its interval, the units digits under each other."""
    return f"{r'\phantom{0}' if abs(lead['gap']) < 0.095 else ''}{percent(lead['gap'])} [{bound(lead['low'])}, {bound(lead['high'])}]"


def against(reading, names):
    """The detector among names that located the most lesions, which favors it, and the model's difference from it."""
    if not names:
        return [r'\multicolumn{2}{c}{---}']
    lead = max((RIVALS['test'][reading][name] for name in names), key=lambda lead: lead['best'])
    return [percent(lead['best']), difference(lead)]


def detectors():
    def row(name, one_foot, two_foot):
        return latex(' & '.join([name, *against('one_foot', one_foot), *against('two_foot', two_foot)])) + r' \\'
    def block(name):
        return [r'\midrule', rf'\multicolumn{{5}}{{@{{}}l}}{{{name}}} \\']
    model = {reading: RIVALS['test'][reading]['best rule']['method'] for reading in ('one_foot', 'two_foot')}
    rows = [r' & \multicolumn{2}{c}{One foot} & \multicolumn{2}{c}{Both feet} \\', r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
            r'Detector & Located, \% & Difference, points & Located, \% & Difference, points \\', r'\midrule',
            row(f'Six-site rule at {RULE_DEGC} °C', [], ['literal']),
            row('Best rule', ['best rule'], ['best rule']),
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
            row(r'\quad Model without $p$', ['no_people_one_foot'], ['no_people_two_foot']),
            rf"\quad Model & {percent(model['one_foot'])} & Reference & {percent(model['two_foot'])} & Reference \\"]
    literal = ' and '.join(sorted({percent(ALARM['lesion_free_alarm'][rule]) for rule in criteria.LITERAL_RULES}))
    note = latex(
        f"The difference is the model's located sensitivity minus the detector's, as in Table~\\ref{{tab:cameras}}. The best rule is chosen from {COUNTS[len(criteria.RULES['one_foot'])]} one-foot rules and, with both feet, from "
        f"{COUNTS[len(criteria.RULES['two_foot'])]} forms of the {RULE_DEGC} °C rule. The median of the six sites is read without the room temperature that Lavery et al. subtract from it, since the sets do not all record it. Four of the forms read the six sites, at fixed "
        f"cells or on each foot's landmarks, each at the alarm rate or at {RULE_DEGC} °C, where they alarm on {literal}% of people. The other two "
        "remove the mean difference between the feet, one at the six sites and the tolerant form at every cell against the other foot's maximum within "
        f"{TOLERANCE_CM} cm. The angiosome estimator takes the hottest cell of an arterial territory minus the territory's mean or, with both feet, the left-right difference of a territory minus that of the "
        'whole feet. The center-surround row holds the better of two ways to standardize the filter. Every detector but the rules and the angiosome estimator also has the alarm of the whole '
        'foot ($w$ in Table~\\ref{tab:procedure}). PaDiM reads the features of DINOv2 \\cite{oquab2023} and PatchCore those of ResNet-50 \\cite{he2016}. A dash marks a detector that uses one foot only or, for the six-site rule, needs both. The input $p$ is the mean and standard deviation of lesion-free feet.')
    return table(f'Located Sensitivity to Pre-Ulcerative Lesions of {RISE:g} °C by Detector.', 'detectors', r'{\textwidth}{@{\extracolsep{\fill}}lrl@{\hspace{14pt}}rl@{}}', rows, [note],
                 size=r'\small\setlength{\tabcolsep}{3pt}')


def outside_training():
    """The model against its best rule in each reading on INAOE's feet with the lesions of the second simulation, and on each other camera
    at the two sets of thresholds."""
    records = CAMERAS | dict(STANDUP=STANDUP[f'{RISE:g}'])
    second = CONDITIONS['second_simulation'][f'{RISE:g}']
    alarm_rate = ALARM['lesion_free_alarm']
    records['INAOE'] = dict(inaoe_thresholds={reading: second[reading] | dict(best_alarm=alarm_rate[second[reading]['rule']], method_alarm=alarm_rate[reading]) for reading in FEET})
    blocks = {"INAOE's thresholds, unchanged": 'inaoe_thresholds', "Thresholds set on the camera's own thermograms without planted lesions": 'own_thresholds'}
    rows = [r' & & \multicolumn{2}{c}{Alarm rate, \%} & \multicolumn{2}{c}{Located, \%} & \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
            r'Thermograms & Feet & Best rule & Model & Best rule & Model & Difference, points \\']
    for heading, thresholds in blocks.items():
        rows += [r'\midrule', rf'\multicolumn{{7}}{{@{{}}l}}{{{heading}}} \\']
        for camera, name in dict(INAOE='INAOE, second simulation', IAC='IAC-TecMed', CINVESTAV='CINVESTAV', STANDUP='STANDUP').items():
            if thresholds not in records[camera]:
                continue
            for reading, feet in FEET.items():
                lead = records[camera][thresholds][reading]
                rows.append(latex(' & '.join([rf'\multirow{{2}}{{*}}{{\quad {name}}}' if reading == 'one_foot' else '', feet,
                                              *(percent(lead[column]) for column in ('best_alarm', 'method_alarm', 'best', 'method')),
                                              difference(lead)])) + r' \\')
    iac, cinvestav, at_risk = (records[camera] for camera in ('IAC', 'CINVESTAV', 'STANDUP'))
    at_groups = {group: percent(shares['one_foot']) for group, shares in STANDUP['alarm_rate'].items()}
    note = latex(
        f"The second simulation places {second['lesions']:,} lesions on INAOE's feet, the warmth of point sources in uniform tissue, without a callus, blur or limit on perfusion. On the other cameras, which the models of all "
        f"five folds read together, pre-ulcerative lesions as on INAOE's feet were planted on one foot of each thermogram. Of these, {iac['lesions']:,} reached {RISE:g} °C on the {iac['captures']} of IAC-TecMed's "
        f"{iac['people']} people, {cinvestav['lesions']:,} on one thermogram of each of CINVESTAV's {cinvestav['captures']} sessions and {at_risk['lesions']:,} on those of STANDUP's {at_risk['people']} people. On another camera INAOE's thresholds leave out the one-foot alarm of the whole foot, "
        "because a camera and its room shift the level that it reads, and the model's output takes the whole alarm rate. The alarm rate is of "
        "thermograms without a planted lesion, and the best rule is the one that locates the most of the lesions. The difference is the model's located sensitivity minus that rule's, in percentage points and "
        f'before rounding, with its 95% confidence interval in brackets over {criteria.DRAWS} resamples of people or sessions, which choose the best rule again and, except for INAOE\'s thresholds on another camera, set the thresholds again. '
        f"With INAOE's thresholds and one foot, the model alarmed on {at_groups['R0']}% of STANDUP's people without neuropathy or ischemia, {at_groups['R1']}% of those with neuropathy alone and "
        f"{at_groups['R2']}% of its high-risk group.")
    return table(f'Located Sensitivity to Lesions of {RISE:g} °C Outside the Model\u2019s Training.', 'cameras', r'{\textwidth}{@{\extracolsep{\fill}}llrrrrl@{}}', rows, [note])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in dict(table1=sources(), table2=lesion_conditions(), table3=procedure(), table4=outside_training(), table5=detectors()).items():
        (out / f'{name}.tex').write_text(text)
