"""The paper's tables as LaTeX, from the stored records. Table 1: the sources of the thermograms. Table 2: the procedure of
the model with both feet and with one, as pseudocode. Table 3: the lesions at RISE that each detector locates and the model's
difference from it, one block per property that sets the detectors apart. Table 4: the same comparison on the two other cameras.

    uv run python -m figures.tables [--out <dir>]
"""
import argparse
import json
from pathlib import Path

from alarm import train
from alarm.net import CONFIG, IN_PLANES, WIDTH, UNet
from comparison import cameras, criteria, rivals
from data.external import iac_metadata, iac_people
from data.inaoe import demographics
from detectors.rules import RULE_DEGC, TOLERANCE_CM
from lesions.build import RISE
from lesions.field import CONFIG as LESION_CONFIG

CINVESTAV_CAPTURES = 108       # thermograms in the set's archive
MINUS = '\N{MINUS SIGN}'
ALARM, RIVALS, CAMERAS = (json.loads(module.RESULTS.read_text()) for module in (criteria, rivals, cameras))
COUNTS = {4: 'four', 5: 'five', 6: 'six'}
CENTER_SURROUND = {reading: [f'{form}_{reading}' for form in forms] for reading, forms in
                   dict(two_foot=['center_surround', 'cellwise', 'cellwise_center_surround'], one_foot=['center_surround', 'cellwise_center_surround']).items()}


def latex(text):
    return text.replace('%', r'\%').replace(' °C', r'\,°C').replace(MINUS, r'$-$')


def table(caption, label, columns, rows, note, environment='table*', placement='', tabular='tabular*', size=r'\small'):
    """A LaTeX table in booktabs rules: rows holds its header and body, note the lines under it."""
    return '\n'.join([rf'\begin{{{environment}}}{placement}', rf'\caption{{{latex(caption)}}}', rf'\label{{tab:{label}}}', size,
                      rf'\begin{{{tabular}}}{columns}', r'\toprule', *rows, r'\bottomrule', rf'\end{{{tabular}}}', r'\par\smallskip\footnotesize',
                      *note, rf'\end{{{environment}}}']) + '\n'


def sources():
    captures, diameters = ALARM['captures'], [d for zone in LESION_CONFIG['diameter_cm'].values() for d in zone]
    rises = [f'{rise:g}' for rise in LESION_CONFIG['amplitudes_c']]
    taken = dict(INAOE=captures['INAOE']['used'], IAC=captures['IAC']['used'] + captures['IAC']['left_out'], CINVESTAV=CINVESTAV_CAPTURES)

    sheet = demographics()
    with_diabetes, without_diabetes = (sheet[sheet.group == group] for group in ('DM', 'CG'))
    def people(group):
        age = group.age.astype(float)
        return [len(group), (group.sex == 'F').sum(), f'{age.mean():.1f} ({age.std():.1f})']
    iac = [iac_metadata(person) for person in iac_people()]
    [iac_diabetes] = {fields['Diabetic'] for fields in iac}
    none = '---'
    groups = [
        [r'\multirow{2}{*}{INAOE}', r'\multirow{2}{*}{FLIR E60 or E6}', 'Yes', *people(with_diabetes), captures['INAOE']['used'], taken['INAOE']],
        ['', '', 'No', *people(without_diabetes), len(without_diabetes), len(without_diabetes)],
        ['IAC-TecMed', 'Thermal Expert TE-Q1 Plus', iac_diabetes, len(iac), sum(fields['Sex'] == 'Woman' for fields in iac), none,
         captures['IAC']['used'], taken['IAC']],
        ['CINVESTAV', 'Fluke Ti32', 'Both', cameras.CINVESTAV_PEOPLE, none, none, captures['CINVESTAV']['used'], taken['CINVESTAV']]]
    rows = [r' & & & \multicolumn{3}{c}{People} & \multicolumn{2}{c}{Thermograms} \\', r'\cmidrule(lr){4-6}\cmidrule(l){7-8}',
            r'Source & Camera & Diabetes & Number & Women & Age, y & Used & Taken \\', r'\midrule',
            *(' & '.join(map(str, group)) + r' \\' for group in groups)]
    note = latex(
        'Age as mean (SD). A dash marks a value that the release does not give reliably. INAOE, the INAOE plantar thermogram database, one thermogram of both feet per person at 1~m. '
        'IAC-TecMed, volunteers without foot disease, four thermograms each. CINVESTAV, the CINVESTAV foot-sole set \\cite{maldonado2020}, '
        'whose number of people is from a review \\cite{teixeira2026}. Its thermograms name no person, so each of the '
        f"{ALARM['cinvestav_sessions']} sessions, runs of consecutive thermograms of the same feet, was read once and resampled as one person. "
        f"Planted lesions: {LESION_CONFIG['lesions_per_zone']} in each of the nine plantar zones "
        f"of each of the {ALARM['feet']} feet of the INAOE people with diabetes, {ALARM['lesions_per_rise']:,} at each peak rise of "
        f"{', '.join(rises[:-1])} and {rises[-1]} °C, with diameters from {min(diameters):g} to {max(diameters):g} cm and depths down to {max(LESION_CONFIG['deep_top_mm'].values()):g} mm by zone, some under a callus or within a "
        'broader warm area.')
    return table('Data Sources.', 'data', r'{\textwidth}{@{\extracolsep{\fill}}lllrrlrr@{}}', rows, [note, 'Abbreviation: SD, standard deviation.'],
                 size=r'\small\setlength{\tabcolsep}{4pt}')


def procedure():
    steps = [
        ('1', r"$f \leftarrow$ the sole map's 128 $\times$ 48 cells, each its pixels' mean weighted by skin reliability"),
        ('2', r"$d \leftarrow f$ minus its mean over the cells with enough skin under them"),
        ('3', r"$p \leftarrow$ per-cell mean and SD of $d$ over lesion-free feet"),
        ('4', r"\textbf{if} the other foot is imaged:"),
        ('', r"\quad $r \leftarrow$ the other foot's $d$, mirrored, toe rows as a local maximum"),
        ('', r"\quad $t_\mathrm{toe}, t_\mathrm{sole} \leftarrow$ the two-foot thresholds"),
        ('', r"\textbf{else}:"),
        ('', r"\quad $r \leftarrow 0$"),
        ('', r"\quad $t_\mathrm{toe}, t_\mathrm{sole} \leftarrow$ the one-foot thresholds"),
        ('5', r"$m \leftarrow M(d, p, r)$, the rise attributed to a lesion at each cell"),
        ('6', r"alarm $\leftarrow$ $\max m$ over the toe rows $> t_\mathrm{toe}$ \textbf{or} $\max m$ over the rest of the sole $> t_\mathrm{sole}$"),
        ('7', r"location $\leftarrow$ the cell of the maximum that exceeds its threshold more")]
    toe_share = {reading: rate / criteria.ALARM_RATE for reading, rate in ALARM['toe_alarm_rate'].items()}
    note = latex(
        'The thresholds $t_\\mathrm{toe}$ and $t_\\mathrm{sole}$ are set for each reading on lesion-free thermograms so that the alarm rate is met and the '
        f"toe share, the part of the alarms that the toe rows raise, is about {100 * round(toe_share['two_foot'], 1):.0f}% with both feet and "
        f"{100 * round(toe_share['one_foot'], 1):.0f}% with one. The inputs of $M$ also mark "
        f"the valid cells and give the cell size. $M$ is a U-Net of {sum(weight.numel() for weight in UNet(IN_PLANES, WIDTH, 1).parameters()):,} parameters. It "
        f"learned the planted rise by squared error, a hotspot's cells weighing {train.SIGNAL_WEIGHT:g} times the others, over {CONFIG['model']['steps']:,} batches of "
        f"{train.BATCH} feet, half of them without a hotspot. The hotspots' sources were {min(train.TRAIN_SOURCES)} to {max(train.TRAIN_SOURCES)} cm across and "
        f"{min(train.TRAIN_DEPTHS)} to {max(train.TRAIN_DEPTHS):g} mm deep, with peak rises of {train.AMPLITUDE_RANGE[0]} to {train.AMPLITUDE_RANGE[1]:g} °C. "
        f"On {100 * train.CAMERA_P:g}% of the training thermograms the temperatures were varied as another camera might read them, with the contrast scaled by "
        f"{train.CAMERA_GAIN[0]} to {train.CAMERA_GAIN[1]}, noise of up to {train.CAMERA_NOISE_C} °C and, in {100 * train.BLUR_P:g}% of the batches, a blur.")
    return table('Procedure of the Model with Both Feet and with One.', 'procedure', r'{@{}p{1.2em}@{}p{\dimexpr\textwidth-1.2em\relax}@{}}',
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
        return ['---', '---']
    lead = max((RIVALS['lesions'][reading][name] for name in names), key=lambda lead: lead['best'])
    return [percent(lead['best']), difference(lead)]


def detectors():
    def row(name, two_foot, one_foot):
        return latex(' & '.join([name, *against('two_foot', two_foot), *against('one_foot', one_foot)])) + r' \\'
    def block(name):
        return [r'\midrule', rf'\multicolumn{{5}}{{@{{}}l}}{{{name}}} \\']
    model = {reading: RIVALS['lesions'][reading]['best rule']['method'] for reading in ('two_foot', 'one_foot')}
    rows = [r' & \multicolumn{2}{c}{Both feet} & \multicolumn{2}{c}{Other foot hidden} \\', r'\cmidrule(lr){2-3}\cmidrule(l){4-5}',
            r'Detector & Located, \% & Difference, points & Located, \% & Difference, points \\', r'\midrule',
            row(f'Six-site rule at {RULE_DEGC} °C', ['literal'], []),
            row('Best rule', ['best rule'], ['best rule']),
            *block('Classical'),
            row(r'\quad Angiosome estimator', ['angiosome_two_foot'], ['angiosome_one_foot']),
            row(r'\quad Whitened matched filter', ['whitened_two_foot'], ['whitened_one_foot']),
            row(r'\quad Center-surround filter', CENTER_SURROUND['two_foot'], CENTER_SURROUND['one_foot']),
            *block('Learned from lesion-free feet alone'),
            row(r'\quad PaDiM', [], ['padim']),
            row(r'\quad PatchCore', [], ['patchcore']),
            row(r'\quad Normative inpainting', [], ['inpainting']),
            row(r'\quad Denoising autoencoder', ['denoising_two_foot'], ['denoising_one_foot']),
            *block('Trained on planted hotspots'),
            row(r'\quad Linear model', ['linear_two_foot'], ['linear_one_foot']),
            row(r'\quad Without lesion-free mean, SD', ['no_people_two_foot'], ['no_people_one_foot']),
            rf"\quad Model & {percent(model['two_foot'])} & Reference & {percent(model['one_foot'])} & Reference \\"]
    note = latex(
        "The difference is the model's located sensitivity minus the detector's, in percentage points and before rounding, with its 95% confidence interval in "
        f"brackets, as in Figure~\\ref{{fig:rise}}. The best rule is chosen from {COUNTS[len(criteria.RULES['two_foot'])]} forms with both feet and from "
        f"{COUNTS[len(criteria.RULES['one_foot'])]} one-foot rules with the other foot hidden. Four of the {COUNTS[len(criteria.RULES['two_foot'])]} forms read the six sites, at fixed "
        f"cells or on each foot's landmarks, each at the alarm rate or at {RULE_DEGC} °C, where they alarm on {percent(ALARM['lesion_free_alarm']['literal'])}% of people. The other two "
        "remove the mean difference between the feet, one at the six sites and the tolerant form at every cell against the other foot's maximum within "
        f"{TOLERANCE_CM} cm. The angiosome estimator takes the left-right difference of an arterial territory minus that of the whole feet or, with the other "
        "foot hidden, the territory's hottest cell minus its mean. A dash marks a detector that uses one foot only or, for the six-site rule, needs both. Abbreviation: SD, standard deviation.")
    return table(f'Located Sensitivity to {RISE:g} °C Lesions by Detector.', 'detectors', r'{\textwidth}{@{\extracolsep{\fill}}lrlrl@{}}', rows, [note],
                 environment='table', placement='[!t]')


def other_cameras():
    """The model against its best rule on each camera and reading, at the two sets of thresholds."""
    blocks = {"INAOE's thresholds, unchanged": 'inaoe_thresholds', "Thresholds set on the camera's own lesion-free thermograms": 'own_thresholds'}
    rows = [r' & & \multicolumn{2}{c}{Alarm rate, \%} & \multicolumn{2}{c}{Located, \%} & \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}',
            r'Camera & Feet & Best rule & Model & Best rule & Model & Difference, points \\']
    for heading, thresholds in blocks.items():
        rows += [r'\midrule', rf'\multicolumn{{7}}{{@{{}}l}}{{{heading}}} \\']
        for camera, name in dict(IAC='IAC-TecMed', CINVESTAV='CINVESTAV').items():
            for reading, feet in dict(two_foot='Both feet', one_foot='Other foot hidden').items():
                lead = CAMERAS[camera][thresholds][reading]
                rows.append(latex(' & '.join([rf'\multirow{{2}}{{*}}{{\quad {name}}}' if reading == 'two_foot' else '', feet,
                                              *(percent(lead[column]) for column in ('best_alarm', 'method_alarm', 'best', 'method')),
                                              difference(lead)])) + r' \\')
    iac, cinvestav = CAMERAS['IAC'], CAMERAS['CINVESTAV']
    note = latex(
        f"Lesions as on INAOE's feet, two per zone on one foot of each thermogram, {iac['lesions']:,} on the {iac['captures']} of IAC-TecMed's "
        f"{iac['people']} people and {cinvestav['lesions']:,} on one thermogram of each of CINVESTAV's {cinvestav['captures']} sessions. The alarm rate is of "
        'thermograms without a planted lesion, and the best rule is the one that locates the most of the lesions. Differences and their 95% confidence intervals, in brackets, are as in Table~\\ref{tab:detectors}, over 2000 resamples of people '
        'or sessions, which choose the best rule again and, in the lower block, set the thresholds again.')
    return table(f'Located Sensitivity to {RISE:g} °C Lesions on Two Other Cameras.', 'cameras', r'{\textwidth}{@{\extracolsep{\fill}}llrrrrl@{}}', rows, [note],
                 environment='table', placement='[!t]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in dict(table1=sources(), table2=procedure(), table3=detectors(), table4=other_cameras()).items():
        (out / f'{name}.tex').write_text(text)
