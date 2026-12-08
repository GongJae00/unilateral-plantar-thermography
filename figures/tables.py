"""The paper's tables as LaTeX, from the stored records. Table 1: the datasets. Table 2: the six conditions the simulated lesions
are drawn after. Table 3: the procedure, as pseudocode, for one foot and with the other foot beside it. Table 4: what the best rule and the
model find of the pre-ulcerative lesions of RISE on every dataset, with one foot and with both. Table 5: what detectors of other kinds find with one foot. Wherever both readings stand, one foot comes first. Table 2 reads the widths of
the planted lesions from the reported run, the others need the stored records and the datasets' lists of people alone.

    uv run python -m figures.tables [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from alarm.whole_foot import BLOCK
from comparison import criteria
from comparison.generalization import cameras, standup
from comparison.performance import conditions, located, rivals
from comparison.performance.located import width_at_skin
from data.sets.external import CINVESTAV_PEOPLE, iac_metadata, iac_people, standup_listing
from data.sets.inaoe import REPORTED, demographics
from detectors.images.filters import CENTER_SURROUND
from figures.style import FEET, NAMES
from lesions.planting.build import RISE, stored_reads
from lesions.simulation import law

MINUS = '\N{MINUS SIGN}'
ALARM, RIVALS, CAMERAS, CONDITIONS, LOCATED, STANDUP = (json.loads(module.RESULTS.read_text()) for module in (criteria, rivals, cameras, conditions, located, standup))


def latex(text):
    return text.replace('%', r'\%').replace(' °C', r'\,°C').replace(MINUS, r'$-$')


def padded(value, digits=2):
    """A number whose digits stand under those of the column's longest."""
    return r'\phantom{0}' * (digits - len(str(value))) + str(value)


def table(caption, label, columns, rows, note, tabular='tabular*', size=r'\small'):
    """A LaTeX table in booktabs rules: rows holds its header and body, note the lines under it."""
    return '\n'.join([r'\begin{table}', rf'\caption{{{latex(caption)}}}', rf'\label{{tab:{label}}}', size,
                      rf'\begin{{{tabular}}}{columns}', r'\toprule', *rows, r'\bottomrule', rf'\end{{{tabular}}}', r'\par\smallskip\footnotesize',
                      *note, r'\end{table}']) + '\n'


STANDUP_WOMEN_AND_AGE = 91, 63     # by Bouallal et al. 2022, doi:10.12688/openreseurope.14706.1
CHILD_AGE = 10                     # years, below which an age that IAC-TecMed enters for its adult volunteers is an error


def datasets():
    captures, none = ALARM['captures'], '---'
    sheet = demographics()
    with_diabetes, without_diabetes = (sheet[sheet.group == group] for group in ('DM', 'CG'))
    def people(group):
        age = group.age.astype(float)
        return [len(group), padded((group.sex == 'F').sum()), f'{age.mean():.1f} ({age.std():.1f})']
    iac = [iac_metadata(person) for person in iac_people()]
    [iac_diabetes] = {fields['Diabetic'] for fields in iac}
    iac_ages = np.array([float(fields['Age']) for fields in iac])
    iac_ages = iac_ages[iac_ages > CHILD_AGE]
    groups = [
        ['INAOE', 'Training and test', 'FLIR E60 or E6', 'Yes', *people(with_diabetes), captures['INAOE']],
        ['INAOE', 'Training', 'FLIR E60 or E6', 'No', *people(without_diabetes), len(without_diabetes)],
        ['IAC-TecMed', 'Test', 'Thermal Expert TE-Q1 Plus', iac_diabetes, len(iac), sum(fields['Sex'] == 'Woman' for fields in iac), f'{iac_ages.mean():.1f} ({iac_ages.std(ddof=1):.1f})', captures['IAC']],
        ['CINVESTAV', 'Test', 'Fluke Ti32', 'Yes and no', CINVESTAV_PEOPLE, none, none, captures['CINVESTAV']],
        ['STANDUP', 'Test', 'FLIR ONE Pro', 'Yes', len(standup_listing().risk.dropna()), *STANDUP_WOMEN_AND_AGE, len(standup_listing().risk.dropna())]]
    rows = [r'Dataset & Use & Camera & Diabetes & People & Women & Age, y & Thermograms \\', r'\midrule',
            *(' & '.join([*map(str, group[:4]), padded(group[4], 3), padded(group[5]) if str(group[5]).isdigit() else group[5], str(group[6]), padded(group[7], 3)]) + r' \\' for group in groups)]
    note = latex(
        f"Ages are means (SD), for IAC-TecMed of {len(iac_ages)} people, and a dash is a value not reported. STANDUP reports no SD. "
        f"CINVESTAV does not link thermograms to people, so its false-positive rates count one thermogram from each of {ALARM['cinvestav_sessions']} series.")
    return table('Datasets.', 'data', r'{\textwidth}{@{\extracolsep{\fill}}llllcccr@{}}', rows, [note, 'Abbreviation: SD, standard deviation.'])


def lesion_conditions():
    """What the law of lesions/simulation/law.py draws for each condition beside the sites of Figure 3: how wide its lesions
    at RISE are at the skin, beside the widths in published thermograms, how deep they lie, and the shares with a callus,
    a wound and a warm foot and of those that can reach RISE."""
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
                           percent(calluses), percent(wounds), percent(limits.get('whole_foot', dict(share=0))['share']), percent(reached)]) + r' \\'

    header = [r'Condition & \multicolumn{2}{c}{Width, cm} & Depth, mm & \multicolumn{4}{c}{Share of lesions, \%} \\', r'\cmidrule(lr){2-3}\cmidrule(l){5-8}',
              latex(rf' & Simulated & Published & & Callus & Wound & Warm foot & Reaching {RISE:g} °C \\'), r'\midrule']
    note = latex(
        f"Width is that of the temperature elevation at half its peak, for the middle 90% of simulated lesions of {RISE:g} °C and in one to four published thermograms \\cite{{renero2018,koerner2019,bougrine2022,hutting2020}}. "
        'Depth is to the top of the inflamed tissue. In a warm foot, the whole foot is elevated by at least half of the peak. '
        f'The last column is the share that can reach {RISE:g} °C at the perfusion limit. '
        'Depths, calluses, shares with a wound, Charcot widths and the sites of deep tissue injury and osteomyelitis are assumed.')
    return table('Conditions of the Simulated Lesions.', 'conditions', r'{\textwidth}{@{\extracolsep{\fill}}lccccccc@{}}', [*header, *(row(*named) for named in NAMES.items())], [note])


def procedure():
    whole_foot = {reading: ALARM['thresholds'][reading][f'{reading}_whole_c'] for reading in FEET}
    steps = [
        ('1', r"$f \leftarrow$ weighted mean of the pixels in each cell of the atlas"),
        ('2', r"$d \leftarrow f$ minus the foot's mean"),
        ('3', r"$p \leftarrow$ mean and SD of $d$ per cell of baseline feet"),
        ('4', r"\textbf{if} this foot alone is imaged:"),
        ('5', r"\quad $r \leftarrow 0$"),
        ('6', r"\quad $w \leftarrow$ elevation above the mean expected from its pattern"),
        ('7', r"\quad $t, t_w \leftarrow$ the one-foot thresholds"),
        ('8', r"\textbf{else}:"),
        ('9', r"\quad $r \leftarrow$ the contralateral foot's $d$, mirrored"),
        ('10', r"\quad $w \leftarrow$ the foot's mean minus the contralateral foot's"),
        ('11', r"\quad $t, t_w \leftarrow$ the two-foot thresholds"),
        ('12', r"$m \leftarrow M(d, p, r)$, standardized over baseline feet"),
        ('13', r"positive $\leftarrow$ $\max m \geq t$ \textbf{or} $w \geq t_w$"),
        ('14', r"marked site $\leftarrow$ the cell of $\max m$")]
    note = latex(
        'Here, baseline feet are other people\'s. In $r$, a cell of the toes holds the highest $d$ nearby. '
        'With one foot, $w = \\mathbf{1}^{\\top}\\Sigma^{-1}(f - \\mu)/\\mathbf{1}^{\\top}\\Sigma^{-1}\\mathbf{1}$ '
        f"over blocks of {BLOCK} $\\times$ {BLOCK} cells, where $\\mu$ and $\\Sigma$ are the mean and the covariance of baseline feet. "
        f"On INAOE, $t_w$ is {whole_foot['one_foot']:.1f} °C with one foot and {whole_foot['two_foot']:g} °C with both. Settings of the U-Net $M$ are in the supplement.")
    return table('Positive Result and Marked Site for One or Both Feet.', 'procedure', r'{@{}r@{\hspace{0.8em}}p{\dimexpr\textwidth-1.9em\relax}@{}}',
                 [f'{number} & {step} ' + r'\\' for number, step in steps],
                 [note, 'Abbreviation: SD, standard deviation.'], tabular='tabular', size=r'\small\renewcommand{\arraystretch}{1.05}')


def percent(value, digits=2):
    return padded(round(100 * value), digits).replace('-', MINUS)


def bound(value):
    """An interval's bound in points, with a decimal where none would round it to zero and hide which side of zero it lies on."""
    return f'{100 * value:.1f}'.replace('-', MINUS) if 0.0005 <= abs(value) < 0.005 else percent(value, 1)


def difference(lead):
    """The model's located percentage minus the detector's, in points, with its interval, the units digits under each other."""
    return f"{percent(lead['gap'])} [{bound(lead['low'])}, {bound(lead['high'])}]"


def by_dataset():
    """The model against the best rule on the pre-ulcerative lesions of RISE of every dataset, with the people alarmed, at thresholds set on the dataset
    itself and at INAOE's."""
    at_risk, rate = STANDUP[f'{RISE:g}'], dict(method_alarm=criteria.ALARM_RATE, best_alarm=criteria.ALARM_RATE)
    main, second = LOCATED['by_rise'][f'{RISE:g}'], CONDITIONS['second_simulation'][f'{RISE:g}']
    of_risk = {group: {reading: STANDUP['by_risk'][reading][group] for reading in FEET} for group in ('R0', 'R1', 'R2')}
    people = {group: STANDUP['alarm_rate'][group]['people'] for group in of_risk}
    own = [(r'\enspace INAOE', ALARM['people'], {reading: main[reading]['all'] | rate for reading in FEET}), (r'\quad Second simulation', ALARM['people'], {reading: second[reading] | rate for reading in FEET}),
           *((rf'\enspace {name}', PEOPLE[camera], CAMERAS[camera]['own_thresholds']) for camera, name in CAMERA_NAMES.items()),
           (r'\enspace STANDUP', at_risk['people'], at_risk['own_thresholds']), (r'\quad No neuropathy or ischemia', people['R0'], of_risk['R0']), (r'\quad Neuropathy alone', people['R1'], of_risk['R1']), (r'\quad High risk', people['R2'], of_risk['R2'])]
    of_inaoe = [*((rf'\enspace {name}', PEOPLE[camera], CAMERAS[camera]['inaoe_thresholds']) for camera, name in CAMERA_NAMES.items()), (r'\enspace STANDUP', at_risk['people'], at_risk['inaoe_thresholds'])]

    def row(name, people, leads):
        cells = [[percent(leads[reading][share]) for share in ('best_alarm', 'method_alarm', 'best', 'method')] + [difference(leads[reading])] for reading in FEET]
        return latex(' & '.join([name, padded(people, 3), *cells[0], *cells[1]])) + r' \\'

    rows = [r'Dataset & People & \multicolumn{5}{c}{One foot} & \multicolumn{5}{c}{Both feet} \\', r'\cmidrule(lr){3-7}\cmidrule(l){8-12}',
            ' & & ' + ' & '.join([r'\multicolumn{2}{c}{False positives, \%} & \multicolumn{2}{c}{LLR, \%} & Difference'] * 2) + r' \\', r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){8-9}\cmidrule(lr){10-11}',
            ' & ' + ' & Rule & Model & Rule & Model & ' * 2 + r' \\',
            r'\midrule', r'\multicolumn{12}{@{}l}{Thresholds set on the dataset} \\', *(row(*of) for of in own),
            r'\midrule', r'\multicolumn{12}{@{}l}{Thresholds carried over from INAOE} \\', *(row(*of) for of in of_inaoe)]
    note = latex(
        "The rule is the best unilateral or bilateral rule in each row. Differences are the model's LLR minus the rule's, in percentage points with 95% CIs. "
        'With INAOE\'s thresholds, one foot has no whole-foot criterion, whose expected mean depends on camera and room. '
        f"STANDUP's risk groups share the thresholds set on all its people. False-positive rates count IAC-TecMed's {CAMERAS['IAC']['captures']} thermograms and CINVESTAV's {CAMERAS['CINVESTAV']['people']} series, which its CIs resample.")
    return table(f'Localization of Simulated {RISE:g} °C Pre-Ulcerative Lesions Across Datasets.', 'datasets', r'{\textwidth}{@{\extracolsep{\fill}}lcccccl@{\hspace{6pt}}ccccl@{}}', rows, [note], size=r'\small\setlength{\tabcolsep}{1.5pt}')


CAMERA_NAMES, PEOPLE = dict(IAC='IAC-TecMed', CINVESTAV='CINVESTAV'), dict(IAC=CAMERAS['IAC']['people'], CINVESTAV=CINVESTAV_PEOPLE)


def detectors():
    def row(name, *detectors):
        """The detector among its settings that located the most lesions, which favors it."""
        lead = max((RIVALS['test']['one_foot'][detector] for detector in detectors), key=lambda lead: lead['best'])
        return latex(' & '.join([name, percent(lead['on_the_foot']['best']), percent(lead['best']), difference(lead)])) + r' \\'
    def block(name):
        return [r'\addlinespace', rf'\multicolumn{{4}}{{@{{}}l}}{{{name}}} \\']
    model = RIVALS['test']['one_foot']['best rule']
    free = [side for lead in RIVALS['test']['one_foot'].values() for side in lead['lesion_free_foot'].values()]
    rows = [r'Method & Sensitivity, \% & LLR, \% & Difference \\', r'\midrule',
            row('Best unilateral rule', 'best rule'),
            *block('Image analyses'),
            row(r'\enspace Angiosome estimator', 'angiosome_one_foot'),
            row(r'\enspace Center-surround filter', *(name for name in CENTER_SURROUND if name.endswith('one_foot'))),
            row(r'\enspace Whitened matched filter', 'whitened_one_foot'),
            *block('Trained on baseline feet alone'),
            row(r'\enspace PaDiM~\cite{defard2021}', 'padim'),
            row(r'\enspace PatchCore~\cite{roth2022}', 'patchcore'),
            row(r'\enspace Normative inpainting~\cite{zavrtanik2021}', 'inpainting'),
            row(r'\enspace Denoising autoencoder~\cite{kascenas2023}', 'denoising_one_foot'),
            *block('Trained on simulated lesions'),
            row(r'\enspace Linear model', 'linear_one_foot'),
            row(r'\enspace U-Net without mean and SD', 'no_people_one_foot'),
            rf"\enspace The model & {percent(model['on_the_foot']['method'])} & {percent(model['method'])} & Reference \\"]
    note = latex(
        f"Each lesion is a simulated pre-ulcerative lesion of {RISE:g} °C. Differences are the model's LLR minus the method's, in percentage points with 95% CIs. "
        f"All methods were positive in {percent(criteria.ALARM_RATE)}% of the {ALARM['people']} people and on {percent(min(free))}% to {percent(max(free))}% of baseline feet.")
    return table('Other Methods with One Foot.', 'detectors', r'{\textwidth}{@{\extracolsep{\fill}}lccl@{}}', rows, [note], size=r'\small\setlength{\tabcolsep}{1pt}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    for name, text in dict(table1=datasets(), table2=lesion_conditions(), table3=procedure(), table4=by_dataset(), table5=detectors()).items():
        (out / f'{name}.tex').write_text(text)
