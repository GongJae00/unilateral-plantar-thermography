"""Figures of the final comparison, drawn from results/alarm.json, which comparison.criteria
writes, so every number is the one the criteria report.

  located_catch.png  INAOE: lesions the one-foot alarm network finds and locates beside the best one-foot rule, by peak
                     rise and by region (labels in English; the four below are the talk's, in Korean)
  catch_curve.png    INAOE: the share of lesions caught against the lesion's peak rise, every rule and the final alarm
                     at the rule's alarm share
  catch_by_zone.png  INAOE +2 degC: catch per anatomical zone, the strongest rule of each zone beside the final alarm,
                     with the patient-resampled 95 % interval of the difference
  toe_budget.png     INAOE +2 degC catch at the toes and on the body, and the carried-over lesion-free alarm on IAC,
                     against the toe output's share of the alarm budget
  other_cameras.png  the lesion-free alarm on IAC and malh12 at INAOE's thresholds: matched rule, two-foot and one-foot alarm

    PYTHONPATH=. uv run python -m figures.alarm_figures
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use('Agg')

OUT = Path('figures')
RESULT = json.loads(Path('results/alarm.json').read_text())

plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 14})
NAMES = {'literal': '2.2 °C 규칙', 'matched': '2.2 °C 규칙 (경보 비율 맞춤)', 'offset': '2.2 °C 규칙 (발 평균 차 제거)',
         'tolerant': '모든 칸 비교 규칙', 'anatomic': '2.2 °C 규칙 (해부학 위치)', 'anatomic_literal': '2.2 °C 규칙 (해부학 위치, 2.2 °C)',
         'final': '경보 네트워크'}
ZONES_KO = {'hallux': '엄지발가락', 'toes2_5': '제2–5\n발가락', 'MTH1': '제1\n중족골두', 'MTH2': '제2\n중족골두', 'MTH3_4': '제3–4\n중족골두',
            'MTH5': '제5\n중족골두', 'midfoot_central': '중족부\n중앙', 'midfoot_lateral': '중족부\n외측', 'heel': '발뒤꿈치'}


RULE, ALARM, FAINT = '0.55', '#b5371f', '0.8'     # the rule in grey, the alarm in one accent colour


def frame(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='0.9', lw=0.8)
    ax.set_axisbelow(True)


def catch_curve():
    rows = [r for r in RESULT['catch_by_amplitude'] if r['dataset'] == 'INAOE']
    amplitudes = np.array([r['amplitude'] for r in rows])
    catch = {d: np.array([r['catch'][d] for r in rows]) for d in NAMES}
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for d in NAMES:
        if d not in ('final', 'tolerant', 'literal'):
            ax.plot(amplitudes, catch[d], '-', lw=1, color=FAINT)
    ax.plot(amplitudes, catch['literal'], 'o-', lw=2, color=RULE)
    ax.plot(amplitudes, catch['tolerant'], 's-', lw=2, color='0.25')
    ax.plot(amplitudes, catch['final'], 'o-', lw=3.5, color=ALARM)
    ax.text(4.05, catch['final'][-1], NAMES['final'], color=ALARM, va='center', fontweight='bold')
    ax.text(4.05, catch['tolerant'][-1] - 0.03, '최선의 규칙\n(모든 칸 비교)', color='0.25', va='center', fontsize=12)
    ax.text(4.05, catch['literal'][-1] - 0.02, '2.2 °C 규칙', color=RULE, va='center', fontsize=12)
    ax.text(4.05, 0.51, '2.2 °C 규칙의 다른 변형', color='0.65', va='center', fontsize=11)
    ax.set_xlim(0.9, 5.0)
    ax.set_xticks(amplitudes)
    ax.set_xlabel('병변의 최고 온도 상승 (°C)')
    ax.set_ylabel('검출률')
    ax.set_ylim(0, 1)
    frame(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'catch_curve.png', dpi=200)
    plt.close(fig)


def catch_by_zone():
    result = RESULT['in_source']['C3']
    zones = list(ZONES_KO)
    best = [result[z]['best'] for z in zones]
    final = [result[z]['method'] for z in zones]
    x = np.arange(len(zones))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - 0.2, best, 0.38, color=RULE, label='최선의 규칙')
    ax.bar(x + 0.2, final, 0.38, color=ALARM, label=NAMES['final'])
    for i, z in enumerate(zones):
        r = result[z]
        ax.text(x[i] + 0.2, final[i] + 0.02, f"{final[i]:.2f}", ha='center', fontsize=12, color=ALARM, fontweight='bold')
        ax.text(x[i] - 0.2, best[i] + 0.02, f"{best[i]:.2f}", ha='center', fontsize=12, color='0.35')
    ax.axvline(1.5, color='0.6', lw=0.8, ls=':')
    ax.text(0.5, 0.93, '발가락', ha='center', fontsize=13, color='0.35')
    ax.text(5.0, 0.93, '발바닥', ha='center', fontsize=13, color='0.35')
    ax.set_xticks(x, [ZONES_KO[z] for z in zones], fontsize=12)
    ax.set_ylabel(f"+{RESULT['amplitude']:g} °C 병변 검출률")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=12, loc='upper right', frameon=False)
    frame(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'catch_by_zone.png', dpi=200)
    plt.close(fig)


def toe_budget():
    budget = RESULT['toe_budget']
    x = np.array(budget['toe_share']) / RESULT['alarm_share']
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(x, budget['body_catch'], 'o-', lw=2.5, color=ALARM, label='나머지 발바닥 병변 검출률')
    ax.plot(x, budget['toe_catch'], 's-', lw=2.5, color='0.25', label='발가락 병변 검출률')
    ax.plot(x, budget['iac_alarm'], '^--', lw=1.5, color=RULE, label='다른 카메라(IAC-TecMed)의 경보 비율')
    ax.axvline(RESULT['toe_share']['final'] / RESULT['alarm_share'], color='0.6', lw=0.8, ls=':')
    ax.set_xlabel('경보 비율 가운데 발가락 배정이 차지하는 비중')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=11, loc='upper left', frameon=False)
    frame(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'toe_budget.png', dpi=200)
    plt.close(fig)


def other_cameras():
    """The lesion-free alarm on the other cameras at INAOE's thresholds, on the consensus outline: the matched six-site
    rule, the two-foot alarm and the one-foot alarm, against the share they were set to on INAOE."""
    sites = {'IAC consensus': 'IAC-TecMed\n건강한 지원자 19명', 'malh12 consensus': 'malh12\n진단 미공개 촬영분 31회'}
    series = [('2.2 °C 규칙 (경보 비율 맞춤)', RULE, lambda s: RESULT['C5']['sites'][s]['alarm']['matched']),
              ('경보 네트워크', ALARM, lambda s: RESULT['C5']['sites'][s]['alarm']['final']),
              ('한쪽 발 경보 네트워크', '#e3a08f', lambda s: RESULT['C6']['alarm'][s]['alarm'])]
    x = np.arange(len(sites))
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for j, (label, color, value) in enumerate(series):
        heights = [value(s) for s in sites]
        ax.bar(x + (j - 1) * 0.26, heights, 0.24, color=color, label=label)
        for xi, h in zip(x, heights):
            ax.text(xi + (j - 1) * 0.26, h + 0.012, f'{h:.2f}', ha='center', fontsize=12)
    ax.axhline(RESULT['alarm_share'], color='0.4', lw=1, ls='--')
    ax.text(0.5, RESULT['alarm_share'] + 0.012, 'INAOE에서 맞춘 경보 비율 0.32', ha='center', fontsize=11, color='0.4')
    ax.set_xticks(x, sites.values())
    ax.set_ylabel('병변을 넣지 않은 영상에서 경보가 난 비율')
    ax.set_ylim(0, 0.62)
    ax.legend(fontsize=11, loc='upper left', frameon=False)
    frame(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'other_cameras.png', dpi=200)
    plt.close(fig)


def located_catch():
    """The README's figure, in English: lesions the one-foot alarm network finds and locates (its peak within 2 cm of
    the lesion's centre) beside the best one-foot rule, by the lesion's peak rise and, at +2 degC, by region."""
    focal = RESULT['C6']['credits']['focal']
    rises = sorted(focal, key=float)
    by_rise = {k: np.array([focal[r]['gap']['located']['all'][k] for r in rises]) for k in ('method', 'best')}
    regions = {'toes': 'Toes', 'heads': 'Metatarsal\nheads', 'midfoot': 'Midfoot', 'heel': 'Heel'}
    by_region = {k: np.array([focal[f"{RESULT['amplitude']:g}"]['gap']['located'][g][k] for g in regions]) for k in ('method', 'best')}

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 13}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
        x = np.array([float(r) for r in rises])
        left.plot(x, by_rise['best'], 'o-', lw=2, color=RULE)
        left.plot(x, by_rise['method'], 'o-', lw=3.5, color=ALARM)
        left.text(2.55, 0.86, 'One-foot alarm network', color=ALARM, fontweight='bold', ha='right')
        left.text(4.05, 0.34, 'Best one-foot rule', color='0.35', ha='right')
        left.set_xticks(x)
        left.set_xlabel('Peak rise of the lesion (°C)')
        left.set_title('Lesions found and located', loc='left', fontsize=13)
        left.set_ylim(0, 1)

        at = np.arange(len(regions))
        right.bar(at - 0.2, by_region['best'], 0.38, color=RULE)
        right.bar(at + 0.2, by_region['method'], 0.38, color=ALARM)
        for a, best, method in zip(at, by_region['best'], by_region['method']):
            right.text(a - 0.2, best + 0.015, f'{best:.2f}', ha='center', color='0.35', fontsize=12)
            right.text(a + 0.2, method + 0.015, f'{method:.2f}', ha='center', color=ALARM, fontsize=12, fontweight='bold')
        right.set_xticks(at, regions.values())
        right.set_title(f"Lesions of +{RESULT['amplitude']:g} °C, by region", loc='left', fontsize=13)
        right.set_ylim(0, 1)
        for ax in (left, right):
            frame(ax)
        fig.tight_layout()
        fig.savefig(OUT / 'located_catch.png', dpi=200)
        plt.close(fig)


if __name__ == '__main__':
    for make in [located_catch, catch_curve, catch_by_zone, toe_budget, other_cameras]:
        make()
        print('saved', make.__name__)
