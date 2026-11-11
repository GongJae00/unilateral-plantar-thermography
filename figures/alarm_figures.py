"""Figures of the final comparison (the talk's, in Korean), drawn from results/alarm.json, which comparison.criteria
writes, so every number is the one the criteria report (lab/final_figures.py drew them from the same computation).

  catch_curve.png    INAOE: the share of lesions caught against the lesion's peak rise, every rule and the final alarm
                     at the rule's alarm share
  catch_by_zone.png  INAOE +2 degC: catch per anatomical zone, the strongest rule of each zone beside the final alarm,
                     with the patient-resampled 95 % interval of the difference
  toe_budget.png     INAOE +2 degC catch at the toes and on the body, and the carried-over lesion-free alarm on IAC,
                     against the toe output's share of the alarm budget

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
NAMES = {'literal': '6점 규칙 2.2 °C', 'matched': '6점 규칙 (경보 빈도 맞춤)', 'offset': '6점 규칙 (발 평균 차 제거)',
         'tolerant': '전체 픽셀 규칙 (어긋남 허용)', 'anatomic': '6점 규칙 (해부학 위치)', 'anatomic_literal': '6점 규칙 (해부학 위치, 2.2 °C)',
         'final': '제안 방법'}
ZONES_KO = {'hallux': '엄지', 'toes2_5': '2~5 발가락', 'MTH1': '1번 머리', 'MTH2': '2번 머리', 'MTH3_4': '3~4번 머리',
            'MTH5': '5번 머리', 'midfoot_central': '발 중간', 'midfoot_lateral': '발 중간 바깥', 'heel': '뒤꿈치'}


def catch_curve():
    rows = [r for r in RESULT['catch_by_amplitude'] if r['dataset'] == 'INAOE']
    amplitudes = [r['amplitude'] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for d in NAMES:
        ax.plot(amplitudes, [r['catch'][d] for r in rows], 'o-', lw=3 if d == 'final' else 1.5, color='k' if d == 'final' else None, label=NAMES[d])
    ax.set_xlabel('병변 중심의 온도 상승 (°C)')
    ax.set_ylabel('찾아낸 병변 비율')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=11, loc='upper left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'catch_curve.png', dpi=150)
    plt.close(fig)


def catch_by_zone():
    result = RESULT['in_source']['C3']
    zones = list(ZONES_KO)
    best = [result[z]['best'] for z in zones]
    final = [result[z]['method'] for z in zones]
    x = np.arange(len(zones))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - 0.2, best, 0.4, color='0.6', label='가장 강한 규칙 (부위마다 가장 잘 찾은 것)')
    ax.bar(x + 0.2, final, 0.4, color='k', label=NAMES['final'])
    for i, z in enumerate(zones):
        r = result[z]
        ax.text(x[i], max(best[i], final[i]) + 0.03, f"{r['gap']:+.2f}\n[{r['low']:+.2f}, {r['high']:+.2f}]", ha='center', fontsize=10)
    ax.set_xticks(x, [ZONES_KO[z] for z in zones], fontsize=12)
    ax.set_ylabel(f"+{RESULT['amplitude']:g} °C 병변을 찾아낸 비율")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=12, loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT / 'catch_by_zone.png', dpi=150)
    plt.close(fig)


def toe_budget():
    budget = RESULT['toe_budget']
    x = np.array(budget['toe_share']) / RESULT['alarm_share']
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.plot(x, budget['body_catch'], 'o-', color='k', label='발바닥 몸통 병변을 찾은 비율')
    ax.plot(x, budget['toe_catch'], 's-', color='0.45', label='발가락 병변을 찾은 비율')
    ax.plot(x, budget['iac_alarm'], '^--', color='0.45', label='IAC 병변 표시 없는 촬영의 경보 비율')
    ax.axvline(RESULT['toe_share'] / RESULT['alarm_share'], color='0.7', lw=1)
    ax.set_xlabel('경보 예산 중 발가락 출력에 준 몫')
    ax.set_ylim(0, 1)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'toe_budget.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    for make in [catch_curve, catch_by_zone, toe_budget]:
        make()
        print('saved', make.__name__)
