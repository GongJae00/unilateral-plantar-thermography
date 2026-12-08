"""Figure 4: what the model and the best rule find of the six conditions at every peak rise, with one foot and with both, at the rule's alarm rate: the
lesions located, and the feet with a lesion that they alarm on anywhere. Every value is read from results/conditions.json.

    uv run python -m figures.article.conditions [--out <dir>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from comparison.criteria import RESULTS as ALARM
from comparison.performance.conditions import RESULTS
from figures.style import NAMES, READS, SIDES, TEXT_MM, axes_at, canvas, key_row, letter_at, percent, save, text_at
from lesions.planting.build import RISES

MEASURES = dict(by_condition='LLR (%)', on_the_foot='Sensitivity (%)')
LEFT_MM, PITCH_MM, PANEL_MM, TOPS_MM = 12.5, 27.1, (26, 24.5), (10, 40.5)


def conditions(out):
    record, lesion_free = json.loads(RESULTS.read_text()), json.loads(ALARM.read_text())['lesion_free_foot_alarm']
    width, height = PANEL_MM
    fig, panels = canvas(TEXT_MM, TOPS_MM[1] + height + 7.8), {}
    for column, (condition, name) in enumerate(NAMES.items()):
        text_at(fig, LEFT_MM + column * PITCH_MM + width / 2, TOPS_MM[0] - 1.6, name, ha='center')
        for top, (measure, label) in zip(TOPS_MM, MEASURES.items()):
            ax = panels[measure, condition] = axes_at(fig, LEFT_MM + column * PITCH_MM, top, width, height)
            for side, look in SIDES.items():
                for reading, style in READS.items():
                    ax.plot(RISES, [record[measure][condition][f'{rise:g}'][reading][side] for rise in RISES], clip_on=False, zorder=3, **look | style)
            ax.set(xlim=(0.7, 4.3), ylim=(-0.03, 1.03), xticks=[1, 2, 3, 4], yticks=np.linspace(0, 1, 6))
            percent(ax.yaxis)
            if measure == 'on_the_foot':
                ax.axhline(lesion_free['one_foot'], color='#8c8c8c', lw=0.8, ls=(0, (1, 1.5)), zorder=0)
            else:
                ax.set_xticklabels([])
            if column:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(label)
    key_row(panels['by_condition', 'pre_ulcer'])
    text_at(fig, LEFT_MM + (5 * PITCH_MM + width) / 2, TOPS_MM[1] + height + 7, 'Peak temperature elevation (°C)', ha='center')
    for top, letter in zip(TOPS_MM, 'ab'):
        letter_at(fig, 0, top - 1.6, letter)
    save(fig, out, 'fig4_conditions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('figures'))
    conditions(parser.parse_args().out)
