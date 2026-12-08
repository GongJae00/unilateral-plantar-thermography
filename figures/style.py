"""What the paper's figures share: the venue's width, the look of the model's and the rules' lines, the names of the readings and conditions,
panels placed in mm, their letters and color bars, the percent axes, and the files that are written. Temperatures are drawn in THERMAL, and
what a detector computes from them in COMPUTED."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

plt.style.use('figures/paper.mplstyle')

MM = 1 / 25.4
TEXT_MM, COLUMN_MM = 174, 84
MODEL = '#b2182b'
THERMAL, COMPUTED = 'inferno', 'gray'
SIDES = dict(method=dict(color=MODEL, marker='o'), best=dict(color='black', marker='s'))      # the model and the best rule
READS = dict(one_foot=dict(ls='-'), two_foot=dict(ls=(0, (4, 2)), mfc='white'))               # how each reads
FEET = dict(one_foot='One foot', two_foot='Both feet')      # the model's readings, in the order of every figure and table
LABELS = {('method', 'one_foot'): 'Model, one foot', ('method', 'two_foot'): 'Model, both feet',
          ('best', 'one_foot'): 'Best unilateral rule', ('best', 'two_foot'): 'Best bilateral rule'}
MARKS = {LABELS[side, reading]: SIDES[side] | style for side in SIDES for reading, style in READS.items()}      # the key of both
NAMES = dict(pre_ulcer='Pre-ulcerative', deep_injury='Deep tissue injury', ulcer='Open ulcer', infection='Infection',
             osteomyelitis='Osteomyelitis', charcot='Charcot foot')      # the conditions, in the same way


def canvas(width_mm, height_mm):
    """A figure of a size in mm whose axes are placed by axes_at."""
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def axes_at(fig, left, top, width, height):
    """Axes by their place in mm from the figure's top left corner."""
    width_mm, height_mm = fig.get_size_inches() / MM
    return fig.add_axes([left / width_mm, 1 - (top + height) / height_mm, width / width_mm, height / height_mm])


def tile_at(fig, left, top, width, height):
    """Axes for an image, a plain black rectangle without a frame."""
    ax = axes_at(fig, left, top, width, height)
    ax.set(xticks=[], yticks=[], facecolor='black')
    ax.spines[:].set_visible(False)
    return ax


def text_at(fig, left, top, text, **style):
    """Text by the place in mm of its first line's baseline."""
    width_mm, height_mm = fig.get_size_inches() / MM
    return fig.text(left / width_mm, 1 - top / height_mm, text, **dict(va='baseline') | style)


def letter_at(fig, left, top, letter):
    return text_at(fig, left, top, f'({letter})')


def color_bar(fig, shown, left, top, height, ticks, label, apart=4.3):
    """A vertical color bar with what it shows beside it, its middle apart times the bar's width from the bar."""
    bar = fig.colorbar(shown, cax=axes_at(fig, left, top, 1.6, height), ticks=ticks)
    bar.ax.set_yticklabels([f'{tick:g}'.replace('-', '\N{MINUS SIGN}') for tick in ticks])
    bar.ax.tick_params(length=1.6, pad=1.5, direction='out')
    bar.set_label(label)
    bar.ax.yaxis.set_label_coords(apart, 0.5)
    bar.outline.set_linewidth(0.4)
    return bar


def key(ax, entries, **place):
    """A legend of {name: the style of its mark}, beside what it names and without its intervals."""
    ax.legend([ax.plot([], [], **style)[0] for style in entries.values()], entries, **place)


def key_row(ax):
    """The key of the model and the best rule with one foot and with both, in one row over the whole figure."""
    key(ax, MARKS, loc='center', bbox_to_anchor=(0.5, 1 - 1.8 / ax.figure.get_figheight() * MM), bbox_transform=ax.figure.transFigure, ncols=4, columnspacing=2.5, borderaxespad=0)


def percent(*axes):
    """Label axes of fractions in percent, the unit in the axis label."""
    for axis in axes:
        axis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=''))


def with_ends(ax, x, values, ends, **style):
    """A line of shares with their 95% intervals."""
    values, ends = np.asarray(values), np.transpose(ends)
    return ax.errorbar(x, values, yerr=[values - ends[0], ends[1] - values], elinewidth=0.6, capthick=0.6, **style)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for kind in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{kind}')
    plt.close(fig)
