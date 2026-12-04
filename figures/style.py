"""What the paper's figures share: the venue's width, the colors of the model and the rules, the names of the readings and conditions, panels
placed in mm, their names and color bars, the percent axes, and the files that are written."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

plt.style.use('figures/paper.mplstyle')

MM = 1 / 25.4
TEXT_MM, COLUMN_MM = 174, 84
INK, MODEL, RULE, GUIDE = 'black', '#c8442b', '#27567f', '#c9c9c9'      # text and outlines, the model, the rules, guide lines
SLATE = '#3f5468'                                                       # what is neither the model nor a rule
SPOT_COLOR, WHOLE_COLOR = '#1c7a74', '#b3762a'                          # the conditions that warm a spot and those that warm the whole foot
MODEL_LINE = dict(color=MODEL, marker='o', ls='-', lw=1.9, ms=4.4, zorder=4)
RULE_LINE = dict(color=RULE, marker='s', ls='--', lw=1.4, ms=4.2, mfc='white', mew=1.1, zorder=3)
FEET = dict(one_foot='One foot', two_foot='Both feet')      # the model's readings, in the order of every figure and table
NAMES = dict(pre_ulcer='Pre-ulcerative inflammation', deep_injury='Deep tissue injury', ulcer='Open ulcer', infection='Infection',
             osteomyelitis='Osteomyelitis', charcot='Charcot foot')      # the conditions, in the same way


def canvas(width_mm, height_mm):
    """A figure of a size in mm whose axes are placed by axes_at."""
    return plt.figure(figsize=(width_mm * MM, height_mm * MM), layout='none')


def axes_at(fig, left, top, width, height, frame=True):
    """Axes by their place in mm from the figure's top left corner."""
    width_mm, height_mm = fig.get_size_inches() / MM
    ax = fig.add_axes([left / width_mm, 1 - (top + height) / height_mm, width / width_mm, height / height_mm])
    if not frame:
        ax.set_axis_off()
    return ax


def text_at(fig, left, top, text, **style):
    """Text by the place in mm of its first line's baseline."""
    width_mm, height_mm = fig.get_size_inches() / MM
    return fig.text(left / width_mm, 1 - top / height_mm, text, **dict(va='baseline') | style)


def below(fig, middle, bottom, text):
    """Text centered under a panel that ends at a place in mm, every first line on one baseline."""
    for k, line in enumerate(text.split('\n')):
        text_at(fig, middle, bottom + 3.9 + 3.3 * k, line, ha='center')


def under(fig, name, start, end, top):
    """The name of what stands side by side from start to end, below a line at a place in mm."""
    width_mm, height_mm = fig.get_size_inches() / MM
    fig.add_artist(Line2D([start / width_mm, end / width_mm], [1 - top / height_mm] * 2, color=INK, lw=0.8))
    text_at(fig, (start + end) / 2, top + 3.5, name, ha='center')


def named(fig, left, top, letter, name):
    """A panel's letter and name."""
    return text_at(fig, left, top, f'({letter}) {name}', fontweight='bold')


def color_bar(fig, shown, left, top, height, ticks, unit, width=1.8, extend='both'):
    """A vertical color bar with its unit over it."""
    bar = fig.colorbar(shown, cax=axes_at(fig, left, top, width, height), extend=extend, extendfrac=0.05, ticks=ticks)
    bar.ax.set_yticklabels([f'{tick:g}'.replace('-', '\N{MINUS SIGN}') for tick in ticks])
    bar.ax.tick_params(length=2, pad=1.5)
    bar.ax.set_title(unit, fontsize=plt.rcParams['font.size'], pad=4)
    bar.outline.set_linewidth(0.5)
    return bar


def percent(*axes):
    """Label axes of fractions in percent, the unit in the axis label."""
    for axis in axes:
        axis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=''))


def band(ax, x, ends, color):
    """The 95% intervals of a curve."""
    ax.fill_between(x, *zip(*ends), color=color, alpha=0.16, lw=0, zorder=1)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for kind in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{kind}')
    plt.close(fig)
