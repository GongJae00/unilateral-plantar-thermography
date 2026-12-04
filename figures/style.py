"""What the paper's figures share: the venue's width, the colors of the model and the rules, the line of the other reading, the names of the
readings and conditions, the mark of a paired difference, the panels and rows that compare the model with its best rule, the percent axes,
and panels and headings placed in mm."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

plt.style.use('figures/paper.mplstyle')

MM = 1 / 25.4
TEXT_MM = 174
MODEL, RULE, OTHER = '#1b1b1b', '#3b6ea8', '#b5b4b0'
ZERO, GUIDE_TEXT = '#808080', '#404040'
OTHER_READING = dict(ls=':', lw=1.1, zorder=2)     # a line of the reading that its panel is not about, in the color of its detector
FEET = dict(one_foot='One foot', two_foot='Both feet')      # the model's readings, in the order of every figure and table
NAMES = dict(pre_ulcer='Pre-ulcerative inflammation', deep_injury='Deep tissue injury', ulcer='Open ulcer', infection='Infection',
             osteomyelitis='Osteomyelitis', charcot='Charcot foot')      # the conditions, in the same way
MODEL_MARK, RULE_MARK = dict(marker='o', ls='none', color=MODEL, ms=3.6, zorder=3), dict(marker='s', ls='none', color=RULE, mfc='white', ms=3.6, zorder=2)      # a row's values
UNDER_KEY = 0.72         # where a guide ends under a panel's key
COMPARISON_MM = 91      # the height of a figure of two comparisons and the rows beside them


def difference_marks(ax, center, position, low, high, vertical):
    """The paired difference as a filled diamond, so that a filled circle always means a model, with its 95 % interval
    drawn over it and caps wider than the marker."""
    xy = (position, center) if vertical else (center, position)
    ax.plot(*xy, 'D', color=MODEL, ms=3.0, zorder=2)
    error = [center - low, high - center]
    ax.errorbar(*xy, **{'yerr' if vertical else 'xerr': error}, fmt='none', ecolor=MODEL, lw=0.9, capsize=3.6, zorder=3)


def curves(leads):
    """{quantity: its values over comparisons}."""
    return {k: np.array([lead[k] for lead in leads]) for k in ('method', 'best', 'gap', 'low', 'high')}


def difference_range(leads):
    """The limits of a difference axis that hold every interval, at whole tenths and with zero inside."""
    low, high = min(lead['low'] for lead in leads), max(lead['high'] for lead in leads)
    return min(np.floor(10 * low) / 10, -0.1), np.ceil(10 * high) / 10


def three_panels():
    """A figure with two comparisons over their differences and, beside them, rows over the whole height: (figure, the two pairs of axes, the
    rows' axes)."""
    fig = plt.figure(figsize=(TEXT_MM * MM, COMPARISON_MM * MM))
    grid = fig.add_gridspec(2, 5, height_ratios=[2.1, 1], width_ratios=[1.12, 0.88, 0.03, 1.05, 0.7])     # the third column keeps the rows' names away from the second panel
    return fig, [[fig.add_subplot(grid[row, column]) for row in range(2)] for column in range(2)], [fig.add_subplot(grid[:, column]) for column in (3, 4)]


def comparison_panels(axes, x, leads, gaps, title, xlabel, tick_labels, differences, others=()):
    """One comparison per x in two axes: above, the located sensitivity of the model and of the best rule (the point estimate's rule at each x,
    dashed) over others, (values, style) of further lines; below, a paired difference of gaps with its 95 % interval. Returns the lines of
    the best rule, the model and the others."""
    (sensitivity, difference), lead, gap = axes, curves(leads), curves(gaps)
    further = [sensitivity.plot(x, values, **style)[0] for values, style in others]
    rule, = sensitivity.plot(x, lead['best'], '--s', color=RULE, mfc='white', ms=3.2, lw=1.0, zorder=3)
    model, = sensitivity.plot(x, lead['method'], '-o', color=MODEL, ms=3.2, lw=1.2, zorder=4)
    sensitivity.set(ylim=(0, 1), xticks=x)
    sensitivity.set_title(title, loc='left', fontweight='bold')
    sensitivity.tick_params(labelbottom=False)

    difference.axhline(0, color=ZERO, lw=0.8, zorder=1)
    difference_marks(difference, gap['gap'], x, gap['low'], gap['high'], vertical=True)
    difference.set(ylim=differences, xlabel=xlabel)
    difference.set_xticks(x, tick_labels)
    percent(sensitivity.yaxis, difference.yaxis)
    return rule, model, *further


def guide(axes, at, text, top=1):
    """A line through both axes at the comparison the paper states, in the upper one to a share of its height, named beside it at the foot of
    the lower one, under the zero line."""
    for ax, end in zip(axes, (top, 1)):
        ax.axvline(at, ymax=end, color=OTHER, lw=0.6, zorder=0)
    at_end = at > np.mean(axes[1].get_xlim())
    axes[1].annotate(text, (at, axes[1].get_ylim()[0]), xytext=(-3 if at_end else 3, 1.5), textcoords='offset points', color=GUIDE_TEXT,
                     fontsize=plt.rcParams['legend.fontsize'], ha='right' if at_end else 'left', va='bottom')


def key(ax, handles, labels):
    """The key of a panel's lines in its empty corner over the rising curves."""
    ax.legend(handles, labels, loc='upper left', handlelength=1.8, handletextpad=0.5, labelspacing=0.3, borderpad=0.1, borderaxespad=0.5)


def line_name(ax, x, y, name, color, offset=(0, 4), ha='center', va='bottom'):
    """A line's name beside one of its points, in its color."""
    ax.annotate(name, (x, y), xytext=offset, textcoords='offset points', ha=ha, va=va, color=color, fontsize=plt.rcParams['legend.fontsize'])


def difference_rows(ax, y, gaps):
    """One paired difference with its 95 % interval per row, beside the rows' values."""
    gap = curves(gaps)
    ax.axvline(0, color=ZERO, lw=0.8)
    difference_marks(ax, gap['gap'], y, gap['low'], gap['high'], vertical=False)
    ax.spines['left'].set_visible(False)    # the zero line is the panel's vertical
    ax.tick_params(axis='y', length=0)


def percent(*axes):
    """Label axes of fractions in percent, the unit in the axis label."""
    for axis in axes:
        axis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=''))


def axes_at(fig, left, top, width, height):
    """Axes by their place in mm from the figure's top left corner."""
    width_mm, height_mm = fig.get_size_inches() / MM
    return fig.add_axes([left / width_mm, 1 - (top + height) / height_mm, width / width_mm, height / height_mm])


def group_heading(fig, first, second, heading, above_mm):
    """A bold heading over two panels, centered on their drawn boxes with a rule under it, above_mm over their tops."""
    height_mm = fig.get_figheight() / MM
    first.apply_aspect(), second.apply_aspect()    # the drawn image's box, not the grid cell's
    left, right = first.get_position().x0, second.get_position().x1
    y = first.get_position().y1 + above_mm / height_mm
    fig.add_artist(plt.Line2D([left, right], [y - 0.8 / height_mm] * 2, color=MODEL, lw=0.6, transform=fig.transFigure))
    fig.text((left + right) / 2, y, heading, ha='center', va='bottom', fontweight='bold')


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=300)
    plt.close(fig)
