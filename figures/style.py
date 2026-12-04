"""What the paper's figures share: the venue's width, the colors of the model and the rules, the mark of a paired difference,
the rows that compare the two, the percent axes and the heading over a group of panels."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

plt.style.use('figures/paper.mplstyle')

MM = 1 / 25.4
TEXT_MM = 174
MODEL, RULE, OTHER = '#1b1b1b', '#3b6ea8', '#b5b4b0'
ZERO, SEPARATOR, GUIDE_TEXT = '#808080', '#9a9a9a', '#404040'
FEET = dict(one_foot='One foot', two_foot='Both feet')      # the model's readings, in the order of every figure and table


def difference_marks(ax, center, position, low, high, vertical):
    """The paired difference as a filled diamond, so that a filled circle always means a model, with its 95 % interval
    drawn over it and caps wider than the marker."""
    xy = (position, center) if vertical else (center, position)
    ax.plot(*xy, 'D', color=MODEL, ms=3.0, zorder=2)
    error = [center - low, high - center]
    ax.errorbar(*xy, **{'yerr' if vertical else 'xerr': error}, fmt='none', ecolor=MODEL, lw=0.9, capsize=3.6, zorder=3)


def comparison_rows(sensitivity, difference, y, leads, rule_label):
    """One row per comparison at the heights y: the located sensitivity of the model and of its best rule on one axis, their paired
    difference on the axis beside it. Returns the two marks' handles."""
    values = {k: np.array([lead[k] for lead in leads]) for k in ('method', 'best', 'gap', 'low', 'high')}
    rule, = sensitivity.plot(values['best'], y, 's', color=RULE, mfc='white', ms=3.6, zorder=2, label=rule_label)
    model, = sensitivity.plot(values['method'], y, 'o', color=MODEL, ms=3.6, zorder=3, label='model')
    difference.axvline(0, color=ZERO, lw=0.8)
    difference_marks(difference, values['gap'], y, values['low'], values['high'], vertical=False)
    difference.spines['left'].set_visible(False)    # the zero line is the panel's vertical
    difference.tick_params(axis='y', length=0)
    percent(sensitivity.xaxis, difference.xaxis)
    return rule, model


def percent(*axes):
    """Label axes of fractions in percent, the unit in the axis label."""
    for axis in axes:
        axis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=''))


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
