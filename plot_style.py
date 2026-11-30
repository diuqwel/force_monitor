"""Shared outside legends for interactive views, clipboard images and exports."""


def outside_legend(ax, fontsize=8):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    return ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1),
                     borderaxespad=0, frameon=False, fontsize=fontsize)


def layout_figure(fig):
    # Include legends when reserving room, including the gaps between multiple plots.
    fig.tight_layout(rect=(0, 0, 1, .94), pad=1.2, w_pad=2, h_pad=2)


def focus_axes(ax):
    # A focused calibration plot still needs space for its own outside legend.
    ax.set_position([.12, .15, .57, .69])
