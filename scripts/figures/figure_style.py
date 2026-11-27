"""Common style for the reaction sensitivity figures (v1.0.0)."""

from matplotlib import pyplot as plt

INK="#252b2c"

def figure_style():
    plt.rcParams.update({"font.family":"Arial", "font.size":9, "pdf.fonttype":42, "svg.fonttype":"none",
                         "mathtext.fontset":"custom", "mathtext.rm":"Arial", "mathtext.it":"Arial:italic",
                         "mathtext.bf":"Arial:bold", "axes.linewidth":.65, "text.color":INK,
                         "axes.labelcolor":INK, "xtick.color":INK, "ytick.color":INK})
 
def save(fig, axes, name, destination):
    fig.canvas.draw()
    for ax in axes:
        rect=ax.get_window_extent()
        assert abs(rect.width-rect.height) < .2
    fig.savefig(destination/f"{name}.pdf", facecolor="white")
    fig.savefig(destination/f"{name}.png", dpi=600, facecolor="white")
    fig.savefig(destination/f"{name}.svg", facecolor="white")
    plt.close(fig)
