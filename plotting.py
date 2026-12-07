"""Shared figure style and output paths."""

from pathlib import Path

import matplotlib.pyplot as plt

plt.switch_backend("Agg")

FIG = Path(__file__).parent / "figures"
RES = Path(__file__).parent / "results"

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, MUTED = "#0b0b0b", "#52514e"
CRIT_COLOR = {"tight": C[0], "peak": C[1], "end": C[2], "slip": C[3], "length": C[4]}
SEX_COLOR = {1: C[0], 2: C[1]}
SEX_NAME = {1: "boys", 2: "girls"}

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)
