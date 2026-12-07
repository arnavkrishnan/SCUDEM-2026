"""How should a socket be built for a growing child?

Design variables (all decided on the day of fitting):
  * plies: the socket is built this many sock plies (1 mm of radius each) oversize and the
    child starts with that many socks, removing one whenever that improves the fit;
    each removal also frees depth from a removable distal pad (5 mm per step, at most
    8 mm in total, following the prosthetists in Ghidini et al. 2025);
  * lead: the prosthetic forearm is built this much longer than the intact one, so the
    child grows into it (it must stay within the mismatch tolerance on day one);
  * telescoping: an adjustable-length forearm, modelled as removing the length criterion.

Children: the 93 Berkeley growth curves, fitted at ages 4-14, with the clinic-calibrated
tolerances (forecast.base). Output: mean service life per design, and the number of
sockets a child needs from 4 to 16 when each is replaced as it is outgrown.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from forecast import params, static_life
from growth import socket
from growthfit import fit_all, to_pb, truth_curve
from plotting import C, plt

HERE = Path(__file__).parent

FIG, RES = HERE / "figures", HERE / "results"
PAD = 0.008
FIT_AGES = np.arange(4, 14.01, 1.0)
PLIES = range(0, 5)
LEADS = np.array([0, 0.3, 0.6, 0.9, 1.2]) / 100  # must stay inside the 1.4 cm tolerance


def children():
    data, fits = fit_all()
    return [params(s, truth_curve(a, h), to_pb(fits[c][1])[4]) for c, (s, a, h) in data.items()]


def life(P, t_f, plies, lead, telescoping=False):
    if telescoping:
        P = replace(P, mismatch_tol=np.inf)
    return static_life(socket(t_f, P), P, t_f, plies=plies, lead=lead, horizon=8.0, depth_cap=PAD)


def sockets_needed(P, design, t0=4.0, t1=16.0):
    """Sockets from t0 to t1 when each is replaced (at a 3-monthly check) as it is outgrown."""
    t, n = t0, 1
    while True:
        L = max(np.floor(life(P, t, *design) / 0.25) * 0.25, 0.25)
        t += L
        if t >= t1:
            return n
        n += 1


def main():
    kids = children()
    mean = np.zeros((len(PLIES), LEADS.size))
    for i, k in enumerate(PLIES):
        for j, ld in enumerate(LEADS):
            mean[i, j] = np.mean([life(P, tf, k, ld) for P in kids for tf in FIT_AGES])
    tele = [np.mean([life(P, tf, k, 0.0, True) for P in kids for tf in FIT_AGES]) for k in PLIES]

    designs = {
        "snug, no lead (advanced model)": (0, 0.0, False),
        "2 plies (clinic practice)": (2, 0.0, False),
        "2 plies + 1.2 cm lead": (2, 0.012, False),
        "4 plies + 1.2 cm lead": (4, 0.012, False),
        "4 plies + telescoping forearm": (4, 0.0, True),
    }
    counts = {name: np.array([sockets_needed(P, d) for P in kids]) for name, d in designs.items()}

    lines = ["plies,lead_cm,mean_life_months"]
    for i, k in enumerate(PLIES):
        for j, ld in enumerate(LEADS):
            lines.append(f"{k},{100 * ld:.2f},{12 * mean[i, j]:.2f}")
        lines.append(f"{k},telescoping,{12 * tele[i]:.2f}")
    lines.append("")
    lines.append("design,sockets_age_4_to_16_mean,min,max")
    for name, c in counts.items():
        lines.append(f"{name},{c.mean():.2f},{c.min()},{c.max()}")
        print(f"{name:34s} {c.mean():5.1f} sockets from 4 to 16 (range {c.min()}-{c.max()})")
    (RES / "design.csv").write_text("\n".join(lines) + "\n")
    print("mean life [months], rows plies 0-4, columns lead", 100 * LEADS, "cm, then telescoping")
    print(np.round(np.column_stack([12 * mean, 12 * np.array(tele)]), 1))

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for j, (ld, col) in enumerate(zip(LEADS, C)):
        ax[0].plot(list(PLIES), 12 * mean[:, j], "o-", color=col, label=f"lead {100 * ld:.2g} cm")
    ax[0].plot(
        list(PLIES), 12 * np.array(tele), "s--", color="#52514e", label="telescoping forearm"
    )
    ax[0].set(
        xlabel="Sock plies built in (1 mm each)",
        ylabel="Mean service life [months]",
        xticks=list(PLIES),
        title="Design for growth (93 real growth curves, fitted at 4-14)",
    )
    ax[0].legend(fontsize=8)
    names = list(counts)
    ax[1].barh(range(len(names)), [counts[n].mean() for n in names], color=C[0], height=0.6)
    for i, n in enumerate(names):
        ax[1].text(counts[n].mean() + 0.2, i, f"{counts[n].mean():.1f}", va="center", fontsize=9)
    ax[1].set(
        yticks=range(len(names)),
        yticklabels=names,
        xlabel="Sockets needed from age 4 to 16",
        title="Replacing each socket as it is outgrown",
    )
    ax[1].invert_yaxis()
    ax[1].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "design.png", dpi=150)
    print("wrote", FIG / "design.png")


if __name__ == "__main__":
    main()
