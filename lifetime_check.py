"""Service life with the measured (NHANES) girth law, against clinical replacement data.

Clinical anchors:
  * Ghidini et al. 2025 (62 Cambodian paediatric casefiles, lower limb): growth-driven
    replacement every 16.4 +- 9.9 months, adjustments every 8.3 +- 6.6 months.
  * AAPM&R guidance: new prosthesis yearly to age 5, every 2 years from 5 to 12.

Socket designs compared (Ghidini et al.: prosthetists make the socket slightly loose and
fill it with cotton socks that are removed as the child grows):
  * snug: the advanced model's socket, 4% squeeze, no socks;
  * k plies: the same fit on day one, but the socket is k plies larger and the child wears
    k socks, taking one off whenever that gives a better fit (each ply = adj_dr of radius;
    the removable distal pad gives adj_dz of depth per step).
"""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from growth import socket
from model import CRITERIA, evaluate, relative_excess
from params import Params
from plotting import MUTED, C, plt

HERE = Path(__file__).parent

FIG, RES = HERE / "figures", HERE / "results"
CLINIC_MEAN, CLINIC_SD = 16.4 / 12, 9.9 / 12
HORIZON, DT = 5.0, 0.05


@lru_cache(maxsize=None)
def girth_exponents():
    rows = dict(line.split(",", 1) for line in (RES / "girth.csv").read_text().split()[1:])
    a = [float(x) for x in rows["alpha_logM"].split(",")]
    b = [float(x) for x in rows["beta_logH"].split(",")]
    return {1: (a[0], b[0]), 2: (a[1], b[1])}


def life(t_f, P, plies=0, nt=21, criteria=CRITERIA):
    """Years until the best available sock configuration fails, and the failing criterion.
    criteria: which failure criteria count (e.g. drop "slip" for anatomical suspension)."""
    ages = t_f + np.arange(0, HORIZON + 1e-9, DT)
    worst = []  # per configuration: (n_ages,) max ratio
    which = []
    for n in range(plies + 1):
        r = relative_excess(evaluate(socket(t_f, P, n), ages, P, nt=nt), P)
        R = np.array([r[c] for c in criteria])
        worst.append(R.max(0))
        which.append(R.argmax(0))
    worst, which = np.array(worst), np.array(which)
    best = worst.argmin(0)
    ok = worst[best, np.arange(ages.size)] <= 1
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return HORIZON, "none"
    i = bad[0]
    return ages[i] - t_f, criteria[which[best[i], i]]


def cohort(n, exps, seed=2):
    """Children as in the advanced model's schedule cohort, fitted at a random age 3-14."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        sex = int(rng.integers(1, 3))
        a, b = exps[sex]
        P = replace(
            Params(),
            sex=sex,
            d_theta=rng.normal(0, 1.0),
            h1_scale=rng.normal(1, 0.035),
            mass_scale=np.exp(rng.normal(0, 0.12)),
            rho=rng.uniform(0.35, 0.7),
            E_t=60e3 * np.exp(rng.normal(0, 0.25)),
            girth_alpha=a,
            girth_beta=b,
        )
        yield P, rng.uniform(3, 14)


def main(n_children=200):
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    exps = girth_exponents()
    t_fit = np.arange(3, 15.01, 0.5)
    laws = {
        "sqrt(M/H) (advanced model)": lambda s: (0.5, -0.5),
        "NHANES allometry": lambda s: exps[s],
    }

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    lines = ["sex,law,plies,fit_age,life,mode"]
    for (name, law), ls in zip(laws.items(), ("--", "-")):
        for s, col in ((1, C[0]), (2, C[1])):
            a, b = law(s)
            P = replace(Params(), sex=s, girth_alpha=a, girth_beta=b)
            L = [life(tf, P) for tf in t_fit]
            ax[0].plot(
                t_fit,
                [x[0] or np.nan for x in L],
                color=col,
                ls=ls,
                label=f"{'boys' if s == 1 else 'girls'}, {name}",
            )
            for tf, (l, m) in zip(t_fit, L):
                lines.append(f"{s},{name},0,{tf:g},{l:.2f},{m}")
    ax[0].axhspan(1.0, 1.5, color=MUTED, alpha=0.15, lw=0)
    ax[0].text(
        14.8, 1.25, "recommended\n12-18 months", ha="right", va="center", fontsize=8, color=MUTED
    )
    ax[0].set(
        xlabel="Age at fitting [yr]",
        ylabel="Service life [yr]",
        ylim=(0, 3),
        title="Snug socket: effect of the girth law\n(gaps: fails on the day of fitting)",
    )
    ax[0].legend(fontsize=7)

    # Ply strategy with the NHANES law
    for k, col in zip((0, 1, 2, 3), C):
        for s, ls in ((1, "-"), (2, "--")):
            a, b = exps[s]
            P = replace(Params(), sex=s, girth_alpha=a, girth_beta=b)
            L = [life(tf, P, plies=k) for tf in t_fit]
            ax[1].plot(
                t_fit,
                [x[0] or np.nan for x in L],
                color=col,
                ls=ls,
                label=f"{k} plies" if s == 1 else None,
            )
            for tf, (l, m) in zip(t_fit, L):
                lines.append(f"{s},NHANES allometry,{k},{tf:g},{l:.2f},{m}")
    ax[1].set(
        xlabel="Age at fitting [yr]",
        ylabel="Service life [yr]",
        ylim=(0, 3.5),
        title="Oversize + removable socks (solid boys, dashed girls)",
    )
    ax[1].legend(fontsize=8)

    # Cohort distribution vs the clinical casefiles
    res = {k: [] for k in (0, 2)}
    for P, tf in cohort(n_children, exps):
        for k in res:
            res[k].append(life(tf, P, plies=k))
    bins = np.arange(0, HORIZON + 0.26, 0.25)
    for k, col in zip(res, (C[0], C[2])):
        # Sockets that fail on the day of fitting are a design problem, reported separately
        grown = [x for x in res[k] if x[0] > 0]
        v = np.array([x[0] for x in grown])
        day0 = 1 - len(grown) / len(res[k])
        ax[2].hist(
            v,
            bins=bins,
            color=col,
            alpha=0.55,
            density=True,
            label=f"model, {k} plies: {12 * v.mean():.1f} ± {12 * v.std():.1f} mo",
        )
        modes, counts = np.unique([x[1] for x in grown], return_counts=True)
        print(
            f"cohort, {k} plies: {100 * day0:.0f}% fail at fitting; growth-driven life "
            f"{12 * v.mean():.1f} +- {12 * v.std():.1f} months, median {12 * np.median(v):.1f}, "
            f"capped at {HORIZON:g} yr: {np.mean(v >= HORIZON):.0%}; first failure "
            f"{dict(zip(modes.tolist(), counts.tolist()))}"
        )
        lines += [f"cohort,NHANES allometry,{k},,{x[0]:.2f},{x[1]}" for x in res[k]]
    x = np.linspace(0, HORIZON, 400)
    ax[2].plot(
        x,
        np.exp(-0.5 * ((x - CLINIC_MEAN) / CLINIC_SD) ** 2) / (CLINIC_SD * np.sqrt(2 * np.pi)),
        color="#52514e",
        lw=2,
        label="Ghidini 2025: 16.4 ± 9.9 mo",
    )
    ax[2].set(
        xlabel="Time to growth-driven replacement [yr]",
        ylabel="density",
        title=f"Virtual cohort ({n_children} children, fitted at 3-14)\n"
        "excluding sockets that fail at fitting",
    )
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "lifetime_check.png", dpi=150)
    (RES / "lifetime_check.csv").write_text("\n".join(lines) + "\n")
    print("wrote", FIG / "lifetime_check.png")


if __name__ == "__main__":
    main()
