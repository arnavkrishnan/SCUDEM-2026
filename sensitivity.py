"""Sobol sensitivity of growth-driven service life and of failure at fitting (Saltelli/Jansen)."""

from dataclasses import replace

import numpy as np
from scipy.stats import qmc

from growth import socket
from model import evaluate, service_life
from params import Params
from plotting import MUTED, RES, C, plt, save

T_F, HORIZON = 8.0, 6.0
RANGES = {
    "eps0": (0.02, 0.06, "socket squeeze at fitting"),
    "g0": (0.005, 0.020, "distal clearance"),
    "E_t": (30e3, 120e3, "tissue modulus"),
    "b_t": (2.0, 6.0, "tissue stiffening"),
    "tissue_frac": (0.3, 0.5, "tissue thickness / radius"),
    "rho": (0.35, 0.70, "residual limb length fraction"),
    "d_theta": (-2.0, 2.0, "growth-spurt timing"),
    "mass_scale": (0.85, 1.20, "BMI multiplier"),
    "beta": (0.95, 1.10, "segment allometry exponent"),
    "overgrowth": (0.0, 0.004, "terminal bone overgrowth"),
    "m_obj": (0.5, 2.0, "object mass"),
    "p_sus_tol": (15e3, 40e3, "sustained pressure tolerance"),
    "p_end_tol": (20e3, 60e3, "end pressure tolerance"),
    "mismatch_tol": (0.02, 0.05, "length mismatch tolerance"),
}
NAMES = list(RANGES)


def outputs(x):
    P = replace(Params(), **{k: float(v) for k, v in zip(NAMES, x)})
    ev = evaluate(socket(T_F, P), T_F + np.arange(0, HORIZON + 1e-9, 0.05), P, nt=21)
    per = service_life(ev, P, T_F)[2]
    growth = min([v for v in per.values() if v > 0], default=np.inf)
    return min(growth, HORIZON), float(min(per.values()) == 0)


def main(N=512, seed=0):
    k = len(NAMES)
    lo = np.array([RANGES[n][0] for n in NAMES])
    hi = np.array([RANGES[n][1] for n in NAMES])
    U = qmc.Sobol(2 * k, scramble=True, seed=seed).random(N)
    A, B = lo + U[:, :k] * (hi - lo), lo + U[:, k:] * (hi - lo)
    fA, fB = np.array([outputs(x) for x in A]), np.array([outputs(x) for x in B])
    fAB = np.empty((k, N, 2))
    for i in range(k):
        AB = A.copy()
        AB[:, i] = B[:, i]
        fAB[i] = [outputs(x) for x in AB]
        print(f"{NAMES[i]} done")

    def indices(idx, o):
        a, b, ab = fA[idx, o], fB[idx, o], fAB[:, idx, o]
        var = np.var(np.concatenate([a, b]))
        return np.mean(b * (ab - a), axis=1) / var, 0.5 * np.mean((a - ab) ** 2, axis=1) / var

    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, N, N) for _ in range(500)]
    res = {}
    for o in (0, 1):
        S1, ST = indices(np.arange(N), o)
        boot = np.array([np.concatenate(indices(bi, o)) for bi in boots])
        lo_ci, hi_ci = np.percentile(boot, [2.5, 97.5], axis=0)
        res[o] = (S1, ST, lo_ci, hi_ci)

    order = np.argsort(res[0][1])
    y = np.arange(k)
    life, fail = fA[:, 0], fA[:, 1]
    titles = (
        f"Growth-driven service life\n(mean {life.mean():.2f} yr, 5-95%: "
        f"{np.percentile(life, 5):.2f}-{np.percentile(life, 95):.2f} yr)",
        f"Socket fails on the day of fitting\n({100 * fail.mean():.0f}% of samples)",
    )
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for a, o, title in zip(ax, (0, 1), titles):
        S1, ST, lo_ci, hi_ci = res[o]
        a.barh(y + 0.2, ST[order], 0.38, color=C[0], label="total effect $S_T$")
        a.barh(y - 0.2, S1[order], 0.38, color=C[1], label="first order $S_1$")
        a.errorbar(
            ST[order],
            y + 0.2,
            xerr=[ST[order] - lo_ci[k:][order], hi_ci[k:][order] - ST[order]],
            fmt="none",
            ecolor=MUTED,
            lw=1,
        )
        a.errorbar(
            S1[order],
            y - 0.2,
            xerr=[S1[order] - lo_ci[:k][order], hi_ci[:k][order] - S1[order]],
            fmt="none",
            ecolor=MUTED,
            lw=1,
        )
        a.set(xlabel="Sobol index (share of variance)", title=title)
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(y, [RANGES[NAMES[i]][2] for i in order])
    ax[1].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Global sensitivity, boy fitted at {T_F:g} ({N * (k + 2)} model runs)")
    fig.tight_layout()
    save(fig, "sobol.png")

    RES.mkdir(exist_ok=True)
    with open(RES / "sobol.csv", "w") as f:
        f.write("output,parameter,low,high,S1,S1_lo,S1_hi,ST,ST_lo,ST_hi\n")
        for o, out in ((0, "growth_life"), (1, "fails_at_fitting")):
            S1, ST, lo_ci, hi_ci = res[o]
            for i, n in enumerate(NAMES):
                f.write(
                    f"{out},{n},{lo[i]:g},{hi[i]:g},{S1[i]:.3f},{lo_ci[i]:.3f},{hi_ci[i]:.3f},"
                    f"{ST[i]:.3f},{lo_ci[k + i]:.3f},{hi_ci[k + i]:.3f}\n"
                )
    print("wrote", RES / "sobol.csv")


if __name__ == "__main__":
    main()
