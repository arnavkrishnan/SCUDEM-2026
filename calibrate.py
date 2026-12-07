"""Which tolerances make the model's replacement interval match the clinic?

The failure metrics (pressures, slip demand, length mismatch) do not depend on the
tolerances, so they are computed once per virtual child and sock configuration; any
tolerance pair then gives a service life instantly. We scan the two tolerances that bind
for the clinic's socket design (oversize + 2 removable plies, self-suspended; Ghidini et
al. 2025):
sustained wall pressure and arm-length mismatch, and compare the cohort's mean
growth-driven life with the casefile mean of 16.4 months.
"""

import pickle
from pathlib import Path

import numpy as np

from growth import socket
from lifetime_check import CLINIC_MEAN, CLINIC_SD, DT, HORIZON, cohort, girth_exponents
from model import evaluate
from plotting import MUTED, C, plt

HERE = Path(__file__).parent

FIG, RES = HERE / "figures", HERE / "results"
PLIES = 2
SUS = np.linspace(8e3, 40e3, 33)
MIS = np.linspace(0.010, 0.050, 33)


def raw_metrics(t_f, P, plies):
    """(n_config, 5, n_ages) raw metrics: p_fit, p_peak, p_end, slip, mismatch."""
    ages = t_f + np.arange(0, HORIZON + 1e-9, DT)
    out = []
    for n in range(plies + 1):
        ev = evaluate(socket(t_f, P, n), ages, P, nt=21)
        out.append([ev.p_fit, ev.p_peak, ev.p_end, ev.slip, ev.mismatch])
    return np.array(out)


def life(m, P, sus, mis):
    # Slip is not a criterion: the clinic's sockets are self-suspended on bony anatomy
    # (friction alone cannot hold an adjustable socket on, see forecast.check_static)
    tol = np.array([sus, P.p_peak_tol, P.p_end_tol, np.inf, mis])[None, :, None]
    worst = (m / tol).max(1).min(0)  # best sock configuration at each age
    bad = np.flatnonzero(worst > 1)
    return HORIZON if bad.size == 0 else bad[0] * DT


def main(n_children=200):
    cache = RES / "calibrate_metrics.pkl"
    if cache.exists():
        kids = pickle.loads(cache.read_bytes())
    else:
        kids = [
            (P, tf, raw_metrics(tf, P, PLIES)) for P, tf in cohort(n_children, girth_exponents())
        ]
        cache.write_bytes(pickle.dumps(kids))

    mean = np.full((SUS.size, MIS.size), np.nan)
    sd, day0 = mean.copy(), mean.copy()
    for i, s in enumerate(SUS):
        for j, mm in enumerate(MIS):
            L = np.array([life(m, P, s, mm) for P, _, m in kids])
            g = L[L > 0]
            mean[i, j], sd[i, j], day0[i, j] = g.mean(), g.std(), 1 - g.size / L.size

    # Defaults and the best match along the 16.4-month contour
    i0, j0 = np.argmin(abs(SUS - 25e3)), np.argmin(abs(MIS - 0.03))
    err = (mean - CLINIC_MEAN) ** 2 / CLINIC_MEAN**2 + (sd - CLINIC_SD) ** 2 / CLINIC_SD**2
    ib, jb = np.unravel_index(np.nanargmin(err), err.shape)
    print(
        f"defaults (25 kPa, 3 cm): {12 * mean[i0, j0]:.1f} +- {12 * sd[i0, j0]:.1f} months, "
        f"{100 * day0[i0, j0]:.0f}% fail at fitting"
    )
    print(
        f"best match: sustained tol {SUS[ib] / 1e3:.0f} kPa, "
        f"mismatch tol {100 * MIS[jb]:.1f} cm -> "
        f"{12 * mean[ib, jb]:.1f} +- {12 * sd[ib, jb]:.1f} months, "
        f"{100 * day0[ib, jb]:.0f}% fail at fitting"
    )
    for mm in (0.01, 0.02, 0.03):
        j = np.argmin(abs(MIS - mm))
        k = np.flatnonzero(mean[:, j] <= CLINIC_MEAN)
        s_star = SUS[k[-1]] / 1e3 if k.size else np.nan
        print(
            f"  mismatch tol {100 * mm:.0f} cm: mean life <= 16.4 mo "
            f"needs sustained tol <= {s_star:.0f} kPa"
        )

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    X, Y = np.meshgrid(100 * MIS, SUS / 1e3)
    cs = ax[0].contourf(X, Y, 12 * mean, levels=np.arange(6, 49, 3), cmap="Blues")
    fig.colorbar(cs, ax=ax[0], label="mean growth-driven life [months]")
    ax[0].contour(X, Y, 12 * mean, levels=[16.4], colors=[C[1]], linewidths=2)
    ax[0].contour(
        X,
        Y,
        12 * mean,
        levels=[16.4 - 9.9 / np.sqrt(62), 16.4 + 9.9 / np.sqrt(62)],
        colors=[C[1]],
        linewidths=1,
        linestyles="--",
    )
    ax[0].plot(3, 25, "o", color="#52514e", ms=8)
    ax[0].annotate(
        "model defaults",
        (3, 25),
        (3.3, 30),
        fontsize=8,
        color="#52514e",
        bbox=dict(fc="white", ec="none", alpha=0.8),
        arrowprops=dict(arrowstyle="-", color=MUTED),
    )
    ax[0].plot(100 * MIS[jb], SUS[ib] / 1e3, "*", color=C[1], ms=14)
    ax[0].set(
        xlabel="Arm-length mismatch tolerance [cm]",
        ylabel="Sustained pressure tolerance [kPa]",
        title="Cohort mean life (2 removable plies)\norange: clinic mean 16.4 mo (dashed ± s.e.)",
    )
    ax[0].grid(False)

    for (i, j), col, lab in (
        ((i0, j0), C[0], "model defaults"),
        ((ib, jb), C[1], f"calibrated ({SUS[ib] / 1e3:.0f} kPa, {100 * MIS[jb]:.1f} cm)"),
    ):
        L = np.array([life(m, P, SUS[i], MIS[j]) for P, _, m in kids])
        ax[1].hist(
            L[L > 0],
            bins=np.arange(0, HORIZON + 0.26, 0.25),
            density=True,
            alpha=0.5,
            color=col,
            label=lab,
        )
    x = np.linspace(0, HORIZON, 400)
    ax[1].plot(
        x,
        np.exp(-0.5 * ((x - CLINIC_MEAN) / CLINIC_SD) ** 2) / (CLINIC_SD * np.sqrt(2 * np.pi)),
        color="#52514e",
        lw=2,
        label="Ghidini 2025 (normal fit)",
    )
    ax[1].set(
        xlabel="Time to growth-driven replacement [yr]",
        ylabel="density",
        title="Cohort life distribution",
    )
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "calibrate.png", dpi=150)
    with open(RES / "calibrate.csv", "w") as f:
        f.write(
            "sustained_tol_kPa,mismatch_tol_cm,mean_life_months,sd_life_months,fail_at_fitting\n"
        )
        for i, s in enumerate(SUS):
            for j, mm in enumerate(MIS):
                f.write(
                    f"{s / 1e3:.1f},{100 * mm:.2f},{12 * mean[i, j]:.2f},"
                    f"{12 * sd[i, j]:.2f},{day0[i, j]:.3f}\n"
                )
    print("wrote", FIG / "calibrate.png")


if __name__ == "__main__":
    main()
