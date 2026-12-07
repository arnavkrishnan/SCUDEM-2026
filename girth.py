"""Test the advanced model's girth law R ~ sqrt(M/H) against measured arm circumference.

Data: NHANES 2011-2018 (cycles G-J), children 2-19 yr, mid-upper-arm circumference
(BMXARMC), height, weight, age at exam in months. Upper-arm (not forearm) girth is the
only limb circumference NHANES measures, so it is a proxy for the residual forearm.

Two tests:
  1. Individual level: regress log C on log M and log H. The model predicts C^2 ~ M/H,
     i.e. exponents (+0.5, -0.5).
  2. Growth curve: the median circumference by age, smoothed, and its relative growth
     rate d ln C / dt, compared with the model's d ln R / dt. The age at which the rate
     peaks is the model's "substantial change" (tightening) and is the claim to test.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import make_smoothing_spline

from growth import body
from params import Params
from plotting import MUTED, C, plt

HERE = Path(__file__).parent

FIG = HERE / "figures"
RES = HERE / "results"
CYCLES = "GHIJ"
SEX = {1: "boys", 2: "girls"}


def load():
    frames = []
    for c in CYCLES:
        b = pd.read_sas(HERE / f"data/nhanes/BMX_{c}.xpt", format="xport")
        d = pd.read_sas(HERE / f"data/nhanes/DEMO_{c}.xpt", format="xport")
        frames.append(b.merge(d, on="SEQN")[["RIAGENDR", "RIDEXAGM", "BMXARMC", "BMXHT", "BMXWT"]])
    df = pd.concat(frames).dropna()
    df = df.rename(
        columns={
            "RIAGENDR": "sex",
            "RIDEXAGM": "age_mo",
            "BMXARMC": "C",
            "BMXHT": "H",
            "BMXWT": "M",
        }
    )
    df["age"] = df.age_mo / 12
    df["H"] = df.H / 100
    return df[(df.age >= 2) & (df.age < 20)]


def median_curve(d, grid, lam=None):
    """Binned (0.5 yr) medians, then a smoothing spline. Returns (ages, medians, spline)."""
    edges = np.arange(2, 20.01, 0.5)
    mid = 0.5 * (edges[1:] + edges[:-1])
    idx = np.digitize(d.age, edges) - 1
    med = np.array([np.median(d.C.values[idx == i]) for i in range(mid.size)])
    n = np.array([(idx == i).sum() for i in range(mid.size)])
    spl = make_smoothing_spline(mid, np.log(med), w=n / n.mean(), lam=lam)
    return mid, med, spl


def peak_age(spl, lo=6, hi=17):
    t = np.linspace(lo, hi, 2201)
    return t[np.argmax(spl.derivative()(t))]


def main(n_boot=300, seed=0):
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    df = load()
    print(f"{len(df)} children with arm circumference, height and weight")
    rng = np.random.default_rng(seed)
    grid = np.linspace(3, 18, 301)

    lines = ["quantity,boys,girls"]
    out = {}
    for s in (1, 2):
        d = df[df.sex == s]
        # 1. Individual regression  log C = a + alpha log M + beta log H
        X = np.column_stack([np.ones(len(d)), np.log(d.M), np.log(d.H)])
        coef, *_ = np.linalg.lstsq(X, np.log(d.C), rcond=None)
        boots = []
        for _ in range(n_boot):
            i = rng.integers(0, len(d), len(d))
            boots.append(np.linalg.lstsq(X[i], np.log(d.C.values[i]), rcond=None)[0])
        ci = np.percentile(boots, [2.5, 97.5], axis=0)

        # 2. Median growth curve and the age of fastest relative growth
        mid, med, spl = median_curve(d, grid)
        pk = peak_age(spl)
        pks = []
        for _ in range(n_boot):
            pks.append(
                peak_age(
                    median_curve(d.sample(len(d), replace=True, random_state=rng), grid, lam=None)[
                        2
                    ]
                )
            )
        pk_ci = np.percentile(pks, [2.5, 97.5])

        P = Params(sex=s)
        b = body(grid, P)
        model_rate = np.gradient(np.log(b.R), grid)
        model_pk = grid[np.argmax(model_rate)]
        out[s] = dict(
            d=d,
            mid=mid,
            med=med,
            spl=spl,
            b=b,
            model_rate=model_rate,
            coef=coef,
            ci=ci,
            pk=pk,
            pk_ci=pk_ci,
            model_pk=model_pk,
        )
        print(
            f"{SEX[s]}: log C = {coef[0]:.2f} + {coef[1]:.3f} log M + {coef[2]:.3f} log H "
            f"(alpha CI {ci[0, 1]:.3f}-{ci[1, 1]:.3f}, beta CI {ci[0, 2]:.3f}-{ci[1, 2]:.3f}); "
            f"fastest girth growth at {pk:.1f} yr (95% CI {pk_ci[0]:.1f}-{pk_ci[1]:.1f}); "
            f"model {model_pk:.1f} yr"
        )

    for key, f in (
        ("n", lambda o: len(o["d"])),
        ("alpha_logM", lambda o: o["coef"][1]),
        ("beta_logH", lambda o: o["coef"][2]),
        ("peak_rate_age_nhanes", lambda o: o["pk"]),
        ("peak_rate_age_ci_lo", lambda o: o["pk_ci"][0]),
        ("peak_rate_age_ci_hi", lambda o: o["pk_ci"][1]),
        ("peak_rate_age_model", lambda o: o["model_pk"]),
    ):
        lines.append(f"{key},{f(out[1]):.4g},{f(out[2]):.4g}")
    (RES / "girth.csv").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for s, col in ((1, C[0]), (2, C[1])):
        o = out[s]
        # Normalise both curves at 18 yr so only the shape is compared
        nh = np.exp(o["spl"](grid))
        ax[0].plot(
            o["d"].age, o["d"].C / np.exp(o["spl"](18.0)), ".", color=col, ms=1.5, alpha=0.15
        )
        ax[0].plot(grid, nh / nh[-1], color=col, lw=2, label=f"{SEX[s]}: NHANES median")
        ax[0].plot(
            grid,
            o["b"].R / o["b"].R[-1],
            color=col,
            ls="--",
            label=f"{SEX[s]}: model $\\sqrt{{M/H}}$",
        )
        ax[1].plot(
            grid, 100 * o["spl"].derivative()(grid), color=col, lw=2, label=f"{SEX[s]}: NHANES"
        )
        ax[1].plot(grid, 100 * o["model_rate"], color=col, ls="--", label=f"{SEX[s]}: model")
        ax[1].axvspan(*o["pk_ci"], color=col, alpha=0.12, lw=0)
        pred = np.exp(o["coef"][0]) * o["d"].M ** 0.5 * o["d"].H ** -0.5
        k = np.exp(np.median(np.log(o["d"].C / pred)))
        ax[2].plot(k * pred, o["d"].C, ".", color=col, ms=2, alpha=0.25, label=SEX[s])
    ax[0].set(
        xlabel="Age [yr]",
        ylabel="Circumference / value at 18",
        ylim=(0.3, 1.5),
        title="Arm girth: measured vs model",
    )
    ax[1].set(
        xlabel="Age [yr]",
        ylabel="% per year",
        title="Relative girth growth rate (shade: 95% CI of peak)",
    )
    lim = [10, 50]
    ax[2].plot(lim, lim, color=MUTED, lw=1)
    ax[2].set(
        xlim=lim,
        ylim=lim,
        xlabel=r"$k\sqrt{M/H}$ [cm]",
        ylabel="measured circumference [cm]",
        title="Individuals: girth vs $\\sqrt{M/H}$",
    )
    for a in ax:
        a.legend(fontsize=7, markerscale=4)
    fig.tight_layout()
    fig.savefig(FIG / "girth.png", dpi=150)
    print("wrote", FIG / "girth.png")
    return out


if __name__ == "__main__":
    main()
