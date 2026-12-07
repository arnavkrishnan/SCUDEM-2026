"""Can a child's own growth measurements predict when their socket will be outgrown?

Truth: each Berkeley child's actual height curve (monotone interpolation of the data),
fed through the advanced model with the NHANES girth law and the tolerances calibrated to
the clinic's replacement interval (sustained wall pressure 10 kPa, length mismatch 1.4 cm;
calibrate.py), with an oversized, self-suspended socket and two removable sock plies (the
Cambodian clinic's design).

Forecast: a Preece-Baines posterior from the other children (leave-one-out prior) and the
heights measured so far (0.5 cm measurement error). The socket's geometry is measured at
fitting, so each posterior sample's growth is anchored to it: only *relative* future
growth is forecast.

Service life here uses the static criteria (sustained tightness, distal end contact,
length mismatch), which are what growth changes; peak task pressure is a fitting-day
design check. `check_static()` reports how often this agrees with the full model.

Part 1, forecast accuracy: error of the predicted life at fitting ages 5-13, given
  (a) only sex and the height at fitting,
  (b) the child's measured growth history up to fitting,
  (c) history plus home measurements every 3 months for the first 6 months.
Part 2, a remote family from age 4 to 16 who can measure height at home every 3 months
for free but must travel for a new socket. Policies: fixed intervals; replace when the
forecast probability of failure before the next check exceeds alpha (population-only or
personalised forecast); and an oracle that replaces at the last check before failure.
"""

import pickle
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from growth import body, pb1, pb1_fit, socket
from growthfit import Population, fit_all, to_pb, truth_curve
from lifetime_check import girth_exponents
from lifetime_check import life as full_life
from mechanics import tissue_p
from model import CRITERIA
from params import Params
from plotting import C, plt

HERE = Path(__file__).parent

FIG, RES = HERE / "figures", HERE / "results"
PLIES, HORIZON, STEP = 2, 5.0, 0.02
MEAS_SD = 0.005  # home/clinic height measurement error [m]
CHECK = 0.25  # home measurement interval [yr]
N_SAMPLES = 300


def base(sex):
    a, b = girth_exponents()[sex]
    return replace(
        Params(), sex=sex, girth_alpha=a, girth_beta=b, p_sus_tol=10e3, mismatch_tol=0.014
    )


def params(sex, height_fn, theta):
    """BMI follows the median curve shifted by the child's spurt timing."""
    return replace(base(sex), height_fn=height_fn, d_theta=theta - pb1_fit(sex)[4])


def static_life(
    sock, P, t_f, anchor=None, plies=PLIES, lead=0.0, horizon=HORIZON, depth_cap=np.inf
):
    """Years until every sock configuration violates a static criterion.
    anchor: the true body at fitting; the sample's geometry is rescaled to match it.
    lead: the prosthesis is built this much longer than the intact arm [m].
    depth_cap: most depth the removable distal pad can give [m]."""
    ages = t_f + np.arange(0, horizon + 1e-9, STEP)
    b = body(ages, P)
    R, l_res, L_grip = b.R, b.l_res, b.L_grip
    if anchor is not None:
        R, l_res, L_grip = (
            R * anchor.R / R[0],
            l_res * anchor.l_res / l_res[0],
            L_grip * anchor.L_grip / L_grip[0],
        )
    h = P.tissue_frac * R
    worst = []
    for n in range(plies + 1):
        tight = tissue_p(R - (sock.R_s + n * P.adj_dr), h, P.E_t, P.b_t) / P.p_sus_tol
        end = (
            tissue_p(l_res - (sock.D + min(n * P.adj_dz, depth_cap)), P.h_end, P.E_end, P.b_t)
            / P.p_end_tol
        )
        length = np.abs(L_grip - (sock.L_tot + lead)) / P.mismatch_tol
        worst.append(np.max([tight, end, length], axis=0))
    bad = np.flatnonzero(np.min(worst, axis=0) > 1)
    return horizon if bad.size == 0 else bad[0] * STEP


class Child:
    def __init__(self, name, data, fits, rng):
        self.name = name
        self.sex, self.ages, self.h = data[name]
        self.curve = truth_curve(self.ages, self.h)
        self.P = params(self.sex, self.curve, to_pb(fits[name][1])[4])
        self.pop = Population(fits, self.sex, exclude=name)
        # Misfit of a smooth curve to real growth is correlated over time, so independent
        # errors overstate what each measurement tells us; inflating sigma 3x brought the
        # forecast intervals' coverage closest to nominal (tested on alternate children)
        self.sigma = 3 * np.sqrt(np.median([f[2] for f in fits.values()]) ** 2 + MEAS_SD**2)
        self.rng = rng
        # Measurements: the study's own visits before fitting, then home checks every 3 months
        self.noise = {}

    def measure(self, t):
        t = np.round(np.atleast_1d(t), 4)
        for x in t:
            if x not in self.noise:
                self.noise[x] = self.rng.normal(0, MEAS_SD)
        return self.curve(t) + np.array([self.noise[x] for x in t])

    def history(self, t_f, t_now):
        """Measurement ages: clinic history up to fitting, home checks after it."""
        past = self.ages[(self.ages >= 2) & (self.ages <= t_f + 1e-9)]
        home = np.arange(t_f + CHECK, t_now + 1e-9, CHECK)
        return (
            np.concatenate([past, [t_f], home]) if t_f not in past else np.concatenate([past, home])
        )

    @lru_cache(maxsize=None)
    def true_life(self, t_f):
        return static_life(socket(t_f, self.P), self.P, t_f)

    def life_samples(self, t_f, ages_obs):
        """Posterior predictive service-life samples for a socket fitted at t_f."""
        z, cov = self.pop.posterior(ages_obs, self.measure(ages_obs), self.sigma)
        Z = self.pop.sample(z, cov, N_SAMPLES, self.rng)
        sock, anchor = socket(t_f, self.P), body(np.array([t_f]), self.P)
        out = []
        for zz in Z:
            pb = to_pb(zz)
            P = params(self.sex, lambda t, pb=pb: pb1(t, *pb), pb[4])
            out.append(static_life(sock, P, t_f, anchor))
        return np.array(out), Z, z, cov


def check_static(children, t_f=8.0):
    """Static life vs the full model (all tasks), with and without the friction criterion."""
    for crit, label in (
        (CRITERIA, "friction suspension"),
        (tuple(c for c in CRITERIA if c != "slip"), "anatomical suspension (no slip)"),
    ):
        a = np.array(
            [
                (full_life(t_f, ch.P, plies=PLIES, criteria=crit)[0], ch.true_life(t_f))
                for ch in children
            ]
        )
        print(
            f"static vs full model, fitted at {t_f:g}, {label}: mean |difference| "
            f"{12 * np.mean(abs(a[:, 0] - a[:, 1])):.1f} months; full model life "
            f"{12 * a[:, 0].mean():.1f}, static {12 * a[:, 1].mean():.1f} months"
        )


def accuracy(children, fit_ages=(5, 7, 9, 11, 13)):
    rows = []
    for ch in children:
        for t_f in fit_ages:
            truth = ch.true_life(t_f)
            levels = {
                "sex + height at fitting": np.array([t_f]),
                "growth history": ch.history(t_f, t_f),
                "history + 6 months at home": ch.history(t_f, t_f + 0.5),
            }
            for lev, ages in levels.items():
                L, *_ = ch.life_samples(t_f, ages)
                if lev.startswith("history +") and truth <= 0.5:
                    continue
                lo, med, hi = np.percentile(L, [10, 50, 90])
                rows.append((ch.name, ch.sex, t_f, lev, truth, med, lo, hi))
    return rows


def policy_run(ch, rule, t0=4.0, t1=16.0):
    """Simulate one child. rule(ch, t_f, t) -> replace now? Returns (n_replacements, overdue yr)."""
    t_f, reps, overdue = t0, 0, 0.0
    for t in np.arange(t0 + CHECK, t1 + 1e-9, CHECK):
        fail_at = t_f + ch.true_life(t_f)
        if rule(ch, t_f, t):
            overdue += max(0.0, t - fail_at)
            t_f, reps = t, reps + 1
    overdue += max(0.0, t1 - (t_f + ch.true_life(t_f)))
    return reps, overdue


_FORECASTS = {}  # shared across alphas: the same child, socket and data give the same forecast


def forecast_rule(alpha, personal):
    def rule(ch, t_f, t):
        key = (ch.name, t_f, t if personal else None)
        if key not in _FORECASTS:
            ages = ch.history(t_f, t) if personal else np.array([t_f])
            _FORECASTS[key] = ch.life_samples(t_f, ages)[0]
        return np.mean(_FORECASTS[key] < t + CHECK - t_f) > alpha

    return rule


def main():
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    data, fits = fit_all()
    rng = np.random.default_rng(3)
    children = [Child(c, data, fits, rng) for c in data]

    check_static(children[::3])

    cache = RES / "forecast.pkl"
    if cache.exists():
        rows, pol = pickle.loads(cache.read_bytes())
    else:
        rows = accuracy(children)
        print("accuracy done")
        pol = {}
        for T in (0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5):
            pol[("fixed interval", T)] = [
                policy_run(ch, lambda ch, t_f, t, T=T: t - t_f >= T - 1e-9) for ch in children
            ]
        pol[("oracle", 0)] = [
            policy_run(ch, lambda ch, t_f, t: t + CHECK > t_f + ch.true_life(t_f))
            for ch in children
        ]
        for alpha in (0.05, 0.1, 0.2, 0.35, 0.5):
            for personal, name in ((False, "population forecast"), (True, "personal forecast")):
                pol[(name, alpha)] = [
                    policy_run(ch, forecast_rule(alpha, personal)) for ch in children
                ]
            print(f"alpha {alpha} done")
        cache.write_bytes(pickle.dumps((rows, pol)))

    # --- Part 1 summary
    levels = list(dict.fromkeys(r[3] for r in rows))
    print("\nforecast of service life (all fitting ages):")
    summary = ["level,fit_age,n,mae_months,coverage_80"]
    for lev in levels:
        r = [x for x in rows if x[3] == lev]
        err = np.array([abs(x[5] - x[4]) for x in r])
        cov = np.mean([x[6] <= x[4] <= x[7] for x in r])
        print(f"  {lev:28s} MAE {12 * err.mean():4.1f} months, 80% interval covers truth {cov:.0%}")
        for t_f in sorted({x[2] for x in r}):
            rr = [x for x in r if x[2] == t_f]
            e = np.mean([abs(x[5] - x[4]) for x in rr])
            c = np.mean([x[6] <= x[4] <= x[7] for x in rr])
            summary.append(f"{lev},{t_f},{len(rr)},{12 * e:.2f},{c:.3f}")
    spread = np.std([x[4] for x in rows if x[3] == levels[0]])
    print(f"  (spread of true life across children and ages: SD {12 * spread:.1f} months)")
    (RES / "forecast_accuracy.csv").write_text("\n".join(summary) + "\n")

    # --- Part 2 summary
    span = 12.0
    lines = ["policy,param,replacements_per_child,overdue_months_per_child"]
    agg = {}
    for (name, p), v in pol.items():
        v = np.array(v)
        agg.setdefault(name, []).append((p, v[:, 0].mean(), 12 * v[:, 1].mean()))
        lines.append(f"{name},{p},{v[:, 0].mean():.2f},{12 * v[:, 1].mean():.2f}")
    (RES / "forecast_policy.csv").write_text("\n".join(lines) + "\n")
    print("\npolicies (ages 4-16, per child): replacements, months spent in an outgrown socket")
    for name, pts in agg.items():
        for p, r, o in pts:
            print(f"  {name:20s} {p:<5g} {r:5.2f} {o:6.1f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for lev, col in zip(levels, (C[0], C[1], C[2])):
        ages = sorted({x[2] for x in rows if x[3] == lev})
        mae = [
            12 * np.mean([abs(x[5] - x[4]) for x in rows if x[3] == lev and x[2] == a])
            for a in ages
        ]
        ax[0].plot(ages, mae, "o-", color=col, label=lev)
    ax[0].set(
        xlabel="Age at fitting [yr]",
        ylabel="Mean absolute error [months]",
        ylim=(0, None),
        title="Error of the predicted socket life",
    )
    ax[0].legend(fontsize=8)

    # Example child: predictive distributions
    ch = next(c for c in children if c.name == "m05")
    t_f = 12.0
    for lev, ages, col in (
        ("sex + height at fitting", np.array([t_f]), C[0]),
        ("growth history", ch.history(t_f, t_f), C[1]),
        ("history + 6 months at home", ch.history(t_f, t_f + 0.5), C[2]),
    ):
        L, *_ = ch.life_samples(t_f, ages)
        ax[1].hist(12 * L, bins=np.arange(0, 41, 1), alpha=0.5, color=col, density=True, label=lev)
    ax[1].axvline(12 * ch.true_life(t_f), color="#52514e", lw=2, label="actual")
    ax[1].set(
        xlabel="Predicted socket life [months]",
        ylabel="density",
        title=f"One boy (m05) fitted at {t_f:g}: forecasts vs actual",
    )
    ax[1].legend(fontsize=7)

    for (name, pts), col, mk in zip(
        agg.items(), (C[3], "#52514e", C[0], C[2]), ("s", "*", "o", "^")
    ):
        pts = sorted(pts, key=lambda x: x[1])
        ax[2].plot(
            [p[1] / span for p in pts],
            [p[2] / span for p in pts],
            marker=mk,
            color=col,
            ms=10 if mk == "*" else 6,
            lw=0 if name == "oracle" else 1.5,
            label=name,
        )
    ax[2].set(
        xlabel="New sockets per year",
        ylabel="Months in an outgrown socket per year",
        title="Remote family, ages 4-16 (93 children)",
    )
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "forecast.png", dpi=150)
    print("wrote", FIG / "forecast.png")


if __name__ == "__main__":
    main()
