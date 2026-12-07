"""Figures for presentation.tex, drawn at the size they appear on the slides.
Run run_all.py first, then python slides/make_figures.py."""

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

import girth  # noqa: E402
from growth import body, cdc, height, socket  # noqa: E402
from mechanics import chain, contact, wrench  # noqa: E402
from model import CRITERIA, run_task  # noqa: E402
from params import Params  # noqa: E402
from plotting import CRIT_COLOR, INK, MUTED, C, plt  # noqa: E402
from tasks import TASKS, task  # noqa: E402

OUT = HERE / "figures"
SEX = {1: "Boys", 2: "Girls"}
plt.rcParams.update(
    {
        "font.size": 6,
        "axes.titlesize": 7,
        "legend.fontsize": 5,
        "lines.linewidth": 1.4,
        "axes.linewidth": 0.6,
    }
)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=300)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_height():
    fig, ax = plt.subplots(figsize=(2.3, 2.0), layout="constrained")
    t = np.linspace(2, 20, 721)
    for sex, c in ((1, C[0]), (2, C[1])):
        P = Params(sex=sex)
        ta, h = cdc("statage", sex)
        ax.plot(t, height(t, P), color=c, label=f"Preece-Baines Fit for {SEX[sex]}")
        ax.plot(
            ta[::12],
            h[::12] / 100,
            "o",
            ms=2,
            color=c,
            alpha=0.6,
            label=f"CDC Median for {SEX[sex]}",
        )
    ax.set(xlabel="Age (Years)", ylabel="Height (m)", title="Height", xlim=(1.5, 20.5))
    ax.legend()
    save(fig, "height.png")


def fig_tasks():
    P, t_f = Params(), 8.0
    titles = {
        "hold": "Holding (1 kg)",
        "curl": "Curling 10° to 140° (1 kg)",
        "lift": "Table to Shelf (1 kg)",
        "carry": "Carrying a Bag (2 kg)",
    }
    b, sock = body(np.array([t_f]), P), socket(t_f, P)
    fig, ax = plt.subplots(1, 4, figsize=(5.0, 1.35), layout="constrained")
    for a, name in zip(ax, TASKS):
        k = task(name, b, np.array([sock.L_tot]), P, nt=41)
        frames = range(0, k.phi[0].shape[1], 8) if k.phi[0].shape[1] > 1 else [0]
        for j, i in enumerate(frames):
            u, f = k.phi[0][0, i], k.phi[1][0, i]
            E = b.L_u[0] * np.array([np.cos(u), np.sin(u)])
            W = E + sock.D * np.array([np.cos(f), np.sin(f)])
            G = E + sock.L_tot * np.array([np.cos(f), np.sin(f)])
            alpha = 1.0 if len(frames) == 1 else 0.25 + 0.75 * j / (len(frames) - 1)
            a.plot([0, E[0]], [0, E[1]], color=MUTED, lw=1.5, alpha=alpha)
            a.plot(
                [E[0], W[0]], [E[1], W[1]], color=C[0], lw=2.2, alpha=alpha, solid_capstyle="butt"
            )
            a.plot([W[0], G[0]], [W[1], G[1]], color=C[1], lw=1.5, alpha=alpha)
            a.plot(*G, "s", color=INK, ms=3, alpha=alpha)
        a.plot(0, 0, "o", color=INK, ms=4)
        a.set(
            title=titles[name],
            aspect="equal",
            xlim=(-0.15, 0.5),
            ylim=(-0.5, 0.3),
            xticks=[],
            yticks=[],
        )
        a.grid(False)
    ax[0].plot([], [], color=MUTED, label="Upper Arm")
    ax[0].plot([], [], color=C[0], lw=2.2, label="Residual Limb in Socket")
    ax[0].plot([], [], color=C[1], label="Prosthesis")
    ax[0].legend(loc="lower right", fontsize=4.5)
    save(fig, "tasks.png")


def fig_pressure():
    P, t_f = Params(), 8.0
    sock, b = socket(t_f, P), body(np.array([t_f]), P)
    r = run_task("hold", b, sock, P)
    k = task("hold", b, np.array([sock.L_tot]), P)
    kin = chain(
        [x[0] for x in k.phi],
        [x[0] for x in k.dphi],
        [x[0] for x in k.ddphi],
        [b.L_u, np.array([sock.L_tot])],
    )
    F, M = wrench(
        kin, [(1, sock.s_dev, sock.m_dev, sock.I_dev), (1, sock.L_tot, P.m_obj, 0.0)], kin.J[1]
    )
    F_perp = F[0] * kin.n[1][0] + F[1] * kin.n[1][1]
    c = contact(
        b.R - sock.R_s,
        b.h_t,
        P.E_t,
        P.b_t,
        b.R,
        np.minimum(b.l_res, sock.D),
        F_perp,
        M,
        profile=True,
    )
    fig, ax = plt.subplots(figsize=(2.5, 1.75), layout="constrained")
    z = c.z[0] * 100
    ax.plot(z, c.p_plus[0] / 1e3, color=C[0], label="Upper Side")
    ax.plot(z, c.p_minus[0] / 1e3, color=C[1], label="Lower Side")
    ax.axhline(P.p_sus_tol / 1e3, color=MUTED, ls=":", lw=1)
    ax.axhline(P.p_peak_tol / 1e3, color=MUTED, ls="--", lw=1)
    ax.text(0.2, P.p_peak_tol / 1e3 + 2, "Transient Tolerance", color=MUTED, fontsize=5)
    ax.text(0.2, P.p_sus_tol / 1e3 + 2, "Sustained Tolerance", color=MUTED, fontsize=5)
    ax.set(
        title=f"Holding 1 kg at Fitting (Peak {r.p_peak[0] / 1e3:.0f} kPa)",
        xlabel="Distance from Elbow (cm)",
        ylabel="Interface Pressure (kPa)",
    )
    ax.legend(loc="center", bbox_to_anchor=(0.55, 0.62))
    save(fig, "pressure.png")


def fig_service_life():
    labels = {
        "tight": "Sustained Wall Pressure",
        "peak": "Peak Wall Pressure in a Task",
        "end": "Distal End Pressure",
        "slip": "Suspension Slip",
        "length": "Arm-Length Mismatch",
    }
    rows = list(csv.DictReader(open(ROOT / "results/service_life.csv")))
    fig, ax = plt.subplots(1, 2, figsize=(5.3, 1.9), sharey=True, layout="constrained")
    for a, sex in zip(ax, (1, 2)):
        r = [x for x in rows if x["sex"] == SEX[sex].lower()]
        t = np.array([float(x["fit_age"]) for x in r])
        life = {k: np.array([float(x[k]) for x in r]) for k in CRITERIA}
        overall = np.array([float(x["service_life"]) for x in r])
        a.plot(
            t,
            overall,
            color="#c9c8c3",
            lw=4,
            solid_capstyle="round",
            label="Service Life (First Failure)",
            zorder=1,
        )
        for k in CRITERIA:
            if np.isfinite(life[k]).any():
                a.plot(t, life[k], color=CRIT_COLOR[k], lw=1, label=labels[k], zorder=2)
        i = np.argmin(overall)
        a.annotate(
            f"Shortest: {overall[i]:.2f} Years at Age {t[i]:g}",
            (t[i], overall[i]),
            (0, -9),
            textcoords="offset points",
            ha="center",
            va="top",
            color=MUTED,
            fontsize=5,
            arrowprops=dict(arrowstyle="-", color=MUTED),
        )
        a.set(title=SEX[sex], xlabel="Age When Socket Is Made (Years)", ylim=(0, 5.2))
    ax[0].set_ylabel("Years Until Criterion Fails")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3)
    save(fig, "service_life.png")


def fig_girth():
    df = girth.load()
    grid = np.linspace(3, 18, 301)
    ci = {r[0]: r[1:] for r in csv.reader(open(ROOT / "results/girth.csv"))}
    fig, ax = plt.subplots(figsize=(2.6, 2.2), layout="constrained")
    for i, (s, col) in enumerate(((1, C[0]), (2, C[1]))):
        _, _, spl = girth.median_curve(df[df.sex == s], grid)
        b = body(grid, Params(sex=s))
        ax.plot(grid, 100 * spl.derivative()(grid), color=col, label=f"{SEX[s]} (NHANES)")
        ax.plot(
            grid,
            100 * np.gradient(np.log(b.R), grid),
            color=col,
            ls="--",
            label=f"{SEX[s]} (Model)",
        )
        ax.axvspan(
            float(ci["peak_rate_age_ci_lo"][i]),
            float(ci["peak_rate_age_ci_hi"][i]),
            color=col,
            alpha=0.12,
            lw=0,
        )
    ax.set(
        xlabel="Age (Years)",
        ylabel="Girth Growth Rate (% per Year)",
        title="Relative Girth Growth Rate",
    )
    ax.legend()
    save(fig, "girth_rate.png")


def fig_back():
    rows, _ = pickle.loads((ROOT / "results/optimal_lift.pkl").read_bytes())
    taus = np.array([r["tau"] for r in rows])
    feas = np.array([r["feasible"] for r in rows])
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 1.6), layout="constrained")
    for a, key, scale, ylabel, title in (
        (ax[0], "lean", 1, "Trunk Lean (Degrees)", "Maximum Trunk Lean"),
        (ax[1], "back", 100, "Percent of Back Strength", "Peak Low-Back Moment"),
    ):
        a.plot(taus, [scale * r["new"][key] for r in rows], "--", color=MUTED, label="Fresh Socket")
        a.plot(
            taus[feas],
            [scale * r["old"][key] for r in rows if r["feasible"]],
            "-o",
            color=C[0],
            ms=2,
            label="Socket Made at Age 8",
        )
        a.set(xlabel="Time Since Fitting (Years)", ylabel=ylabel, title=title)
        a.legend(loc="lower left" if key == "lean" else "upper left")
        t0 = taus[~feas][0]
        a.axvspan(t0 - 0.25, taus[-1] + 0.1, color="#e4e3df", zorder=0)
        a.text(
            t0 - 0.2,
            a.get_ylim()[1],
            " No Lift Within\n Pressure Limits",
            fontsize=4.2,
            color=MUTED,
            va="top",
        )
    save(fig, "back.png")


if __name__ == "__main__":
    fig_height()
    fig_tasks()
    fig_pressure()
    fig_service_life()
    fig_girth()
    fig_back()
