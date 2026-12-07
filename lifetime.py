"""Socket service life by failure mode, the regime map, and the rates of change of fit."""

import csv

import numpy as np

from growth import height_velocity, socket
from model import CRITERIA, LABELS, evaluate, relative_excess, service_life
from params import Params
from plotting import CRIT_COLOR, MUTED, RES, SEX_COLOR, SEX_NAME, plt, save

T_FIT = np.arange(3.0, 16.01, 0.25)
TAU = np.arange(0.0, 5.001, 0.05)


def sweep(P):
    life = {k: [] for k in CRITERIA}
    worst = np.zeros((T_FIT.size, TAU.size))
    for i, tf in enumerate(T_FIT):
        ev = evaluate(socket(tf, P), tf + TAU, P)
        _, _, per = service_life(ev, P, tf)
        for k in CRITERIA:
            life[k].append(per[k])
        worst[i] = np.max(list(relative_excess(ev, P).values()), axis=0)
    return {k: np.array(v) for k, v in life.items()}, worst


def plot_service_life(results):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, sex in zip(ax, (1, 2)):
        life, _ = results[sex]
        overall = np.min([life[k] for k in CRITERIA], axis=0)
        a.plot(
            T_FIT,
            overall,
            color="#c9c8c3",
            lw=7,
            solid_capstyle="round",
            label="service life (first failure)",
            zorder=1,
        )
        for k in CRITERIA:
            if np.isfinite(life[k]).any():
                a.plot(T_FIT, life[k], color=CRIT_COLOR[k], lw=1.5, label=LABELS[k], zorder=2)
        i = np.argmin(overall)
        a.annotate(
            f"shortest: {overall[i]:.2f} yr\nwhen fitted at {T_FIT[i]:g}",
            (T_FIT[i], overall[i]),
            (0, -38),
            textcoords="offset points",
            ha="center",
            color=MUTED,
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color=MUTED),
        )
        a.set(
            title=SEX_NAME[sex].capitalize(), xlabel="Age when socket is made [yr]", ylim=(0, 5.2)
        )
    ax[0].set_ylabel("Years until criterion fails")
    fig.tight_layout()
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    save(fig, "service_life.png")


def plot_regime_map(results):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, sex in zip(ax, (1, 2)):
        _, worst = results[sex]
        im = a.pcolormesh(T_FIT, TAU, worst.T, cmap="Blues", vmin=0, vmax=2, shading="auto")
        a.contour(T_FIT, TAU, worst.T, levels=[1.0], colors="black", linewidths=2)
        P = Params(sex=sex)
        tt = np.linspace(3, 16, 200)
        phv = tt[np.argmax(np.where(tt > 9, height_velocity(tt, P), 0))]
        a.plot(
            T_FIT,
            np.clip(phv - T_FIT, 0, None),
            color=SEX_COLOR[sex],
            ls="--",
            lw=1.5,
            label=f"reaching peak growth ({phv:.1f} yr)",
        )
        a.set(
            title=SEX_NAME[sex].capitalize(),
            xlabel="Age when socket is made [yr]",
            ylim=(0, TAU[-1]),
        )
        a.legend(fontsize=8, loc="upper right")
    ax[0].set_ylabel("Time since fitting [yr]")
    fig.colorbar(im, ax=ax, label="worst metric / tolerance (black line = 1)")
    save(fig, "regime_map.png")


def plot_rates():
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    ages = np.arange(3, 18.01, 0.05)
    for sex in (1, 2):
        P = Params(sex=sex)
        sock = socket(3.0, P)
        b = evaluate(sock, ages, P, tasks=("hold",)).body
        strain = (b.R - sock.R_s) / b.h_t
        ax[0].plot(ages, np.gradient(strain, ages) * 100, color=SEX_COLOR[sex], label=SEX_NAME[sex])
        ax[1].plot(
            ages, np.gradient(b.l_res, ages) * 1000, color=SEX_COLOR[sex], label=SEX_NAME[sex]
        )
    ax[0].set(xlabel="Age [yr]", ylabel="% strain per year", title="How fast the socket tightens")
    ax[1].set(xlabel="Age [yr]", ylabel="mm per year", title="How fast the distal gap closes")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "rates.png")


def write_table(results):
    RES.mkdir(exist_ok=True)
    with open(RES / "service_life.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sex", "fit_age", *CRITERIA, "service_life", "first_mode"])
        for sex in (1, 2):
            life, _ = results[sex]
            for i, tf in enumerate(T_FIT):
                vals = [life[k][i] for k in CRITERIA]
                j = int(np.argmin(vals))
                w.writerow(
                    [SEX_NAME[sex], tf, *(f"{v:.2f}" for v in vals), f"{vals[j]:.2f}", CRITERIA[j]]
                )
    print("wrote", RES / "service_life.csv")


def main():
    results = {sex: sweep(Params(sex=sex)) for sex in (1, 2)}
    plot_service_life(results)
    plot_regime_map(results)
    plot_rates()
    write_table(results)


if __name__ == "__main__":
    main()
