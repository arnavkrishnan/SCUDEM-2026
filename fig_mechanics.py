"""Task stick figures, socket load histories and pressure profiles along the residual limb."""

import numpy as np

from growth import body, socket
from mechanics import chain, contact, wrench
from model import run_task
from params import Params
from plotting import INK, MUTED, C, plt, save
from tasks import TASKS, task

P = Params()
T_F = 8.0
TITLES = {
    "hold": "Hold (1 kg)",
    "curl": "Curl 10°→140° (1 kg)",
    "lift": "Table → shelf (1 kg)",
    "carry": "Carry bag (2 kg)",
}


def device_loads(name, b, sock, nt=41):
    """Axial force, transverse force and elbow moment the limb applies to the device."""
    k = task(name, b, np.array([sock.L_tot]), P, nt=nt)
    m = k.phi[0].shape[1]
    kin = chain(
        [x[0] for x in k.phi],
        [x[0] for x in k.dphi],
        [x[0] for x in k.ddphi],
        [np.full(m, b.L_u[0]), np.full(m, sock.L_tot)],
    )
    bodies = [(1, sock.s_dev, sock.m_dev, sock.I_dev), (1, sock.L_tot, P.m_obj, 0.0)]
    F, M = wrench(kin, bodies, kin.J[1])
    F_ax = F[0] * kin.e[1][0] + F[1] * kin.e[1][1]
    F_perp = F[0] * kin.n[1][0] + F[1] * kin.n[1][1]
    return F_ax, F_perp, M


def stick_figures():
    b, sock = body(np.array([T_F]), P), socket(T_F, P)
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    for a, name in zip(ax, TASKS):
        k = task(name, b, np.array([sock.L_tot]), P, nt=41)
        frames = range(0, k.phi[0].shape[1], 8) if k.phi[0].shape[1] > 1 else [0]
        for j, i in enumerate(frames):
            u, f = k.phi[0][0, i], k.phi[1][0, i]
            elbow = b.L_u[0] * np.array([np.cos(u), np.sin(u)])
            end = elbow + sock.D * np.array([np.cos(f), np.sin(f)])
            grip = elbow + sock.L_tot * np.array([np.cos(f), np.sin(f)])
            alpha = 1.0 if len(frames) == 1 else 0.25 + 0.75 * j / (len(frames) - 1)
            a.plot([0, elbow[0]], [0, elbow[1]], color=MUTED, alpha=alpha)
            a.plot(
                [elbow[0], end[0]],
                [elbow[1], end[1]],
                color=C[0],
                lw=4,
                alpha=alpha,
                solid_capstyle="butt",
            )
            a.plot([end[0], grip[0]], [end[1], grip[1]], color=C[1], alpha=alpha)
            a.plot(*grip, "s", color=INK, ms=6, alpha=alpha)
        a.plot(0, 0, "o", color=INK)
        a.set(title=TITLES[name], aspect="equal", xlim=(-0.15, 0.5), ylim=(-0.5, 0.3))
        a.set_xticks([])
        a.set_yticks([])
    ax[0].plot([], [], color=MUTED, label="upper arm")
    ax[0].plot([], [], color=C[0], lw=4, label="residual limb in socket")
    ax[0].plot([], [], color=C[1], label="prosthesis")
    ax[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(f"Planar task set, boy aged {T_F:g} with a new socket (shoulder at the dot)")
    fig.tight_layout()
    save(fig, "tasks.png")


def socket_loads():
    b, sock = body(np.array([T_F]), P), socket(T_F, P)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for name, c in (("curl", C[0]), ("lift", C[1])):
        loads = device_loads(name, b, sock, nt=101)
        t = np.linspace(0, P.T_move, loads[0].size)
        for a, y in zip(ax, loads):
            a.plot(t, y, color=c, label=name)
    ax[0].set(title="Axial force (+ pushes into limb)", xlabel="Time [s]", ylabel="N")
    ax[1].set(title="Transverse force", xlabel="Time [s]", ylabel="N")
    ax[2].set(title="Moment about elbow", xlabel="Time [s]", ylabel="N m")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "socket_loads.png")


def pressure_profiles():
    sock = socket(T_F, P)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
    for a, dt in zip(ax, (0.0, 1.0, 2.0)):
        b = body(np.array([T_F + dt]), P)
        peak = run_task("hold", b, sock, P).p_peak[0]
        _, F_perp, M = device_loads("hold", b, sock)
        ell = np.minimum(b.l_res, sock.D)
        c = contact(b.R - sock.R_s, b.h_t, P.E_t, P.b_t, b.R, ell, F_perp, M, profile=True)
        z = c.z[0] * 100
        a.plot(z, c.p_plus[0] / 1e3, color=C[0], label="upper side")
        a.plot(z, c.p_minus[0] / 1e3, color=C[1], label="lower side")
        a.axhline(P.p_sus_tol / 1e3, color=MUTED, ls=":", lw=1)
        a.axhline(P.p_peak_tol / 1e3, color=MUTED, ls="--", lw=1)
        a.set(
            title=f"{dt:g} yr after fitting (peak {peak / 1e3:.0f} kPa)",
            xlabel="Distance from elbow [cm]",
        )
    ax[0].set_ylabel("Interface pressure [kPa]")
    ax[0].text(0.2, P.p_peak_tol / 1e3 + 2, "transient tolerance", color=MUTED, fontsize=8)
    ax[0].text(0.2, P.p_sus_tol / 1e3 + 2, "sustained tolerance", color=MUTED, fontsize=8)
    ax[0].legend(fontsize=8, loc="center right")
    fig.suptitle("Holding 1 kg with the forearm horizontal (socket made at age 8)")
    fig.tight_layout()
    save(fig, "pressure_profiles.png")


def main():
    stick_figures()
    socket_loads()
    pressure_profiles()


if __name__ == "__main__":
    main()
