"""Device burden on the elbow and two-handed asymmetry from an outgrown prosthesis."""

from dataclasses import replace

import numpy as np

from growth import body, socket
from model import evaluate
from params import Params
from plotting import MUTED, C, plt, save
from tasks import two_link_ik

P = Params()
DEVICES = {
    "intact arm": 0.0,
    "passive (0.1 kg)": 0.1,
    "body-powered (0.3 kg)": 0.3,
    "myoelectric (0.5 kg)": 0.5,
}


def device_burden(t_fit):
    """Elbow moment as a share of elbow strength when holding 1 kg on the day of fitting."""
    out = {}
    for name, m_min in DEVICES.items():
        Q = replace(P, m_dev_min=m_min, resid_strength=1.0 if m_min == 0 else P.resid_strength)
        out[name] = np.array(
            [evaluate(socket(tf, Q), [tf], Q, tasks=("hold",)).elbow[0] for tf in t_fit]
        )
    return out


def bimanual(t_f, taus):
    """Extra elbow extension on the prosthetic side, or trunk rotation, to hold a box level."""
    sock = socket(t_f, P)
    b = body(t_f + taus, P)
    u = np.radians(-70)
    box = b.L_u * np.array([[np.cos(u)], [np.sin(u)]]) + b.L_grip * np.array(
        [[np.cos(u + np.pi / 2)], [np.sin(u + np.pi / 2)]]
    )
    phi_u, phi_f, ok = two_link_ik(box, b.L_u, np.full(taus.size, float(sock.L_tot)))
    d_elbow = 90 - np.degrees(phi_f - phi_u)
    shoulder_width = 0.23 * b.H
    trunk_rot = np.degrees(np.arcsin(np.clip((b.L_grip - sock.L_tot) / shoulder_width, -1, 1)))
    return np.where(ok, d_elbow, np.nan), trunk_rot


def main():
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9))
    t_fit = np.arange(3, 16.01, 0.5)
    for (name, r), c in zip(device_burden(t_fit).items(), [MUTED] + C[:3]):
        ax[0].plot(t_fit, 100 * r, color=c, ls="--" if name == "intact arm" else "-", label=name)
    ax[0].set(
        xlabel="Age at fitting [yr]",
        ylabel="% of elbow strength",
        title="Holding 1 kg, forearm horizontal",
    )
    ax[0].legend(fontsize=8)

    taus = np.arange(0, 4.01, 0.05)
    for t_f, c in zip((4, 8, 12), C):
        d_elbow, rot = bimanual(t_f, taus)
        ax[1].plot(taus, d_elbow, color=c, label=f"fitted at {t_f}")
        ax[2].plot(taus, rot, color=c, label=f"fitted at {t_f}")
    ax[1].set(
        xlabel="Time since fitting [yr]",
        ylabel="degrees",
        title="Two-handed hold: extra elbow extension",
    )
    ax[2].set(
        xlabel="Time since fitting [yr]",
        ylabel="degrees",
        title="...or trunk rotation to stay symmetric",
    )
    for a in ax[1:]:
        a.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "msk.png")


if __name__ == "__main__":
    main()
