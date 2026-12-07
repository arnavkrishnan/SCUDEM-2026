"""Planar lifting tasks: hold, curl, table-to-shelf lift and carry."""

from types import SimpleNamespace

import numpy as np

TASKS = ("hold", "curl", "lift", "carry")
DOWN = -np.pi / 2


def min_jerk(nt):
    tau = np.linspace(0, 1, nt)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    dds = 60 * tau - 180 * tau**2 + 120 * tau**3
    return s, ds, dds


def static(n_age, phi_u, phi_f, m):
    z = np.zeros((n_age, 1))
    return SimpleNamespace(phi=[z + phi_u, z + phi_f], dphi=[z, z], ddphi=[z, z], m_obj=m)


def lift_targets(L_u, L_grip):
    L = L_u + L_grip
    return np.stack([0.45 * L, -0.70 * L]), np.stack([0.65 * L, 0.25 * L])


def two_link_ik(p, L1, L2):
    c = (p[0] ** 2 + p[1] ** 2 - L1**2 - L2**2) / (2 * L1 * L2)
    q2 = np.arccos(np.clip(c, -1, 1))
    phi_u = np.arctan2(p[1], p[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return phi_u, phi_u + q2, np.abs(c) <= 1


def task(name, b, L_pros, P, nt=41):
    """Absolute joint angles and derivatives, shape (n_age, nt), for one task."""
    n = b.t.size
    if name == "hold":
        return static(n, DOWN, 0.0, P.m_obj)
    if name == "carry":
        return static(n, DOWN, DOWN, P.m_carry)

    T = P.T_move
    s, ds, dds = min_jerk(nt)
    if name == "curl":
        q0, q1 = np.radians(10), np.radians(140)
        z = np.zeros((n, nt))
        return SimpleNamespace(
            phi=[z + DOWN, z + DOWN + q0 + (q1 - q0) * s],
            dphi=[z, z + (q1 - q0) * ds / T],
            ddphi=[z, z + (q1 - q0) * dds / T**2],
            m_obj=P.m_obj,
        )
    if name == "lift":
        A, B = lift_targets(b.L_u, b.L_grip)
        p = A[:, :, None] + (B - A)[:, :, None] * s
        phi_u, phi_f, _ = two_link_ik(p, b.L_u[:, None], L_pros[:, None])
        dt = T / (nt - 1)

        def d(x):
            return np.gradient(x, dt, axis=1, edge_order=2)

        return SimpleNamespace(
            phi=[phi_u, phi_f],
            dphi=[d(phi_u), d(phi_f)],
            ddphi=[d(d(phi_u)), d(d(phi_f))],
            m_obj=P.m_obj,
        )
    raise ValueError(name)
