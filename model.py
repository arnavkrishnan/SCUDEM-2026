"""Socket performance over growth: interface pressures, slip, joint loads and service life."""

from types import SimpleNamespace

import numpy as np

from growth import body
from mechanics import chain, contact, tissue_p, wrench
from tasks import TASKS, task

CRITERIA = ("tight", "peak", "end", "slip", "length")
LABELS = {
    "tight": "sustained wall pressure",
    "peak": "peak wall pressure in a task",
    "end": "distal end pressure",
    "slip": "suspension slip",
    "length": "arm-length mismatch",
}


def run_task(name, b, sock, P, nt=41):
    """Inverse dynamics and socket contact for one task at every age in b."""
    n = b.t.size
    L_pros = np.broadcast_to(sock.L_tot, (n,))
    k = task(name, b, L_pros, P, nt)
    m = k.phi[0].shape[1]

    def rep(x):
        return np.repeat(np.broadcast_to(x, (n,)), m)

    def flat(xs):
        return [x.ravel() for x in xs]

    def per_age(x):
        return x.reshape(n, m).max(1)

    kin = chain(flat(k.phi), flat(k.dphi), flat(k.ddphi), [rep(b.L_u), rep(L_pros)])
    resid = (1, rep(0.45 * b.l_res), rep(b.m_res), rep(b.m_res * (0.29 * b.l_res) ** 2))
    device = (1, rep(sock.s_dev), rep(sock.m_dev), rep(sock.I_dev))
    obj = (1, rep(L_pros), k.m_obj, 0.0)

    F, M = wrench(kin, [device, obj], kin.J[1])
    F_ax = F[0] * kin.e[1][0] + F[1] * kin.e[1][1]
    F_perp = F[0] * kin.n[1][0] + F[1] * kin.n[1][1]
    _, tau_e = wrench(kin, [resid, device, obj], kin.J[1])

    delta = rep(b.R - sock.R_s)
    ell = rep(np.minimum(b.l_res, sock.D))
    c = contact(delta, rep(b.h_t), P.E_t, P.b_t, rep(b.R), ell, F_perp, M)

    gap = rep(sock.D - b.l_res)
    A_end = np.pi * (0.6 * rep(b.R)) ** 2
    p_end = tissue_p(-gap, P.h_end, P.E_end, P.b_t) + (gap <= 0) * np.maximum(F_ax, 0) / A_end
    friction_load = np.where((F_ax < 0) | (gap > 0), np.abs(F_ax), 0.0)
    slip = friction_load / np.maximum(P.mu * c.N, 1e-9)

    return SimpleNamespace(
        p_peak=per_age(c.p_max),
        p_end=per_age(p_end),
        slip=per_age(slip),
        tau_e=per_age(np.abs(tau_e)),
    )


def evaluate(sock, ages, P, tasks=TASKS, nt=41):
    """Worst-case metrics over the task set for a socket at the given ages."""
    b = body(np.atleast_1d(ages), P)
    runs = {name: run_task(name, b, sock, P, nt) for name in tasks}

    def worst(key):
        return np.max([getattr(r, key) for r in runs.values()], axis=0)

    return SimpleNamespace(
        ages=b.t,
        body=b,
        runs=runs,
        p_fit=tissue_p(b.R - sock.R_s, b.h_t, P.E_t, P.b_t),
        p_peak=worst("p_peak"),
        p_end=worst("p_end"),
        slip=worst("slip"),
        mismatch=b.L_grip - sock.L_tot,
        elbow=worst("tau_e") / (P.resid_strength * P.c_elbow * b.M),
    )


def relative_excess(ev, P):
    return {
        "tight": ev.p_fit / P.p_sus_tol,
        "peak": ev.p_peak / P.p_peak_tol,
        "end": ev.p_end / P.p_end_tol,
        "slip": ev.slip,
        "length": ev.mismatch / P.mismatch_tol,
    }


def service_life(ev, P, t_f):
    """Time from fitting until each criterion first exceeds its tolerance."""
    out = {}
    for key, r in relative_excess(ev, P).items():
        bad = np.flatnonzero(r > 1)
        out[key] = ev.ages[bad[0]] - t_f if bad.size else np.inf
    mode = min(out, key=out.get)
    return out[mode], mode, out
