"""Checks of the model's building blocks."""

import numpy as np
from scipy.integrate import solve_ivp

from growth import body, height, pb1_fit, socket
from mechanics import WQ, XI, chain, contact, tissue_p, wrench
from model import evaluate
from params import G, Params

P = Params()


def test_pb1_solves_growth_ode():
    h1, _, s0, s1, th = pb1_fit(1)

    def s(t):
        a, b = s0 * (t - th), s1 * (t - th)
        return (s0 * np.exp(a) + s1 * np.exp(b)) / (np.exp(a) + np.exp(b))

    t = np.linspace(2, 20, 50)
    sol = solve_ivp(
        lambda t, H: s(t) * (h1 - H),
        (2, 20),
        [height(2.0, P)],
        t_eval=t,
        rtol=1e-10,
        atol=1e-12,
    )
    assert np.max(np.abs(sol.y[0] - height(t, P))) < 1e-7


def test_contact_linear_limit():
    R, ell, h, E = 0.03, 0.1, 0.012, 60e3
    delta, F, M = 0.3 * h, 2.0, 0.15
    c = contact(np.array([delta]), h, E, 1e-6, R, ell, F, M, profile=True)
    A = np.array([[ell, ell**2 / 2], [ell**2 / 2, ell**3 / 3]])
    a, slope = np.linalg.solve(A, [F, M])
    f = a + slope * ell * XI
    w = 0.5 * np.pi * R
    expected = tissue_p(delta, h, E, 1e-6) + np.abs(f).max() / (2 * w)
    assert abs(c.p_max[0] / expected - 1) < 1e-3


def test_contact_equilibrium_with_liftoff():
    R, ell, h, E, b = 0.027, 0.09, 0.011, 60e3, 4.0
    F, M = np.array([15.0]), np.array([6.0])
    c = contact(np.array([0.001]), h, E, b, R, ell, F, M, profile=True)
    w = 0.5 * np.pi * R
    f = c.p_plus - c.p_minus
    assert c.liftoff[0] > 0
    assert abs((w * ell * WQ * f).sum() / F[0] - 1) < 1e-4
    assert abs((w * ell * WQ * f * c.z).sum() / M[0] - 1) < 1e-4


def test_pendulum_inverse_dynamics():
    phi, dphi, ddphi = np.array([0.3]), np.array([2.0]), np.array([5.0])
    m, s, I = 1.5, 0.2, 0.01
    kin = chain([phi], [dphi], [ddphi], [np.array([0.4])])
    _, M = wrench(kin, [(0, s, m, I)], kin.J[0])
    expected = (I + m * s**2) * ddphi + m * G * s * np.cos(phi)
    assert np.allclose(M, expected)


def test_static_task_loads():
    sock = socket(8.0, P)
    ev = evaluate(sock, [8.0], P, tasks=("hold", "carry"))
    b = ev.body
    tau = G * (b.m_res * 0.45 * b.l_res + sock.m_dev * sock.s_dev + P.m_obj * sock.L_tot)
    assert np.allclose(ev.runs["hold"].tau_e, tau)
    assert ev.p_fit[0] < P.p_sus_tol and ev.p_end[0] < P.p_end_tol and ev.slip[0] < 1


def test_body_scaling():
    b = body(np.array([5.0, 10.0, 15.0]), P)
    assert np.all(np.diff(b.H) > 0)
    assert np.all(np.diff(b.R) > 0)
    assert np.all(np.diff(b.l_res) > 0)


def run():
    for name, fn in globals().items():
        if name.startswith("test_"):
            fn()
            print("ok", name)


if __name__ == "__main__":
    run()
