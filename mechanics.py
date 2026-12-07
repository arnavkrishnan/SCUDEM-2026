"""Planar chain inverse dynamics and the nonlinear Winkler socket contact model."""

from types import SimpleNamespace

import numpy as np

from params import G

NZ = 41
XI = np.linspace(0, 1, NZ)
WQ = np.full(NZ, 1.0 / (NZ - 1))
WQ[[0, -1]] *= 0.5


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def chain(phi, dphi, ddphi, lengths, base=None):
    """Joint positions, accelerations and link frames of a serial planar chain."""
    N = np.shape(phi[0])
    J = [np.zeros((2,) + N) if base is None else np.broadcast_to(base, (2,) + N)]
    aJ = [np.zeros((2,) + N)]
    e, n = [], []
    for k in range(len(phi)):
        e.append(np.array([np.cos(phi[k]), np.sin(phi[k])]))
        n.append(np.array([-np.sin(phi[k]), np.cos(phi[k])]))
        J.append(J[k] + lengths[k] * e[k])
        aJ.append(aJ[k] + lengths[k] * (ddphi[k] * n[k] - dphi[k] ** 2 * e[k]))
    return SimpleNamespace(J=J, aJ=aJ, e=e, n=n, dphi=dphi, ddphi=ddphi)


def wrench(kin, bodies, O):
    """Force and moment about O needed to move `bodies`, given as (link, offset, mass, inertia)."""
    F, M = 0.0, 0.0
    for k, s, m, I in bodies:
        r = kin.J[k] + s * kin.e[k]
        a = kin.aJ[k] + s * (kin.ddphi[k] * kin.n[k] - kin.dphi[k] ** 2 * kin.e[k])
        f = m * np.stack([a[0], a[1] + G])
        F = F + f
        M = M + cross(r - O, f) + I * kin.ddphi[k]
    return F, M


def tissue_p(x, h, E, b):
    e = np.minimum(b * np.maximum(x, 0) / h, 40.0)
    return np.where(x > 0, E / b * np.expm1(e), 0.0)


def tissue_k(x, h, E, b):
    e = np.minimum(b * np.maximum(x, 0) / h, 40.0)
    return np.where(x > 0, E / h * np.exp(e), 0.0)


def contact(delta, h, E, b, R, ell, F_perp, M, profile=False):
    """Socket displacement v(z) = v0 + psi z balancing F_perp and M (Newton's method)."""
    delta, h, E, b, R, ell, F_perp, M = np.broadcast_arrays(
        *[np.asarray(x, float) for x in (delta, h, E, b, R, ell, F_perp, M)]
    )
    w = 0.5 * np.pi * R
    z = ell[:, None] * XI
    wz = (w * ell)[:, None] * WQ
    d, hh, EE, bb = (x[:, None] for x in (delta, h, E, b))
    k_reg = 1e-4 * E[:, None] / hh

    k0 = 2 * tissue_k(np.maximum(delta, 0.05 * h), h, E, b) * w
    A11, A12, A22 = k0 * ell, k0 * ell**2 / 2, k0 * ell**3 / 3
    det = A11 * A22 - A12**2
    v0 = -(A22 * F_perp - A12 * M) / det
    psi = -(-A12 * F_perp + A11 * M) / det

    for _ in range(60):
        v = v0[:, None] + psi[:, None] * z
        f = tissue_p(d - v, hh, EE, bb) - tissue_p(d + v, hh, EE, bb) - 2 * k_reg * v
        r1 = (wz * f).sum(1) - F_perp
        r2 = (wz * f * z).sum(1) - M
        g = tissue_k(d - v, hh, EE, bb) + tissue_k(d + v, hh, EE, bb) + 2 * k_reg
        J11, J12, J22 = (wz * g).sum(1), (wz * g * z).sum(1), (wz * g * z * z).sum(1)
        det = J11 * J22 - J12**2
        dv0 = (J22 * r1 - J12 * r2) / det
        dpsi = (-J12 * r1 + J11 * r2) / det
        step = np.maximum(np.abs(dv0), np.abs(dv0 + dpsi * ell)) / (0.25 * h)
        lam = 1 / np.maximum(1, step)
        v0, psi = v0 + lam * dv0, psi + lam * dpsi
        scale = np.abs(F_perp) + np.abs(M) / np.maximum(ell, 1e-9) + 1e-6
        if np.all((np.abs(r1) + np.abs(r2) / ell) < 1e-7 * scale):
            break

    v = v0[:, None] + psi[:, None] * z
    p_plus, p_minus = tissue_p(d - v, hh, EE, bb), tissue_p(d + v, hh, EE, bb)
    out = SimpleNamespace(
        p_max=np.maximum(p_plus, p_minus).max(1),
        liftoff=((p_plus <= 0) | (p_minus <= 0)).mean(1),
        N=np.pi * R * ell * ((p_plus + p_minus) * WQ).sum(1),
    )
    if profile:
        out.z, out.p_plus, out.p_minus = z, p_plus, p_minus
    return out
