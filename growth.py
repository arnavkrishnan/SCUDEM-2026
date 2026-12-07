"""Child and residual-limb growth (Preece-Baines model 1 fitted to CDC data) and socket geometry."""

from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import curve_fit

DATA = Path(__file__).parent / "data"
H_REF = 1.76

F_UPPER, F_FOREARM, F_HAND, F_TRUNK = 0.186, 0.146, 0.108, 0.288
M_UPPER, M_FOREARM, M_HAND = 0.028, 0.016, 0.006
M_TRUNK = 0.678 - 0.050
COM_UPPER, COM_TRUNK = 0.436, 0.6
K_UPPER = 0.322


def cdc(name, sex):
    """Age [yr] and median value from a CDC LMS table."""
    a = np.genfromtxt(DATA / f"{name}.csv", delimiter=",", skip_header=1, usecols=(0, 1, 9))
    a = a[~np.isnan(a).any(axis=1) & (a[:, 0] == sex)]
    return a[:, 1] / 12, a[:, 2]


def pb1(t, h1, h_theta, s0, s1, theta):
    return h1 - 2 * (h1 - h_theta) / (np.exp(s0 * (t - theta)) + np.exp(s1 * (t - theta)))


@lru_cache
def pb1_fit(sex):
    t, h = cdc("statage", sex)
    p0 = (1.76, 1.64, 0.1, 1.2, 14.0) if sex == 1 else (1.63, 1.53, 0.1, 1.2, 12.0)
    popt, _ = curve_fit(pb1, t, h / 100, p0=p0, maxfev=20000)
    return tuple(popt)


@lru_cache
def bmi_table(sex):
    t, h = cdc("statage", sex)
    tw, w = cdc("wtage", sex)
    return t, np.interp(t, tw, w) / (h / 100) ** 2


@lru_cache
def adult_size():
    _, w = cdc("wtage", 1)
    _, h = cdc("statage", 1)
    return w[-1], h[-1] / 100


def height(t, P):
    if P.height_fn is not None:
        return P.height_fn(t)
    h1, h_th, s0, s1, th = pb1_fit(P.sex)
    return pb1(t, h1 * P.h1_scale, h_th * P.h1_scale, s0, s1, th + P.d_theta)


def height_velocity(t, P):
    if P.height_fn is not None:
        return (P.height_fn(t + 1e-3) - P.height_fn(t - 1e-3)) / 2e-3
    h1, _, s0, s1, th = pb1_fit(P.sex)
    h1, th = h1 * P.h1_scale, th + P.d_theta
    a, b = s0 * (t - th), s1 * (t - th)
    s = (s0 * np.exp(a) + s1 * np.exp(b)) / (np.exp(a) + np.exp(b))
    return s * (h1 - height(t, P))


def mass(t, P):
    tb, bmi = bmi_table(P.sex)
    return P.mass_scale * np.interp(t - P.d_theta, tb, bmi) * height(t, P) ** 2


def body(t, P):
    """Body segment and residual-limb geometry at age(s) t."""
    t = np.asarray(t, float)
    H, M = height(t, P), mass(t, P)
    scale = H * (H / H_REF) ** (P.beta - 1)
    L_f, L_h = F_FOREARM * scale, F_HAND * scale
    M_ad, H_ad = adult_size()
    R = P.R_adult * (M / M_ad) ** P.girth_alpha * (H / H_ad) ** P.girth_beta
    return SimpleNamespace(
        t=t,
        H=H,
        M=M,
        L_u=F_UPPER * scale,
        L_f=L_f,
        L_h=L_h,
        L_t=F_TRUNK * H,
        L_grip=L_f + 0.5 * L_h,
        l_res=P.rho * L_f + P.overgrowth * np.maximum(t - 3.0, 0),
        R=R,
        h_t=P.tissue_frac * R,
        m_u=M_UPPER * M,
        m_res=P.rho * M_FOREARM * M,
        m_t=M_TRUNK * M,
        m_f=M_FOREARM * M,
        m_h=M_HAND * M,
    )


def socket(t_f, P, n_adj=0):
    """Socket and device made at age t_f after n_adj liner adjustments."""
    b = body(t_f, P)
    D = b.l_res + P.g0
    L_p = b.L_grip - D
    m_dev = P.m_dev_min + P.dev_mass_factor * ((1 - P.rho) * b.m_f + b.m_h)
    return SimpleNamespace(
        t_f=t_f,
        R_s=(1 - P.eps0) * b.R + n_adj * P.adj_dr,
        D=D + n_adj * P.adj_dz,
        L_tot=b.L_grip,
        m_dev=m_dev,
        s_dev=D + 0.6 * L_p,
        I_dev=m_dev * (0.3 * L_p) ** 2,
    )
