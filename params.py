"""Model parameters. Values marked [assumed] are order-of-magnitude choices that
sensitivity.py varies; the anthropometric values are from the literature."""

from dataclasses import dataclass

G = 9.81


@dataclass(frozen=True)
class Params:
    sex: int = 1  # CDC coding: 1 = male, 2 = female

    # Individual variation around the CDC median child
    d_theta: float = 0.0  # shift in age of the growth spurt [yr]
    h1_scale: float = 1.0  # multiplies the whole height curve
    mass_scale: float = 1.0  # multiplies BMI
    beta: float = 1.0  # segment length ~ H^beta (1 = isometric)
    height_fn: object = None  # an individual height curve t -> H [m]; overrides the CDC fit

    # Residual limb (transradial)
    rho: float = 0.5  # residual length / intact forearm length [assumed]
    R_adult: float = 0.038  # residual-limb radius of a median adult man [m] [assumed]
    tissue_frac: float = 0.4  # soft-tissue thickness / limb radius [assumed]
    girth_alpha: float = 0.5  # limb radius ~ M^alpha H^beta (0.5, -0.5: geometric similarity)
    girth_beta: float = -0.5
    overgrowth: float = 0.0  # extra distal bone growth (acquired amputations) [m/yr]

    # Tissue mechanics: p = E/b (exp(b*strain) - 1)
    E_t: float = 60e3  # wall soft-tissue modulus [Pa] [assumed]
    b_t: float = 4.0  # strain stiffening [assumed]
    h_end: float = 0.008  # distal tissue pad thickness [m] [assumed]
    E_end: float = 60e3  # distal tissue modulus [Pa] [assumed]
    mu: float = 0.5  # skin/liner friction coefficient [assumed]

    # Socket design at fitting
    eps0: float = 0.04  # radial squeeze: socket radius = (1 - eps0) * limb radius
    g0: float = 0.010  # distal clearance [m]
    m_dev_min: float = 0.10  # device mass floor [kg]
    dev_mass_factor: float = 1.0  # device mass / mass of the missing anatomy

    # Each adjustment enlarges the socket
    adj_dr: float = 0.001  # radius gained (about one sock ply) [m]
    adj_dz: float = 0.005  # depth gained [m]

    # Tasks
    m_obj: float = 1.0  # object lifted [kg]
    m_carry: float = 2.0  # bag carried with the arm hanging [kg]
    T_move: float = 1.0  # duration of dynamic movements [s]

    # Tolerances [assumed]
    p_sus_tol: float = 25e3  # sustained wall pressure [Pa]
    p_peak_tol: float = 100e3  # peak wall pressure during a task [Pa]
    p_end_tol: float = 40e3  # distal end pressure [Pa]
    mismatch_tol: float = 0.03  # prosthetic vs intact forearm length [m]

    # Strength per body mass [Nm/kg] [assumed]
    c_elbow: float = 0.8
    c_shoulder: float = 0.9
    c_back: float = 3.0
    resid_strength: float = 0.8  # strength factor on the amputated side
