"""Individual growth curves from the Berkeley Growth Study, and Bayesian forecasting.

Each child's heights (ages 2-18) are fitted with Preece-Baines model 1. The fitted
parameters, in the unconstrained coordinates
    z = (h1, log(h1 - h_theta), log s0, log s1, theta),
give a per-sex population distribution (multivariate normal). A new child's curve is then
forecast from whatever heights have been measured so far: the posterior over z is the
prior times a Gaussian likelihood, approximated by a Laplace (Gaussian) fit around the MAP.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares

from growth import pb1, pb1_fit

HERE = Path(__file__).parent

AGE_MIN = 2.0


def load():
    """{child: (sex, ages [yr], heights [m])} for the 93 Berkeley children."""
    a = np.genfromtxt(HERE / "data/berkeley_growth.csv", delimiter=",", skip_header=1, dtype=str)
    out = {}
    for c in dict.fromkeys(a[:, 0]):
        r = a[a[:, 0] == c]
        out[c] = (int(r[0, 1]), r[:, 2].astype(float), r[:, 3].astype(float) / 100)
    return out


def to_pb(z):
    h1, lg, ls0, ls1, th = z
    return h1, h1 - np.exp(lg), np.exp(ls0), np.exp(ls1), th


def to_z(p):
    h1, hth, s0, s1, th = p
    return np.array([h1, np.log(h1 - hth), np.log(s0), np.log(s1), th])


def fit(ages, h):
    """Least-squares Preece-Baines fit on ages >= AGE_MIN. Returns (z, rms [m])."""
    m = ages >= AGE_MIN
    z0 = to_z(pb1_fit(1) if h[-1] > 1.70 else pb1_fit(2))
    r = least_squares(lambda z: pb1(ages[m], *to_pb(z)) - h[m], z0)
    return r.x, np.sqrt(np.mean(r.fun**2))


def truth_curve(ages, h):
    """The child's actual growth: a monotone interpolation of the measurements, held
    constant outside the measured ages (growth has essentially stopped by 18)."""
    f = PchipInterpolator(ages, h)
    return lambda t: f(np.clip(t, ages[0], ages[-1]))


class Population:
    def __init__(self, fits, sex, exclude=None):
        Z = np.array([z for c, (s, z, _) in fits.items() if s == sex and c != exclude])
        self.mu, self.cov = Z.mean(0), np.cov(Z.T)
        self.Linv = np.linalg.inv(np.linalg.cholesky(self.cov))

    def posterior(self, ages, h, sigma):
        """Laplace posterior (mean, covariance) of z given heights h [m] at ages."""

        def res(z):
            return np.concatenate([(pb1(ages, *to_pb(z)) - h) / sigma, self.Linv @ (z - self.mu)])

        r = least_squares(res, self.mu)
        J = r.jac
        return r.x, np.linalg.inv(J.T @ J)

    def sample(self, mean, cov, n, rng):
        return rng.multivariate_normal(mean, cov, n)


def fit_all():
    data = load()
    fits = {}
    for c, (s, a, h) in data.items():
        z, rms = fit(a, h)
        fits[c] = (s, z, rms)
    return data, fits
