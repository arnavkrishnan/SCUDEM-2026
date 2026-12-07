"""Optimal control of a pressure-limited table-to-shelf lift with trunk, shoulder and elbow."""

import pickle
import sys

import numpy as np
from scipy.optimize import minimize

from growth import COM_TRUNK, COM_UPPER, K_UPPER, body, socket
from mechanics import chain, contact, tissue_p, wrench
from params import Params
from plotting import INK, MUTED, RES, C, plt, save
from tasks import min_jerk, two_link_ik

NT, K = 31, 3
TAU = np.linspace(0, 1, NT)
S, _, _ = min_jerk(NT)
BASIS = np.array([np.sin(np.pi * TAU) ** 2 * TAU**k for k in range(K)])
D1 = np.gradient(np.eye(NT), axis=0)

T_F = 8.0
P_LIFT = Params(m_obj=2.0)
SUMMARY_KEYS = ("effort", "lean", "back", "shoulder", "p_peak", "p_end")


class Lift:
    def __init__(self, t_f, age, P):
        self.P, self.b, self.sock = P, body(np.array([age]), P), socket(t_f, P)
        b, s = self.b, self.sock
        self.L = [b.L_t[0], b.L_u[0], float(s.L_tot)]
        H = b.H[0]
        self.A = np.array([0.30 * H, -0.05 * H])
        self.B = np.array([0.25 * H, 0.33 * H])
        self.strength = b.M[0] * np.array(
            [P.c_back, P.resid_strength * P.c_shoulder, P.resid_strength * P.c_elbow]
        )
        self.bodies = [
            (0, COM_TRUNK * b.L_t[0], b.m_t[0], b.m_t[0] * (0.3 * b.L_t[0]) ** 2),
            (1, COM_UPPER * b.L_u[0], b.m_u[0], b.m_u[0] * (K_UPPER * b.L_u[0]) ** 2),
            (2, 0.45 * b.l_res[0], b.m_res[0], b.m_res[0] * (0.29 * b.l_res[0]) ** 2),
            (2, float(s.s_dev), float(s.m_dev), float(s.I_dev)),
            (2, float(s.L_tot), P.m_obj, 0.0),
        ]

    def angles(self, x):
        a, c, d = x[:3], x[3:6], x[6:].reshape(3, K)
        phi = a[:, None] + (c - a)[:, None] * S + d @ BASIS
        dt = TAU[1] * self.P.T_move
        dphi = phi @ D1.T / dt
        return phi, dphi, dphi @ D1.T / dt

    def hand(self, phi):
        return sum(L * np.array([np.cos(p), np.sin(p)]) for L, p in zip(self.L, phi))

    def evaluate(self, x):
        phi, dphi, ddphi = self.angles(x)
        kin = chain(list(phi), list(dphi), list(ddphi), [np.full(NT, L) for L in self.L])
        tau = np.array(
            [wrench(kin, [bb for bb in self.bodies if bb[0] >= j], kin.J[j])[1] for j in range(3)]
        )
        F, M = wrench(kin, self.bodies[3:], kin.J[2])
        F_ax = F[0] * kin.e[2][0] + F[1] * kin.e[2][1]
        F_perp = F[0] * kin.n[2][0] + F[1] * kin.n[2][1]
        b, s, P = self.b, self.sock, self.P
        c = contact(
            np.full(NT, b.R[0] - s.R_s),
            b.h_t[0],
            P.E_t,
            P.b_t,
            b.R[0],
            min(b.l_res[0], s.D),
            F_perp,
            M,
        )
        gap = s.D - b.l_res[0]
        p_end = tissue_p(-gap, P.h_end, P.E_end, P.b_t) + (gap <= 0) * np.maximum(F_ax, 0) / (
            np.pi * (0.6 * b.R[0]) ** 2
        )
        return phi, tau, c.p_max, p_end

    def effort(self, x):
        _, tau, _, _ = self.evaluate(x)
        return np.mean(np.sum((tau / self.strength[:, None]) ** 2, axis=0))

    def constraints(self, socket_limit=True):
        def eq(x):
            phi, _, _ = self.angles(x)
            ends = [self.hand(phi[:, 0]) - self.A, self.hand(phi[:, -1]) - self.B]
            return np.concatenate(ends) / self.L[1]

        def ineq(x):
            phi, _, p, pe = self.evaluate(x)
            trunk = phi[0]
            shoulder = phi[1] - (phi[0] - np.pi)
            elbow = phi[2] - phi[1]
            g = [
                trunk - np.radians(30),
                np.radians(100) - trunk,
                shoulder + np.radians(40),
                np.radians(170) - shoulder,
                elbow,
                np.radians(150) - elbow,
            ]
            if socket_limit:
                g += [1 - p / self.P.p_peak_tol, 1 - pe / self.P.p_end_tol]
            return np.concatenate(g)

        return [{"type": "eq", "fun": eq}, {"type": "ineq", "fun": ineq}]

    def initial(self, trunk_at_table):
        x = np.zeros(6 + 3 * K)
        for i, (target, trunk) in enumerate(((self.A, trunk_at_table), (self.B, np.radians(90)))):
            shoulder = self.L[0] * np.array([np.cos(trunk), np.sin(trunk)])
            u, f, _ = two_link_ik(target - shoulder, self.L[1], self.L[2])
            x[3 * i : 3 * i + 3] = trunk, u, f
        return x

    def initials(self):
        return [self.initial(np.radians(a)) for a in (40, 55, 70, 85)]

    def solve(self, socket_limit=True, starts=()):
        best = None
        for x0 in [*self.initials(), *starts]:
            r = minimize(
                self.effort,
                x0,
                method="SLSQP",
                constraints=self.constraints(socket_limit),
                options={"maxiter": 400, "ftol": 1e-9},
            )
            if r.success and (best is None or r.fun < best.fun):
                best = r
        return best

    def min_pressure_ratio(self, starts=()):
        """Smallest achievable max(pressure / tolerance) over all kinematically valid lifts."""

        def ratio(x):
            _, _, p, pe = self.evaluate(x)
            return np.concatenate([p / self.P.p_peak_tol, pe / self.P.p_end_tol])

        cons = [
            {"type": c["type"], "fun": (lambda y, f=c["fun"]: f(y[:-1]))}
            for c in self.constraints(socket_limit=False)
        ]
        cons.append({"type": "ineq", "fun": lambda y: y[-1] - ratio(y[:-1])})
        best = np.inf
        for x0 in [*self.initials(), *starts]:
            y0 = np.append(x0, ratio(x0).max())
            r = minimize(
                lambda y: y[-1],
                y0,
                method="SLSQP",
                constraints=cons,
                options={"maxiter": 400, "ftol": 1e-10},
            )
            if r.success:
                best = min(best, r.x[-1])
        return best


def summary(lift, r):
    phi, torque, p, pe = lift.evaluate(r.x)
    return dict(
        effort=r.fun,
        lean=90 - np.degrees(phi[0].min()),
        back=np.abs(torque[0]).max() / lift.strength[0],
        shoulder=np.abs(torque[1]).max() / lift.strength[1],
        p_peak=p.max(),
        p_end=pe.max(),
    )


def study(t_f=T_F, P=P_LIFT, taus=np.arange(0, 5.01, 0.5)):
    """Outgrown socket vs a fresh socket at the same age, solved in two multi-start passes."""
    lifts = [(Lift(t_f, t_f + tau, P), Lift(t_f + tau, t_f + tau, P)) for tau in taus]
    best = [[None, None] for _ in taus]
    for sweep in range(2):
        pool = [r.x for pair in best for r in pair if r is not None]
        for i, pair in enumerate(lifts):
            for j, lift in enumerate(pair):
                if sweep:
                    starts = pool
                else:
                    starts = [best[i - 1][j].x] if i and best[i - 1][j] else []
                r = lift.solve(starts=starts)
                if r is not None and (best[i][j] is None or r.fun < best[i][j].fun):
                    best[i][j] = r

    rows, sols = [], {}
    pool = [r.x for pair in best for r in pair if r is not None]
    for tau, (old, new), (r_old, r_new) in zip(taus, lifts, best):
        row = dict(tau=tau, feasible=r_old is not None, new=summary(new, r_new))
        if r_old is not None:
            row["old"] = summary(old, r_old)
        else:
            row["best_ratio"] = old.min_pressure_ratio(starts=pool)
        rows.append(row)
        sols[tau] = (None if r_old is None else r_old.x, r_new.x)
        print(f"tau={tau:.1f} feasible={row['feasible']}")
    return rows, sols


def posture(ax, lift, x, color, label):
    phi, _, _ = lift.angles(x)
    for i in (0, NT - 1):
        segments = [L * np.array([np.cos(p), np.sin(p)]) for L, p in zip(lift.L, phi[:, i])]
        pts = np.cumsum([np.zeros(2), *segments], axis=0)
        ax.plot(
            pts[:, 0], pts[:, 1], marker="o", color=color, ms=3, label=label if i == 0 else None
        )
    ax.plot(*lift.A, "s", color=INK, ms=5)
    ax.plot(*lift.B, "s", color=INK, ms=5)


def load_or_solve():
    cache = RES / "optimal_lift.pkl"
    if cache.exists() and "--recompute" not in sys.argv:
        return pickle.loads(cache.read_bytes())
    rows, sols = study()
    RES.mkdir(exist_ok=True)
    cache.write_bytes(pickle.dumps((rows, sols)))
    return rows, sols


def main():
    rows, sols = load_or_solve()
    taus = np.array([r["tau"] for r in rows])
    feas = np.array([r["feasible"] for r in rows])
    last = taus[feas][-1]

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    x_old, x_new = sols[last]
    posture(ax[0], Lift(T_F + last, T_F + last, P_LIFT), x_new, MUTED, "fresh socket")
    posture(ax[0], Lift(T_F, T_F + last, P_LIFT), x_old, C[0], f"socket made {last:g} yr earlier")
    ax[0].plot(0, 0, "^", color=INK, ms=7)
    ax[0].set(
        aspect="equal", xticks=[], yticks=[], title=f"Start and end postures, age {T_F + last:g}"
    )
    ax[0].legend(fontsize=8, loc="lower left")

    panels = (
        (ax[1], "lean", 1, "degrees", "Maximum trunk lean"),
        (ax[2], "back", 100, "% of back strength", "Peak low-back moment"),
    )
    for a, key, scale, ylabel, title in panels:
        a.plot(taus, [scale * r["new"][key] for r in rows], "--", color=MUTED, label="fresh socket")
        a.plot(
            taus[feas],
            [scale * r["old"][key] for r in rows if r["feasible"]],
            "-o",
            color=C[0],
            ms=4,
            label=f"socket made at {T_F:g}",
        )
        a.set(xlabel="Time since fitting [yr]", ylabel=ylabel, title=title)
        a.legend(fontsize=8, loc="best")
        if not feas.all():
            t0 = taus[~feas][0]
            a.axvspan(t0 - 0.25, taus[-1] + 0.1, color="#e4e3df", zorder=0)
            a.text(
                t0 - 0.2,
                a.get_ylim()[1],
                " no lift within\n pressure limits",
                fontsize=8,
                color=MUTED,
                va="top",
            )
    fig.suptitle(
        f"Boy fitted at {T_F:g} lifting {P_LIFT.m_obj:g} kg from a table to a shelf "
        "(optimal control, pressure-limited)"
    )
    fig.tight_layout()
    save(fig, "optimal_lift.png")

    RES.mkdir(exist_ok=True)
    with open(RES / "optimal_lift.csv", "w") as f:
        header = ["tau", "feasible", "best_ratio"]
        header += [f"old_{k}" for k in SUMMARY_KEYS] + [f"new_{k}" for k in SUMMARY_KEYS]
        f.write(",".join(header) + "\n")
        for r in rows:
            old = [f"{r['old'][k]:.4g}" for k in SUMMARY_KEYS] if r["feasible"] else [""] * 6
            new = [f"{r['new'][k]:.4g}" for k in SUMMARY_KEYS]
            f.write(
                ",".join(
                    [str(r["tau"]), str(r["feasible"]), str(r.get("best_ratio", "")), *old, *new]
                )
                + "\n"
            )
    print("wrote", RES / "optimal_lift.csv")


if __name__ == "__main__":
    main()
