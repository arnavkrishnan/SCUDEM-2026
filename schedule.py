"""Replace/adjust scheduling by dynamic programming, compared across a virtual cohort."""

from dataclasses import replace

import numpy as np

from growth import socket
from model import evaluate, relative_excess
from params import Params
from plotting import INK, MUTED, RES, C, plt, save

DT = 0.5
VISITS = np.arange(3.0, 18.0, DT)
K, N_ADJ, SUB = VISITS.size, 2, 5
KEEP, ADJUST, REPLACE = 0, 1, 2
LAMBDAS = [1, 3, 10, 30, 100]
SCENARIOS = {
    "clinic nearby": dict(rep=1.0, adj=0.15, visit=0.03),
    "remote area": dict(rep=1.5, adj=0.5, visit=0.4),
}


def harm_rate(ev, P):
    r = np.array(list(relative_excess(ev, P).values()))
    return np.sum((np.minimum(r, 4.0) - 1).clip(0) ** 2, axis=0), r.max(0)


def tables(P):
    """Harm H[k, j, a] over interval k and worst ratio R[k, j, a] at visit k, for a socket
    made at visit j with a adjustments."""
    H = np.full((K, K, N_ADJ + 1), np.inf)
    R = np.full((K, K, N_ADJ + 1), np.inf)
    sub = (np.arange(SUB) + 0.5) / SUB * DT
    for j in range(K):
        ks = np.arange(j, K)
        ages = np.concatenate([VISITS[ks, None], VISITS[ks, None] + sub], axis=1).ravel()
        for a in range(N_ADJ + 1):
            ev = evaluate(socket(VISITS[j], P, a), ages, P, tasks=("hold", "carry"))
            h, rmax = harm_rate(ev, P)
            h, rmax = h.reshape(ks.size, SUB + 1), rmax.reshape(ks.size, SUB + 1)
            H[ks, j, a] = h[:, 1:].mean(1) * DT
            R[ks, j, a] = rmax[:, 0]
    return H, R


def dp(H, cost, lam):
    """Optimal action table act[k, j, a] minimising cost + lam * harm."""
    V = np.zeros((K, N_ADJ + 1))
    act = np.zeros((K, K, N_ADJ + 1), int)
    for k in range(K - 1, -1, -1):
        keep = lam * H[k] + V
        adj = np.full_like(keep, np.inf)
        adj[:, :-1] = cost["adj"] + lam * H[k][:, 1:] + V[:, 1:]
        rep = cost["rep"] + lam * H[k, k, 0] + V[k, 0]
        Q = np.stack([keep, adj, np.full_like(keep, rep)])
        act[k] = Q.argmin(0)
        V = Q.min(0)
    return act


def simulate(H, cost, decide):
    """Run a policy decide(k, j, a) -> action and return (cost, harm, events)."""
    j, a, c, harm, events = None, 0, 0.0, 0.0, []
    for k in range(K):
        action = REPLACE if j is None else decide(k, j, a)
        if action == ADJUST and a < N_ADJ:
            a, c = a + 1, c + cost["adj"]
            events.append((VISITS[k], "adjust"))
        elif action == REPLACE:
            j, a, c = k, 0, c + cost["rep"]
            events.append((VISITS[k], "replace"))
        harm += H[k, j, a]
    return c, harm, events


def dp_policy(acts):
    return lambda k, j, a: acts[k, j, a]


def fixed_policy(m, offsets=()):
    return lambda k, j, a: REPLACE if k - j >= m else (ADJUST if k - j in offsets else KEEP)


def monitor_policy(R, f):
    def rule(k, j, a):
        if R[k, j, a] < f:
            return KEEP
        if a < N_ADJ and R[k, j, a + 1] < f:
            return ADJUST
        return REPLACE if R[k, k, 0] < R[k, j, a] else KEEP

    return rule


def schedule_policy(seq):
    actions = {"adjust": ADJUST, "replace": REPLACE}
    return lambda k, j, a: actions.get(seq.get(VISITS[k]), KEEP)


def policies(H, R, cost, median_seqs):
    out = {}
    for m in (2, 3, 4, 5, 6):
        offsets = {round(m * i / 3) for i in (1, 2)} - {0}
        out[f"replace every {m * DT:g} yr"] = simulate(H, cost, fixed_policy(m))
        out[f"replace every {m * DT:g} yr + adjust"] = simulate(H, cost, fixed_policy(m, offsets))
    for f in (0.6, 0.7, 0.8, 0.9, 1.0):
        c, h, ev = simulate(H, cost, monitor_policy(R, f))
        out[f"monitor, act at {f:.0%}"] = (c + cost["visit"] * (K - 1), h, ev)
    for lam, seq in zip(LAMBDAS, median_seqs):
        out[f"median-child DP, lambda={lam:g}"] = simulate(H, cost, schedule_policy(seq))
        out[f"clairvoyant DP, lambda={lam:g}"] = simulate(H, cost, dp_policy(dp(H, cost, lam)))
    return out


def cohort(n, seed=1):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        yield replace(
            Params(),
            sex=int(rng.integers(1, 3)),
            d_theta=rng.normal(0, 1.0),
            h1_scale=rng.normal(1, 0.035),
            mass_scale=np.exp(rng.normal(0, 0.12)),
            rho=rng.uniform(0.35, 0.7),
            E_t=60e3 * np.exp(rng.normal(0, 0.25)),
        )


def plot_tradeoff(a, scen, res):
    families = [
        ("replace every", "yr", C[0], "o", "fixed interval"),
        ("replace every", "+ adjust", C[1], "s", "fixed interval + adjust"),
        ("monitor", "", C[2], "^", "monitor every 6 months"),
        ("median-child DP", "", C[3], "D", "DP schedule (median child)"),
        ("clairvoyant DP", "", C[6], "*", "DP with perfect knowledge"),
    ]
    for prefix, must, color, mk, label in families:
        pts = np.array(
            [
                v
                for k, v in res.items()
                if k.startswith(prefix) and must in k and not (must == "yr" and "adjust" in k)
            ]
        )
        pts = pts[np.argsort(pts[:, 0])]
        lw = 0 if must == "+ adjust" else 1.2
        a.plot(pts[:, 0], pts[:, 1], marker=mk, color=color, ms=6, label=label, lw=lw)
    a.set(
        yscale="log",
        xlabel="Mean cost (1 = one new socket)",
        ylabel="Mean harm [excess² · yr]",
        title=scen.capitalize(),
    )


def plot_timeline(a, median_H):
    cost = SCENARIOS["clinic nearby"]
    rows = [("replace every 1.5 yr", fixed_policy(3))]
    rows += [(f"DP, lambda={lam}", dp_policy(dp(median_H, cost, lam))) for lam in (3, 30)]
    for i, (name, rule) in enumerate(rows):
        c, h, ev = simulate(median_H, cost, rule)
        a.hlines(i, 3, 18, color="#e4e3df", lw=6)
        for t, e in ev:
            if e == "replace":
                a.plot(t, i, "o", color=INK, ms=9, mew=2)
            else:
                a.plot(t, i, "|", color=C[1], ms=14, mew=2)
        a.text(18.2, i, f"cost {c:.1f}, harm {h:.2f}", va="center", fontsize=8, color=MUTED)
    a.set(
        yticks=range(len(rows)),
        yticklabels=[r[0] for r in rows],
        xlim=(2.5, 22),
        xlabel="Age [yr]",
        title="Median boy: ● replace, | adjust",
    )
    a.grid(axis="y", visible=False)


def main(n_children=150):
    median_H, _ = tables(Params())
    children = [tables(P) for P in cohort(n_children)]
    print(f"built harm tables for {n_children} children")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    summary = {}
    for a, (scen, cost) in zip(ax[:2], SCENARIOS.items()):
        median_seqs = [
            dict(simulate(median_H, cost, dp_policy(dp(median_H, cost, lam)))[2]) for lam in LAMBDAS
        ]
        res = {}
        for H, R in children:
            for name, (c, h, _) in policies(H, R, cost, median_seqs).items():
                res.setdefault(name, []).append((c, h))
        summary[scen] = {k: np.mean(v, axis=0) for k, v in res.items()}
        plot_tradeoff(a, scen, summary[scen])
    ax[0].legend(fontsize=8)
    plot_timeline(ax[2], median_H)
    fig.tight_layout()
    save(fig, "schedule.png")

    RES.mkdir(exist_ok=True)
    with open(RES / "schedule.csv", "w") as f:
        f.write("scenario,policy,mean_cost,mean_harm\n")
        for scen, res in summary.items():
            for name, (c, h) in res.items():
                f.write(f"{scen},{name},{c:.3f},{h:.4f}\n")
    print("wrote", RES / "schedule.csv")


if __name__ == "__main__":
    main()
