"""Height fit to CDC data, height velocity and residual-limb growth rates."""

import numpy as np

from growth import body, cdc, height, height_velocity
from params import Params
from plotting import MUTED, SEX_COLOR, SEX_NAME, plt, save


def main():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    t = np.linspace(2, 20, 721)
    for sex in (1, 2):
        P, c = Params(sex=sex), SEX_COLOR[sex]
        ta, h = cdc("statage", sex)
        ax[0].plot(ta[::12], h[::12] / 100, "o", ms=4, color=c, alpha=0.6)
        ax[0].plot(t, height(t, P), color=c, label=f"{SEX_NAME[sex]}: PB1 fit (dots: CDC median)")

        v = height_velocity(t, P) * 100
        ax[1].plot(t, v, color=c, label=SEX_NAME[sex])
        i = np.argmax(np.where(t > 9, v, 0))
        offset = (6, 4) if sex == 1 else (-70, 8)
        ax[1].annotate(
            f"peak {t[i]:.1f} yr",
            (t[i], v[i]),
            offset,
            textcoords="offset points",
            color=MUTED,
            fontsize=9,
        )

        b = body(t, P)
        ax[2].plot(t, 100 * np.gradient(b.R, t) / b.R, color=c, label=f"{SEX_NAME[sex]}: radius")
        ax[2].plot(
            t,
            100 * np.gradient(b.l_res, t) / b.l_res,
            color=c,
            ls="--",
            label=f"{SEX_NAME[sex]}: length",
        )

    ax[0].set(xlabel="Age [yr]", ylabel="Height [m]", title="Height")
    ax[1].set(xlabel="Age [yr]", ylabel="Growth velocity [cm/yr]", title="Height velocity")
    ax[2].set(
        xlabel="Age [yr]", ylabel="Relative growth rate [%/yr]", title="Residual limb growth rate"
    )
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "growth.png")


if __name__ == "__main__":
    main()
