"""Figure 1: connectivity motifs and single-neuron timescales.

Rows: (a) spatial locality, (b) transitivity, (c) reciprocity.
Columns: two sketches (fig1_sketches.py) | exact single-unit and population
autocorrelations, with simulations (circles; data/simulations_fig1.npz from
simulations.py) | effective timescale tau_eff.

Run:  python3 fig1.py   (about 30 s)
Writes figures/fig1.{pdf,png}.
"""
import numpy as np
import matplotlib.pyplot as plt

from figstyle import REF_GREY, save_figure, set_style
from fig1_sketches import ACCENT, DARK, sketch_rows
from model import (LAGS, M_BRANCH, P_SELF, TAU_UNCOUPLED, autocorrelation,
                   integrated_tau, reciprocity, transitivity)
from networks import K_IN, ROWS, figure1_networks, row_labels
from simulations import OUT as SIMULATIONS

DEEP = "#B02A2A"
COLORS = (DEEP, ACCENT, DARK)    # most to least structured network of a row
LAG_SHOWN = 200
AC_FLOOR = 1e-4                  # lower limit of the autocorrelation axes
SIM_LAGS = slice(10, LAG_SHOWN + 1, 15)   # lags with simulation circles


def load_simulations():
    """{network: (simulated AC, standard error)}; {} if not simulated."""
    if not SIMULATIONS["fig1"].exists():
        return {}
    d = np.load(SIMULATIONS["fig1"])
    return {n: (mc, se) for n, mc, se in zip(d["names"], d["mc"], d["se"])}


def draw_acf(ax, names, labels, title, acs, pops, sims, letter):
    ax.plot(LAGS, P_SELF ** LAGS, color=REF_GREY, lw=0.9, ls=(0, (3, 2)))
    ax.text(74, 1.3e-4, "uncoupled", color=REF_GREY, fontsize=7, va="bottom")
    for n in names:                                   # population: all ~ m^t
        ax.plot(LAGS, pops[n], color=DARK, lw=1.0, ls=(0, (1, 1.5)))
    handles = [ax.plot(LAGS, acs[n], color=c)[0] for n, c in zip(names[::-1], COLORS[::-1])][::-1]
    for n, c in zip(names, COLORS):                   # circles where well above the noise
        if n in sims:
            mc, se = sims[n]
            lag = LAGS[SIM_LAGS]
            ok = acs[n][lag] > 10 * se[lag]
            ax.plot(lag[ok], mc[lag][ok], "o", ms=3, mfc="white", mec=c, mew=0.8, zorder=3)
    ax.set_xlim(0, LAG_SHOWN)
    ax.set_yscale("log")
    ax.set_ylim(AC_FLOOR, 1)
    # label below the population line, tilted with it
    x0, x1 = 0.15 * LAG_SHOWN, 0.35 * LAG_SHOWN
    (px0, py0), (px1, py1) = ax.transData.transform([(x0, M_BRANCH ** x0), (x1, M_BRANCH ** x1)])
    ax.text(x0, 0.6 * M_BRANCH ** x0, "population", color=DARK, fontsize=7, va="top",
            ha="left", rotation=np.degrees(np.arctan2(py1 - py0, px1 - px0)),
            rotation_mode="anchor")
    ax.text(0.03 * LAG_SHOWN, 1.5 * AC_FLOOR, f"k = {K_IN}", color=DARK, fontsize=7)
    ax.set_xticks(range(0, LAG_SHOWN + 1, 50))
    ax.set_ylabel("autocorrelation")
    if letter == "c":
        ax.set_xlabel("time lag (steps)")
    legend = dict(title_fontsize=7, alignment="left", handlelength=1.3, labelspacing=0.3,
                  loc="upper right", frameon=True, facecolor="white", framealpha=0.8,
                  edgecolor="none")
    if letter == "a":            # title as text above the legend, legend a bit lower
        ax.legend(handles, labels, bbox_to_anchor=(1, 0.93), **legend)
        ax.text(1, 0.99, title, transform=ax.transAxes, fontsize=7, ha="right", va="top")
    else:
        ax.legend(handles, labels, title=title, **legend)


def draw_tau(ax, taus, labels, ylim, xlabel):
    for x, (tau, c) in enumerate(zip(taus, COLORS)):
        ax.plot(x, tau, "o", color=c, ms=5)
    ax.axhline(TAU_UNCOUPLED, color=REF_GREY, lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(range(len(taus)), labels)
    ax.set_xlim(-0.5, len(taus) - 0.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel(r"$\tau_\mathrm{eff}$ (steps)")
    ax.set_xlabel(xlabel)


def draw_area_inset(ax, ac):
    """tau_eff is the area under the autocorrelation (example: clustered network)."""
    ax.plot(LAGS, P_SELF ** LAGS, color=REF_GREY, lw=0.9, ls=(0, (3, 2)))
    ax.plot(LAGS, ac, color=DEEP)
    ax.fill_between(LAGS, ac, color=DEEP, alpha=0.2, lw=0)
    ax.set(xlim=(0, 60), ylim=(0, 1), xticks=[], yticks=[])
    ax.set_xlabel("time lag", fontsize=7, labelpad=1)
    ax.set_ylabel("AC", fontsize=7, labelpad=1)


def main():
    set_style()
    nets = figure1_networks()
    acs, pops = {}, {}
    for name, W in nets.items():
        acs[name], pops[name] = autocorrelation(W, noise="equal", population=True)
    labels, sims, sketches = row_labels(nets), load_simulations(), sketch_rows()
    taus = {n: integrated_tau(ac) for n, ac in acs.items()}
    ylim = (TAU_UNCOUPLED - 0.5, max(taus.values()) + 0.5)    # shared by all rows

    fig = plt.figure(figsize=(8.4, 6.4))
    gs = fig.add_gridspec(3, 4, width_ratios=[1, 1, 1.15, 0.95], wspace=0.42, hspace=0.38)
    for r, (letter, (names, title)) in enumerate(ROWS.items()):
        ax0 = fig.add_subplot(gs[r, 0])
        sketches[letter][0](ax0)
        sketches[letter][1](fig.add_subplot(gs[r, 1]))
        draw_acf(fig.add_subplot(gs[r, 2]), names, labels[letter], title, acs, pops, sims, letter)
        ax = fig.add_subplot(gs[r, 3])
        draw_tau(ax, [taus[n] for n in names], labels[letter], ylim, title)
        if letter == "a":
            draw_area_inset(ax.inset_axes([0.32, 0.45, 0.68, 0.55]), acs["clustered"])
        ax0.text(-0.08, 1.08, letter, transform=ax0.transAxes, fontsize=11,
                 fontweight="bold", va="bottom", ha="right")
    save_figure(fig, "fig1")
    plt.close(fig)

    print(f"{'network':20s} {'N':>4s} {'reciprocity':>11s} {'transitivity':>12s} {'tau_eff':>8s}")
    for name, W in nets.items():
        print(f"{name:20s} {len(W):4d} {reciprocity(W):11.2f} {transitivity(W):12.2f} "
              f"{taus[name]:8.2f}")
    print(f"{'uncoupled':20s} {'':4s} {'':11s} {'':12s} {TAU_UNCOUPLED:8.2f}")
    print("saved figures/fig1.*")


if __name__ == "__main__":
    main()
