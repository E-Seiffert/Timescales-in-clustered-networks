"""Figure 2: grown cultures on flat and striped substrates.

(a) example axons; (b) R90, reciprocity and transitivity against the mean axon
length, dense and sparse plating; (c) sparse example networks of the compared
pair; (d) their simulated activity at weak drive (windows chosen to contain
large events); (e) single-unit autocorrelations; (f) tau_eff of the sparse
cultures and their rewired controls.

Run:  python3 fig2.py   (a few seconds; needs data/growth_analysis.npz and,
      for the circles in (e), data/simulations_{sparse,dense}.npz)
Writes figures/fig2.{pdf,png}.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

from figstyle import REF_GREY, save_figure, set_style
from growth_analysis import DATA
from growth_model import W_HIGH, W_LOW, stripe
from model import P_SELF, TAU_UNCOUPLED, integrated_tau, simulate
from simulations import OUT as SIMULATIONS

COLOR = {"flat": "#E8962E", "tracks": "#2F6DA8"}
DOT = "#B8B8B8"
RADIUS = 1.5                     # culture radius (mm)
LAG_SHOWN = 200
DENSE = (0, (4, 1.5))            # line style of the densely plated cultures
RASTER_P_EXT = 1e-4              # weak drive: activity with pauses
RASTER_STEPS = 3000              # steps shown
RASTER_START = {"flat": 124500, "tracks": 0}     # windows with large events
RASTER_SEED = 7
XLIM = (-0.05, 2 * RADIUS + 0.1)         # culture panels (mm), room for the scale bar
YLIM = (-0.06, 2 * RADIUS + 0.05)
FIG_W, FIG_H = 7.1, 4.3          # figure size (inches)
CIRCLE_W = 0.153                 # width of every culture panel (fraction of figure width)
RASTER_H = 0.15                  # height of the rasters (fraction of figure height)
CIRCLE_X = 0.025                 # left edge of the flat column (fraction of figure width)
CIRCLE_GAP = 0.04                # gap between the flat and tracks columns


def draw_culture(ax, s, title):
    """Outline of one culture with the scale bar; high stripes shaded."""
    circle = Circle((RADIUS, RADIUS), RADIUS, fc="none", ec="#808080", lw=0.6)
    ax.add_patch(circle)
    if s == "tracks":
        for left in np.arange(W_LOW, 2 * RADIUS, W_LOW + W_HIGH):
            ax.axvspan(left, left + W_HIGH, color="#E4E4E4", lw=0).set_clip_path(circle)
    ax.set_aspect("equal")
    ax.set_xlim(XLIM)
    ax.set_ylim(YLIM)
    ax.axis("off")
    ax.plot([2 * RADIUS + 0.1 - 1, 2 * RADIUS + 0.1], [0, 0], color="k", lw=1)   # bottom-right corner
    ax.text(2 * RADIUS + 0.1, 0.04, "1 mm", ha="right", va="bottom", fontsize=6)
    ax.set_title(title, color=COLOR[s], pad=2)


def draw_growth(ax, d, s):
    draw_culture(ax, s, s)
    ax.scatter(d[f"{s}_illus_x"], d[f"{s}_illus_y"], s=0.4, color=DOT, lw=0)
    n_paths = sum(key.startswith(f"{s}_illus_path") for key in d.files)
    for n in range(n_paths):
        path = d[f"{s}_illus_path{n}"]
        ax.plot(*path.T, color=COLOR[s], lw=0.9)
        ax.plot(*path[0], "o", color=COLOR[s], ms=2.5, mec="k", mew=0.4)


def draw_sparse(ax, d, s):
    draw_culture(ax, s, "")
    x, y = d[f"{s}_example_x"], d[f"{s}_example_y"]
    tgt, src = d[f"{s}_example_tgt"], d[f"{s}_example_src"]
    pairs = set(zip(src, tgt))
    reciprocal = np.array([(b, a) in pairs for a, b in zip(src, tgt)])
    for mask, color, lw in ((~reciprocal, "#9A9A9A", 0.25), (reciprocal, COLOR[s], 0.6)):
        ax.add_collection(LineCollection(
            np.stack([np.c_[x[src[mask]], y[src[mask]]],
                      np.c_[x[tgt[mask]], y[tgt[mask]]]], 1), colors=color, lw=lw))
    sel = d[f"{s}_example_sparse"]
    ax.scatter(x[sel], y[sel], s=2, color="k", lw=0, zorder=3)


def example_network(d, s):
    """Sparse example network (W[target, source]) of a substrate."""
    sel = d[f"{s}_example_sparse"]
    pos = {g: i for i, g in enumerate(sel)}
    W = np.zeros((len(sel), len(sel)), bool)
    W[[pos[t] for t in d[f"{s}_example_tgt"]], [pos[u] for u in d[f"{s}_example_src"]]] = True
    return W


def draw_raster(ax, d, s):
    """Activity of the sparse example network: raster with the neurons ordered
    by x (high stripes shaded)."""
    x = d[f"{s}_example_x"][d[f"{s}_example_sparse"]]
    order = np.argsort(x)
    x = x[order]
    S = simulate(example_network(d, s), RASTER_START[s] + RASTER_STEPS,
                 np.random.default_rng([s == "tracks", RASTER_SEED]),
                 RASTER_P_EXT)[RASTER_START[s]:, order]
    t, n = np.nonzero(S)
    ax.plot(t, n, "|", ms=1.1, mew=0.3, color=COLOR[s], rasterized=True)
    if s == "tracks":
        change = np.flatnonzero(np.diff(stripe(x)))
        edges = np.r_[-0.5, change + 0.5, len(x) - 0.5]
        for low, high in zip(edges[:-1], edges[1:]):
            if stripe(x[int(low + 1)]) % 2:
                ax.axhspan(low, high, color="#F1F1F1", lw=0, zorder=0)
    ax.set_ylim(-1, len(x))
    ax.set_xlim(0, RASTER_STEPS)
    ax.set_yticks([])
    ax.set_xlabel("time (steps)")
    if s == "flat":
        ax.set_ylabel("neurons")


def draw_measure(ax, d, column, ylabel):
    L = d["axon_lengths"]
    for s in ("flat", "tracks"):
        mean = lambda kind: d[f"{s}_{kind}"][:, :, column].mean(1)
        ax.plot(L, mean("dense"), color=COLOR[s], ls=DENSE)
        ax.plot(L, mean("sparse"), "o", mfc="white", mec=COLOR[s], ms=3, mew=0.8)
        pair = L == d[f"{s}_pair_L"]
        ax.plot(L[pair], mean("dense")[pair], "o", color=COLOR[s], ms=5.5, mec="k", mew=0.5)
    ax.set_xlabel("axon length (mm)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([0.5, 1, 1.5])
    ax.set_ylim(0)


def draw_acf(ax, d):
    lags = d["lags"]
    ax.plot(lags, P_SELF ** lags, color=REF_GREY, lw=0.9, ls=(0, (3, 2)))
    ax.text(3, 1.4e-4, "uncoupled", color=REF_GREY, fontsize=6.5, ha="left")
    mc = np.load(SIMULATIONS["sparse"]) if SIMULATIONS["sparse"].exists() else None
    mc_dense = np.load(SIMULATIONS["dense"]) if SIMULATIONS["dense"].exists() else None
    for s in ("flat", "tracks"):
        ax.plot(lags, d[f"{s}_ac_dense"], color=COLOR[s], lw=0.9, ls=DENSE)
        ax.plot(lags, d[f"{s}_ac_sparse"].mean(0), color=COLOR[s])
        if mc is not None:
            shown = slice(10, LAG_SHOWN + 1, 15)
            ax.plot(mc["lags"][shown], mc[f"{s}_mc"].mean(0)[shown], "o", ms=3,
                    mfc="white", mec=COLOR[s], mew=0.8, zorder=3)
        if mc_dense is not None:      # only where the exact value is well above the noise
            lag = mc_dense["lags"][5:LAG_SHOWN + 1:10]
            val, se = mc_dense[f"{s}_mc"][lag], mc_dense[f"{s}_se"][lag]
            ok = d[f"{s}_ac_dense"][lag] > 10 * se
            ax.plot(lag[ok], val[ok], "o", ms=3, mfc="white", mec=COLOR[s], mew=0.8, zorder=3)
    ax.plot([], [], color="k", label="sparse plating")
    if mc is not None:
        ax.plot([], [], "o", ms=3, mfc="white", mec="k", mew=0.8, label="simulation")
    ax.plot([], [], color="k", lw=0.9, ls=DENSE, label="dense plating")
    ax.legend(frameon=False, handlelength=1.4, loc="upper right", borderaxespad=0)
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 1)
    ax.set_xlim(0, LAG_SHOWN)
    ax.set_xticks(range(0, LAG_SHOWN + 1, 50))
    ax.set_xlabel("time lag (steps)")
    ax.set_ylabel("autocorrelation")


def draw_controls(ax, d):
    """Integrated timescale of the sparse cultures and their rewired controls."""
    bars = (("rewired", "all rewired", 0.25), ("transitivity", "+ transitivity", 0.5),
            ("reciprocity", "+ reciprocity", 0.75),
            ("sparse", "original", 1))           # data key, label, opacity
    pos, ticks, labels = 0, [], []
    for s in ("flat", "tracks"):
        for key, name, shade in bars:
            tau = integrated_tau(d[f"{s}_ac_{key}"])
            ax.bar(pos, tau.mean(), yerr=tau.std(), width=0.8, color=COLOR[s],
                   alpha=shade, error_kw=dict(lw=0.7))
            ticks.append(pos)
            labels.append(name)
            pos += 1
        pos += 0.6
    ax.axhline(TAU_UNCOUPLED, color=REF_GREY, lw=0.9, ls=(0, (3, 2)))
    ax.set_xticks(ticks, labels, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"timescale $\tau_\mathrm{eff}$ (steps)")


def main():
    set_style()
    d = np.load(DATA)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    top = fig.add_gridspec(1, 5, left=0.02, right=0.98, bottom=0.62, top=0.95,
                           width_ratios=[1.3, 1.3, 1, 1, 1], wspace=0.5)
    row_b = fig.add_gridspec(1, 2, left=0.493, right=0.98, bottom=0, top=1,   # e and f
                             width_ratios=[1.7, 1.5], wspace=0.55)
    # left block: culture panels of equal size in two columns, rasters below
    h = CIRCLE_W * FIG_W / FIG_H * np.ptp(YLIM) / np.ptp(XLIM)
    y_a = 0.93 - h
    y_b = y_a - 0.012 - h
    y_raster = y_b - 0.03 - RASTER_H
    x = [CIRCLE_X, CIRCLE_X + CIRCLE_W + CIRCLE_GAP]
    axes_a = [fig.add_axes([x0, y_a, CIRCLE_W, h]) for x0 in x]
    axes_a += [fig.add_subplot(top[n]) for n in (2, 3, 4)]
    axes_b = [fig.add_axes([x0, y_b, CIRCLE_W, h]) for x0 in x]
    rasters = [fig.add_axes([x0, y_raster, CIRCLE_W, RASTER_H]) for x0 in x]
    for ax, raster, s in zip(axes_b, rasters, ("flat", "tracks")):
        draw_sparse(ax, d, s)
        draw_raster(raster, d, s)
    columns = [row_b[n].get_position(fig) for n in (0, 1)]
    axes_b += [fig.add_axes([c.x0, y_raster, c.width, 0.5 - y_raster]) for c in columns]
    for ax, s in zip(axes_a, ("flat", "tracks")):
        draw_growth(ax, d, s)
    draw_measure(axes_a[2], d, 1, "R90 (mm)")
    draw_measure(axes_a[3], d, 2, "reciprocity")
    draw_measure(axes_a[4], d, 3, "transitivity")
    ax = axes_a[4]
    ax.plot([], [], color="k", ls=DENSE, label="dense plating")
    ax.plot([], [], "o", mfc="white", mec="k", ms=3, mew=0.8, label="sparse plating")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, handlelength=1.8, ncol=2,
               loc="lower right", bbox_to_anchor=(0.99, 0.95), borderaxespad=0)
    draw_acf(axes_b[2], d)
    draw_controls(axes_b[3], d)
    # one letter per kind of panel (figure coordinates): in the left margin, or the same
    # distance left of the panel's y label; y relative to the panel top
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    for ax, letter, margin, dy, va in ((axes_a[0], "a", True, 0.015, "bottom"),
                                       (axes_a[2], "b", False, 0.015, "bottom"),
                                       (axes_b[0], "c", True, 0, "top"),
                                       (rasters[0], "d", True, 0.015, "bottom"),
                                       (axes_b[2], "e", False, 0.01, "top"),
                                       (axes_b[3], "f", False, 0.01, "top")):
        label_x0 = to_fig.transform(ax.yaxis.label.get_window_extent())[0, 0]
        fig.text(-0.012 if margin else label_x0 - 0.008, ax.get_position().y1 + dy, letter,
                 fontsize=11, fontweight="bold", va=va, ha="right" if not margin else "left")
    save_figure(fig, "fig2")
    plt.close(fig)
    print("saved figures/fig2.*")


if __name__ == "__main__":
    main()
