"""Grown cultures on flat and striped substrates (Figure 2): topology and
exact autocorrelations.

For every substrate and mean axon length, N_REP cultures are grown at the
standard density (400 neurons / mm^2) and made sparse (mean in-degree
K_SPARSE) in two ways:
    sparse    keep a random subset of the neurons; equivalent to plating at a
              lower density, since the growth of one axon does not depend on
              the other neurons
    thinned   keep a random subset of the connections (Methods: reduces
              reciprocity and transitivity, unlike sparse plating)
R90, reciprocity and transitivity are measured for all of them.

For the compared pair (PAIR, similar R90) the exact single-unit
autocorrelation is computed for the dense culture (first culture only), for
each sparse culture, and for three rewired controls with the same in- and
out-degrees:
    rewired        all connections rewired
    transitivity   rewired, then transitivity raised back to the grown value
                   (reciprocity stays low)
    reciprocity    rewired keeping the reciprocal pairs, then transitivity
                   raised back to the grown value

Run:  python3 growth_analysis.py   (about 30 min on 5 cores)
Writes data/growth_analysis.npz, which fig2.py plots.
"""
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from growth_model import grow, r90
from model import LAGS, autocorrelation, integrated_tau, reciprocity, transitivity
from networks import (raise_transitivity, rewire_keep_degrees,
                      rewire_keep_degrees_and_reciprocity)

SUBSTRATES = ("flat", "tracks")
AXON_LENGTHS = np.round(np.arange(0.2, 1.81, 0.2), 1)   # mean axon length (mm)
N_REP = 3                        # cultures per substrate and axon length
K_SPARSE = 4                     # mean in-degree of the sparse cultures
N_SUB = 8                        # sparse versions per culture
PAIR = {"flat": 0.8, "tracks": 1.2}      # axon lengths with similar R90
CONTROLS = ("rewired", "transitivity", "reciprocity")
MEASURES = ("mean in-degree", "R90 (mm)", "reciprocity", "transitivity")
DATA = Path(__file__).resolve().parent / "data" / "growth_analysis.npz"


def seed(substrate, L, rep, *more):
    """Seed of culture rep (and of its controls) for a substrate and axon length."""
    return [rep, int(round(100 * L)), substrate == "tracks", *more]


def with_inputs(W):
    """Indices of the units left after removing, repeatedly, every unit
    without inputs (such a unit has no branching parameter m)."""
    idx = np.arange(len(W))
    while True:
        ok = W[np.ix_(idx, idx)].any(1)
        if ok.all():
            return idx
        idx = idx[ok]


def subsample_neurons(W, k, rng):
    """Indices of a random subset of neurons with mean in-degree about k."""
    sel = rng.choice(len(W), int(round(len(W) * k / W.sum(1).mean())), replace=False)
    return sel[with_inputs(W[np.ix_(sel, sel)])]


def measures(W, x, y):
    return W.sum(1).mean(), r90(W, x, y), reciprocity(W), transitivity(W)


def controls(W, substrate, L, rep, i):
    """The three rewired controls of sparse network i of a culture."""
    rng = [np.random.default_rng(seed(substrate, L, rep, c, i)) for c in range(3)]
    target = transitivity(W)
    out = {"rewired": rewire_keep_degrees(W, rng[0])}
    out["transitivity"], reached_t = raise_transitivity(
        rewire_keep_degrees(W, rng[1]), target, rng[1])
    out["reciprocity"], reached_r = raise_transitivity(
        rewire_keep_degrees_and_reciprocity(W, rng[2]), target, rng[2],
        max_tries=4_000_000)                     # fewer one-way connections to swap
    assert min(reached_t, reached_r) >= target - 1e-9, "transitivity not reached"
    return out


def one_culture(job):
    """Everything computed from one grown culture, as a dict."""
    substrate, L, rep = job
    rng = np.random.default_rng(seed(substrate, L, rep))
    x, y, W, _ = grow(substrate, L, rng)
    out = {"dense": measures(W, x, y)}
    thinned = W & (rng.random(W.shape) < K_SPARSE / W.sum(1).mean())
    out["thinned"] = measures(thinned, x, y)
    subsets = [subsample_neurons(W, K_SPARSE, rng) for _ in range(N_SUB)]
    out["sparse"] = np.mean([measures(W[np.ix_(s, s)], x[s], y[s]) for s in subsets], 0)
    if PAIR[substrate] != L:
        return out

    out["subsets"] = subsets
    ac = {key: [] for key in ("sparse", *CONTROLS)}
    control_measures = {c: [] for c in CONTROLS}
    for i, s in enumerate(subsets):
        Ws = W[np.ix_(s, s)]
        ac["sparse"].append(autocorrelation(Ws))
        for c, V in controls(Ws, substrate, L, rep, i).items():
            assert (V.sum(0) == Ws.sum(0)).all() and (V.sum(1) == Ws.sum(1)).all()
            ac[c].append(autocorrelation(V))
            control_measures[c].append(measures(V, x[s], y[s]))
    out["ac"] = {key: np.mean(v, 0) for key, v in ac.items()}
    out["control_measures"] = {c: np.mean(v, 0) for c, v in control_measures.items()}
    if rep == 0:                                 # example culture
        out["ac"]["dense"] = autocorrelation(W)
        s = subsets[0]
        tgt, src = np.nonzero(W[np.ix_(s, s)])
        out["example"] = dict(x=x, y=y, sparse=s, tgt=s[tgt], src=s[src])
    return out


# ----------------------------------------------------------------------------
# Example axons (Figure 2a), from a separately grown culture
# ----------------------------------------------------------------------------
def example_axons(x, y, paths, n=3, r_soma=0.6, radius=1.5, pct=(70, 90),
                  spacing=0.3, gap=0.1, n_cand=40):
    """n axons: soma within r_soma of the centre, the whole axon inside the
    culture, length between the given percentiles of all axons, somas at least
    spacing and axons at least gap apart (mm). Of the n_cand candidates
    closest to the centre, the n with the most different directions are taken."""
    cx, cy = x.mean(), y.mean()
    length = np.array([np.hypot(*np.diff(p, axis=0).T).sum() for p in paths])
    inside = np.array([np.hypot(p[:, 0] - cx, p[:, 1] - cy).max() < radius for p in paths])
    lo, hi = np.percentile(length, pct)
    r = np.hypot(x - cx, y - cy)
    cand = np.flatnonzero(inside & (r < r_soma) & (length >= lo) & (length <= hi))
    cand = cand[np.argsort(r[cand])][:n_cand]
    angle = np.array([np.arctan2(*(paths[i][-1] - paths[i][0])[::-1]) for i in cand])
    near = {(a, b): cdist(paths[cand[a]], paths[cand[b]]).min() < gap
            for a, b in combinations(range(len(cand)), 2)}
    best, best_score = None, -1
    for combo in combinations(range(len(cand)), n):
        if any(np.hypot(x[cand[a]] - x[cand[b]], y[cand[a]] - y[cand[b]]) < spacing
               or near[a, b] for a, b in combinations(combo, 2)):
            continue
        score = min(abs(np.angle(np.exp(1j * (angle[a] - angle[b]))))
                    for a, b in combinations(combo, 2))
        if score > best_score:
            best, best_score = combo, score
    return cand[list(best)]


def illustration(substrate, L, seed=7):
    rng = np.random.default_rng([seed, int(round(100 * L)), substrate == "tracks"])
    x, y, _, paths = grow(substrate, L, rng, keep_paths=True)
    return dict(x=x, y=y, **{f"path{n}": paths[i]
                             for n, i in enumerate(example_axons(x, y, paths))})


# ----------------------------------------------------------------------------
def main():
    jobs = [(s, L, rep) for rep in range(N_REP) for s in SUBSTRATES for L in AXON_LENGTHS]
    jobs.sort(key=lambda j: PAIR[j[0]] != j[1])          # long jobs first
    with Pool(5) as pool:
        results = dict(zip(jobs, pool.map(one_culture, jobs, chunksize=1)))

    save = dict(axon_lengths=AXON_LENGTHS, lags=LAGS, measure_names=MEASURES)
    for s in SUBSTRATES:
        for kind in ("dense", "thinned", "sparse"):       # [axon length, culture, measure]
            save[f"{s}_{kind}"] = np.array(
                [[results[s, L, rep][kind] for rep in range(N_REP)] for L in AXON_LENGTHS])
        pair = [results[s, PAIR[s], rep] for rep in range(N_REP)]
        for key in ("sparse", *CONTROLS):                 # [culture, lag]
            save[f"{s}_ac_{key}"] = np.array([p["ac"][key] for p in pair])
            if key in CONTROLS:                           # [culture, measure]
                save[f"{s}_measures_{key}"] = np.array([p["control_measures"][key] for p in pair])
        save[f"{s}_ac_dense"] = pair[0]["ac"]["dense"]
        for key, value in pair[0]["example"].items():
            save[f"{s}_example_{key}"] = value
        for key, value in illustration(s, PAIR[s]).items():
            save[f"{s}_illus_{key}"] = value
        save[f"{s}_pair_L"] = PAIR[s]
        subs = [sub for p in pair for sub in p["subsets"]]   # [culture * N_SUB, unit], -1 = none
        save[f"{s}_subsets"] = np.array([np.pad(sub, (0, max(map(len, subs)) - len(sub)),
                                                constant_values=-1) for sub in subs])
    DATA.parent.mkdir(exist_ok=True)
    np.savez_compressed(DATA, **save)
    summary(save)
    print(f"saved {DATA}")


def summary(d):
    """The numbers quoted in the paper."""
    for s in SUBSTRATES:
        print(f"\n{s}: mean over {N_REP} cultures of " + ", ".join(MEASURES))
        for n, L in enumerate(d["axon_lengths"]):
            print(f"  L = {L:.1f} mm   " + "   ".join(
                kind + " " + " ".join(f"{v:.3g}" for v in d[f"{s}_{kind}"][n].mean(0))
                for kind in ("dense", "sparse", "thinned")))
    print("\ncompared pair: tau_eff (steps), mean ± SD over cultures; "
          "measures of the sparse cultures and controls")
    for s in SUBSTRATES:
        n = np.flatnonzero(d["axon_lengths"] == d[f"{s}_pair_L"])[0]
        size = (d[f"{s}_subsets"] >= 0).sum(1).mean()
        print(f"  {s}, L = {d[f'{s}_pair_L']} mm, {size:.0f} neurons per sparse culture")
        print(f"    {'dense':12s} {integrated_tau(d[f'{s}_ac_dense']):6.2f}         "
              + " ".join(f"{v:.3g}" for v in d[f"{s}_dense"][n].mean(0)))
        for key in ("sparse", *CONTROLS):
            tau = integrated_tau(d[f"{s}_ac_{key}"])
            m = d[f"{s}_sparse"][n].mean(0) if key == "sparse" else d[f"{s}_measures_{key}"].mean(0)
            print(f"    {key:12s} {tau.mean():6.2f} ± {tau.std():.2f}  "
                  + " ".join(f"{v:.3g}" for v in m))


if __name__ == "__main__":
    main()
