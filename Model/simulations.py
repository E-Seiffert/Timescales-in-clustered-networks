"""Direct simulations of the binary units, to check the exact autocorrelations
(circles in Figures 1 and 2). p_ext = 0.01, so every unit has the mean rate
p_ext / (1 - m) = 0.5.

    python3 simulations.py fig1     every Figure 1 network, 16 x 62,500 steps
                                    (about 30 min on 9 cores)
    python3 simulations.py sparse   every sparse culture of the compared pair,
                                    10^6 steps each (several hours on 10 cores)
    python3 simulations.py dense    the dense example cultures, 4 runs of 10^6
                                    steps, 800 recorded units (several hours)

Each part writes one file to data/ and prints the comparison with the exact
autocorrelation; run sparse and dense after growth_analysis.py.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from growth_analysis import DATA as GROWTH_DATA, N_REP, PAIR, seed
from growth_model import grow
from model import (LAGS, M_BRANCH, autocorrelation, integrated_tau, measured_ac,
                   simulate)
from networks import figure1_networks

P_EXT = 0.01
RATE = P_EXT / (1 - M_BRANCH)
T_RUN = 1_000_000                # steps per network
FIG1_BLOCKS = 16                 # Figure 1: independent stretches of T_RUN / 16 steps
DENSE_RUNS, DENSE_RECORDED = 4, 800
FOLDER = Path(__file__).resolve().parent / "data"
OUT = {part: FOLDER / f"simulations_{part}.npz" for part in ("fig1", "sparse", "dense")}


# ----------------------------------------------------------------------------
# Figure 1
# ----------------------------------------------------------------------------
def fig1_run(job):
    n, W = job
    rng = np.random.default_rng([1, n])
    blocks = np.array([measured_ac(simulate(W, T_RUN // FIG1_BLOCKS, rng, P_EXT), RATE)
                       for _ in range(FIG1_BLOCKS)])
    return blocks.mean(0), blocks.std(0, ddof=1) / np.sqrt(FIG1_BLOCKS)


def fig1():
    nets = figure1_networks()
    with Pool(len(nets)) as pool:
        sims = pool.map(fig1_run, enumerate(nets.values()))
    print(f"{'network':20s} {'tau_eff':>8s} {'simulated':>9s} {'z max':>6s}  "
          f"{'max |AC equal - binary noise|':>29s}")
    for (name, W), (mc, se) in zip(nets.items(), sims):
        exact = autocorrelation(W)                      # binary noise
        equal = autocorrelation(W, noise="equal")       # used for Figure 1
        z = np.abs(mc - exact)[1:151] / se[1:151]
        print(f"{name:20s} {integrated_tau(equal):8.2f} {integrated_tau(mc):9.2f} "
              f"{z.max():6.1f}  {np.abs(equal - exact).max():29.1e}")
    np.savez(OUT["fig1"], lags=LAGS, names=list(nets),
             mc=np.array([m for m, _ in sims]), se=np.array([s for _, s in sims]))


# ----------------------------------------------------------------------------
# Figure 2
# ----------------------------------------------------------------------------
def pair_culture(s, rep):
    L = PAIR[s]
    return grow(s, L, np.random.default_rng(seed(s, L, rep)))[2]


def sparse_run(job):
    W, run_seed = job
    return measured_ac(simulate(W, T_RUN, np.random.default_rng(run_seed), P_EXT), RATE)


def sparse():
    d = np.load(GROWTH_DATA)
    jobs = []
    for s in ("flat", "tracks"):
        subsets = d[f"{s}_subsets"].reshape(N_REP, -1, d[f"{s}_subsets"].shape[1])
        nets = []
        for rep in range(N_REP):
            W = pair_culture(s, rep)
            nets += [W[np.ix_(sub[sub >= 0], sub[sub >= 0])] for sub in subsets[rep]]
        jobs += [(W, [s == "tracks", n]) for n, W in enumerate(nets)]
    with Pool(10) as pool:
        mc = np.array(pool.map(sparse_run, jobs, chunksize=1))
    save = dict(lags=LAGS)
    for s in ("flat", "tracks"):
        mine = np.array([j[1][0] for j in jobs]) == (s == "tracks")
        save[f"{s}_mc"] = mc[mine]                      # [network, lag]
        tau, exact = integrated_tau(mc[mine]), integrated_tau(d[f"{s}_ac_sparse"])
        print(f"{s:6s} tau_eff simulated {tau.mean():.2f} ± {tau.std(ddof=1) / np.sqrt(len(tau)):.2f}"
              f" (SE), exact {exact.mean():.2f}")
    np.savez(OUT["sparse"], **save)


def dense_run(job):
    s, run = job
    rng = np.random.default_rng([s == "tracks", run, 99])
    W = pair_culture(s, 0)
    record = np.sort(rng.choice(len(W), DENSE_RECORDED, replace=False))
    return measured_ac(simulate(W, T_RUN, rng, P_EXT, record=record), RATE)


def dense():
    jobs = [(s, r) for s in ("flat", "tracks") for r in range(DENSE_RUNS)]
    with Pool(8) as pool:
        res = pool.map(dense_run, jobs, chunksize=1)
    d = np.load(GROWTH_DATA)
    save = dict(lags=LAGS)
    for s in ("flat", "tracks"):
        runs = np.array([r for (ss, _), r in zip(jobs, res) if ss == s])
        mc, se = runs.mean(0), runs.std(0, ddof=1) / np.sqrt(DENSE_RUNS)
        save[f"{s}_mc"], save[f"{s}_se"] = mc, se
        z = (mc - d[f"{s}_ac_dense"])[1:61] / se[1:61]
        print(f"{s:6s} tau_eff simulated {integrated_tau(mc):.3f}, exact "
              f"{integrated_tau(d[f'{s}_ac_dense']):.3f}; lags 1-60: max |z| {np.abs(z).max():.1f}")
    np.savez(OUT["dense"], **save)


if __name__ == "__main__":
    parts = {"fig1": fig1, "sparse": sparse, "dense": dense}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        sys.exit(__doc__)
    parts[sys.argv[1]]()
    print(f"saved {OUT[sys.argv[1]]}")
