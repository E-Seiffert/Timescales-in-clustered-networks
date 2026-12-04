"""Tests; run with  python3 test_code.py   (about 20 s)."""
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

from growth_analysis import subsample_neurons, with_inputs
from growth_model import R_DEN_MU, R_DEN_SD, grow, stripe
from model import (M_BRANCH, P_SELF, autocorrelation, measured_ac, reciprocity,
                   simulate, transitivity)
from networks import (raise_transitivity, reciprocity_network, rewire_keep_degrees,
                      rewire_keep_degrees_and_reciprocity, tournament_groups_network)

RNG = np.random.default_rng(0)
CULTURE = {s: grow(s, 0.4, RNG, radius=0.75, keep_paths=True) for s in ("flat", "tracks")}
M, P = M_BRANCH, P_SELF
# two units driving each other, a third listening to both
W3 = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0]], bool)
M3 = np.array([[P, M - P, 0], [M - P, P, 0], [(M - P) / 2, (M - P) / 2, P]])


# ---- growth model ----
def test_connections_need_an_axon_nearby():
    # every connection: the source's axon passes the target's dendritic disc;
    # about half of such passes connect (ALPHA); no self-connections
    x, y, W, paths = CULTURE["flat"]
    assert not W.diagonal().any()
    near = np.array([np.hypot(p[:, :1] - x, p[:, 1:] - y).min(0) for p in paths]).T
    assert (near[W] < R_DEN_MU + 5 * R_DEN_SD).all()
    passed = near < R_DEN_MU - 3 * R_DEN_SD
    np.fill_diagonal(passed, False)
    assert abs(W[passed].mean() - 0.5) < 0.02


def test_stripes_confine_axons():
    crossing = {}
    for s, (x, y, W, _) in CULTURE.items():
        tgt, src = np.nonzero(W)
        crossing[s] = np.mean(stripe(x[tgt]) != stripe(x[src]))
    assert crossing["tracks"] < 0.05 < 0.3 < crossing["flat"]


def test_stripe_index():
    # low stripe 0 - 0.3 mm, high stripe 0.3 - 0.5 mm, then repeating
    assert list(stripe(np.array([0.0, 0.29, 0.31, 0.49, 0.51, 0.81]))) == [0, 0, 1, 1, 2, 3]


# ---- sparse plating ----
def test_with_inputs_removes_chains():
    W = np.zeros((4, 4), bool)                   # 0 -> 1 -> 2 <-> 3
    W[1, 0] = W[2, 1] = W[3, 2] = W[2, 3] = True
    assert list(with_inputs(W)) == [2, 3]


def test_subsample_neurons():
    # mean in-degree as asked, every unit keeps an input, reciprocity unchanged
    W = CULTURE["flat"][2]
    sub = [W[np.ix_(s, s)] for s in (subsample_neurons(W, 6, RNG) for _ in range(20))]
    assert all(S.any(1).all() for S in sub)
    assert abs(np.mean([S.sum(1).mean() for S in sub]) - 6) < 0.5
    assert abs(np.mean([reciprocity(S) for S in sub]) - reciprocity(W)) < 0.02


# ---- networks and rewiring ----
def test_constructed_networks():
    T = tournament_groups_network(90, 4, RNG)
    assert np.isclose(transitivity(T), 3 / 7, atol=0.02) and reciprocity(T) == 0
    R = reciprocity_network(100, 4, 0.5, RNG)
    assert (R.sum(1) == 4).all() and reciprocity(R) == 0.5


def test_rewiring_keeps_degrees_and_reciprocity():
    W = CULTURE["tracks"][2]
    for V in (rewire_keep_degrees(W, RNG), rewire_keep_degrees_and_reciprocity(W, RNG)):
        assert (V.sum(0) == W.sum(0)).all() and (V.sum(1) == W.sum(1)).all()
        assert (V != W).mean() > 0.01 and not V.diagonal().any()
    assert reciprocity(V) == reciprocity(W)


def test_raise_transitivity():
    W = CULTURE["flat"][2]
    V0 = rewire_keep_degrees_and_reciprocity(W, RNG)
    V, reached = raise_transitivity(V0, transitivity(W), RNG, max_tries=4_000_000)
    assert reached >= transitivity(W) > transitivity(V0) + 0.1
    assert np.isclose(transitivity(V), reached)
    assert (V.sum(0) == W.sum(0)).all() and (V.sum(1) == W.sum(1)).all()
    assert ((V & V.T) == (V0 & V0.T)).all()                   # same reciprocal pairs


# ---- exact autocorrelation and simulation ----
def test_autocorrelation_equal_noise():
    # equal in-degree: compare with scipy's Lyapunov solver
    W = reciprocity_network(60, 4, 0.5, RNG)
    Mw = P * np.eye(60) + (M - P) / 4 * W
    C = solve_discrete_lyapunov(Mw, np.eye(60))
    ac7 = np.mean(np.diag(np.linalg.matrix_power(Mw, 7) @ C) / np.diag(C))
    assert np.isclose(autocorrelation(W, noise="equal", lags=np.arange(8))[7], ac7, atol=1e-12)


def test_autocorrelation_binary_noise():
    # noise d such that every unit has the same variance; C = M C M^T + diag(d)
    G = sum(np.linalg.matrix_power(M3, n) ** 2 for n in range(3000))   # diag C = G d
    d = np.linalg.solve(G, np.ones(3))
    C = sum(np.linalg.matrix_power(M3, n) @ np.diag(d) @ np.linalg.matrix_power(M3, n).T
            for n in range(3000))
    ac7 = np.mean(np.diag(np.linalg.matrix_power(M3, 7) @ C) / np.diag(C))
    assert np.isclose(autocorrelation(W3, lags=np.arange(8))[7], ac7, atol=1e-7)


def test_simulation_matches_exact():
    ring = np.roll(np.eye(30, dtype=bool), 1, axis=1)          # directed ring
    S = simulate(ring, 200_000, np.random.default_rng(1), p_ext=0.01)
    lags = np.arange(21)
    measured = measured_ac(S, 0.01 / (1 - M), lags)
    assert np.abs(measured - autocorrelation(ring, lags=lags)).max() < 0.01


if __name__ == "__main__":
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok  ", name)
