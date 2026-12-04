"""Constructed networks of Figure 1 and degree-preserving rewiring.

All networks are boolean matrices with W[i, j] = True if j -> i (row = target).
Every unit of a Figure 1 network has exactly K_IN inputs.

    local         2D lattice, inputs drawn with probability ~ exp(-d^2 / 2 sigma^2)
    clustered     every unit in two regular tournaments of K_IN + 1 units
    reciprocal    a fraction r of all connections is reciprocated
    random        K_IN inputs drawn uniformly at random
"""
import numpy as np

from model import transitivity

K_IN = 4                         # inputs per unit in all Figure 1 networks
LATTICE_L = 30                   # local networks: L x L lattice, periodic boundaries
SIGMAS = (1.5, 3.0)              # kernel widths (lattice spacings)
N_CLUST = 630                    # clustered networks
SWEEPS_PARTIAL = 0.2             # partial rewiring: attempted swaps per connection
N_RECIP = 600                    # reciprocal networks
RECIPROCITIES = (1.0, 0.5)


# ----------------------------------------------------------------------------
# Network constructions
# ----------------------------------------------------------------------------
def random_network(N, k, rng):
    """Each unit draws k distinct inputs uniformly at random (no self-connections)."""
    W = np.zeros((N, N), bool)
    for i in range(N):
        W[i, rng.choice(np.delete(np.arange(N), i), k, replace=False)] = True
    return W


def lattice_network(L, k, sigma, rng):
    """L x L lattice with periodic boundaries; each unit draws k inputs with
    probability ~ exp(-d^2 / 2 sigma^2), d in lattice spacings."""
    xy = np.array([(x, y) for x in range(L) for y in range(L)])
    W = np.zeros((L * L, L * L), bool)
    for i in range(L * L):
        d = np.abs(xy - xy[i])
        d = np.minimum(d, L - d)                       # periodic boundaries
        p = np.exp(-(d**2).sum(1) / (2 * sigma**2))
        p[i] = 0
        W[i, rng.choice(L * L, k, replace=False, p=p / p.sum())] = True
    return W


def tournament_groups_network(N, k, rng):
    """Units are partitioned twice into groups of g = k + 1, such that no two
    units share both groups. Inside each group the units form a regular
    tournament: in random circular order, each projects to the next k / 2
    units. Every unit has k inputs, k outputs and no reciprocal connections;
    transitivity (k - 1) / (2k - 1)."""
    g = k + 1
    assert N % g == 0, f"N must be divisible by the group size {g}"
    first = np.arange(N) // g                          # group of each unit, partition 1
    second = rng.permutation(N).reshape(-1, g)
    while True:                                        # no pair together in both
        bad = [h for h in range(len(second)) if len(set(first[second[h]])) < g]
        if not bad:
            break
        for h in bad:
            o, a, b = rng.integers(len(second)), rng.integers(g), rng.integers(g)
            second[h, a], second[o, b] = second[o, b], second[h, a]
    W = np.zeros((N, N), bool)
    for groups in (np.arange(N).reshape(-1, g), second):
        for group in groups:
            order = rng.permutation(group)
            for s in range(1, k // 2 + 1):             # order[i] -> order[i + s]
                W[np.roll(order, -s), order] = True
    assert (W.sum(0) == k).all() and (W.sum(1) == k).all(), "degrees not all k"
    assert not (W & W.T).any() and not W.diagonal().any(), "reciprocal link or self-loop"
    return W


def reciprocity_network(N, k, r, rng):
    """Every unit has exactly k inputs, r k of them reciprocal: reciprocal
    pairs on a ring, randomised by rewiring, then one-way inputs from units
    not yet connected."""
    k_r = int(round(r * k / 2)) * 2                    # reciprocal partners per unit
    W = np.zeros((N, N), bool)
    idx = np.arange(N)
    for s in range(1, k_r // 2 + 1):
        W[idx, (idx + s) % N] = W[(idx + s) % N, idx] = True
    W = rewire_keep_degrees_and_reciprocity(W, rng, sweeps=20)
    for i in rng.permutation(N):                       # one-way inputs
        ok = ~W[i] & ~W[:, i]
        ok[i] = False
        W[i, rng.choice(np.nonzero(ok)[0], k - k_r, replace=False)] = True
    return W


# ----------------------------------------------------------------------------
# Degree-preserving rewiring: a -> b, c -> d  becomes  a -> d, c -> b
# ----------------------------------------------------------------------------
def rewire_keep_degrees(W, rng, sweeps=10):
    """Rewire all connections (sweeps attempted swaps per connection); every
    in- and out-degree stays the same."""
    W = W.copy()
    tgt, src = (list(a) for a in np.nonzero(W))
    for _ in range(int(sweeps * len(src))):
        m, n = rng.integers(len(src), size=2)
        a, b, c, d = src[m], tgt[m], src[n], tgt[n]
        if a != d and c != b and not W[d, a] and not W[b, c]:
            W[b, a] = W[d, c] = False
            W[d, a] = W[b, c] = True
            tgt[m], tgt[n] = d, b
    return W


def rewire_keep_degrees_and_reciprocity(W, rng, sweeps=10):
    """As rewire_keep_degrees, but reciprocal pairs are swapped as pairs and
    one-way connections as one-way connections, so reciprocity is also kept.
    sweeps < 1 rewires only partially."""
    W = W.copy()
    recip = [(i, j) for i, j in zip(*np.nonzero(np.triu(W & W.T)))]
    oneway = [(j, i) for i, j in zip(*np.nonzero(W & ~W.T))]      # (src, tgt)

    def free(a, b):
        return a != b and not W[a, b] and not W[b, a]

    for _ in range(int(sweeps * len(recip))):
        m, n = rng.integers(len(recip), size=2)
        (a, b), (c, d) = recip[m], recip[n]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) == 4 and free(a, d) and free(c, b):
            W[a, b] = W[b, a] = W[c, d] = W[d, c] = False
            W[a, d] = W[d, a] = W[c, b] = W[b, c] = True
            recip[m], recip[n] = (a, d), (c, b)
    for _ in range(int(sweeps * len(oneway))):
        m, n = rng.integers(len(oneway), size=2)
        (a, b), (c, d) = oneway[m], oneway[n]
        if len({a, b, c, d}) == 4 and free(a, d) and free(c, b):
            W[b, a] = W[d, c] = False
            W[d, a] = W[b, c] = True
            oneway[m], oneway[n] = (a, d), (c, b)
    return W


def raise_transitivity(W, target, rng, max_tries=400_000):
    """Swaps of one-way connections that create no reciprocal pair and add
    triangles to the undirected network, until its transitivity reaches
    target. In- and out-degrees and the reciprocal pairs stay fixed.
    Returns the network and the transitivity reached."""
    W = W.copy()
    S = (W | W.T).astype(np.int32)
    deg = S.sum(1)
    norm = (deg * (deg - 1)).sum() / 6                 # transitivity = triangles / norm
    tri = np.einsum("ij,ji->", S @ S, S) / 6
    tgt, src = (list(a) for a in np.nonzero(W & ~W.T))
    common = lambda i, j: S[i] @ S[j]                  # common neighbours
    for _ in range(max_tries):
        if tri >= target * norm:
            break
        m, n = rng.integers(len(src), size=2)
        a, b, c, d = src[m], tgt[m], src[n], tgt[n]
        if a == d or c == b or S[a, d] or S[c, b]:
            continue
        S[a, b] = S[b, a] = 0
        delta = -common(a, b)
        S[c, d] = S[d, c] = 0
        delta -= common(c, d)
        delta += common(a, d)
        S[a, d] = S[d, a] = 1
        delta += common(c, b)
        S[c, b] = S[b, c] = 1
        if delta > 0:                                  # accept
            W[b, a] = W[d, c] = False
            W[d, a] = W[b, c] = True
            tgt[m], tgt[n] = d, b
            tri += delta
        else:                                          # undo
            S[a, d] = S[d, a] = S[c, b] = S[b, c] = 0
            S[a, b] = S[b, a] = S[c, d] = S[d, c] = 1
    return W, tri / norm


# ----------------------------------------------------------------------------
# The networks of Figure 1
# ----------------------------------------------------------------------------
ROWS = {  # figure row: (networks, most to least structured; varied quantity)
    "a": (("local", "intermediate local", "random (a)"), "kernel width σ"),
    "b": (("clustered", "partly rewired", "random (b)"), "transitivity"),
    "c": (("reciprocity 1", "reciprocity 0.5", "random (c)"), "reciprocity"),
}


def figure1_networks(seed=0):
    """{name: W} for all Figure 1 networks, in row order."""
    rng = np.random.default_rng(seed)
    nets = {
        "local": lattice_network(LATTICE_L, K_IN, SIGMAS[0], rng),
        "intermediate local": lattice_network(LATTICE_L, K_IN, SIGMAS[1], rng),
        "random (a)": random_network(LATTICE_L ** 2, K_IN, rng),
        "clustered": tournament_groups_network(N_CLUST, K_IN, rng),
    }
    nets["partly rewired"] = rewire_keep_degrees_and_reciprocity(
        nets["clustered"], rng, SWEEPS_PARTIAL)
    nets["random (b)"] = random_network(N_CLUST, K_IN, rng)
    for r in RECIPROCITIES:
        nets[f"reciprocity {r:g}"] = reciprocity_network(N_RECIP, K_IN, r, rng)
    nets["random (c)"] = random_network(N_RECIP, K_IN, rng)
    return nets


def row_labels(nets):
    """{row: labels of its three networks}: the varied quantity, "random" for the control."""
    return {"a": [f"{s:g}" for s in SIGMAS] + ["random"],
            "b": [f"{transitivity(nets[n]):.2f}" for n in ROWS["b"][0][:2]] + ["random"],
            "c": [f"{r:g}" for r in RECIPROCITIES] + ["random"]}
