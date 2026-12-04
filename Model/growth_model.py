"""Axonal growth model of a neuronal culture on a flat or striped substrate.

Re-implementation of A. M. Houben's gen_W.py (nc_sim; Houben, Garcia-Ojalvo &
Soriano, arXiv:2501.04427), same rules and default parameters, with the
distance computations vectorised. Only the random-number stream differs.

Neurons sit at random positions on a disc. Every neuron grows one axon as a
random walk of Rayleigh-distributed length (mean L). When the axon tip is
inside the dendritic disc of another neuron, a connection is made with
probability ALPHA. On the striped substrate ('tracks': alternating low stripes
of 0.3 mm and high stripes of 0.2 mm, parallel to y) an axon that meets a
stripe border is deflected along it and crosses only rarely, and connections
between a tip and a neuron on different heights are equally rare.

Convention: W[j, i] = True if i -> j (row = target), as in model.py.
"""
import numpy as np

R_SOMA = 7.5e-3                  # soma radius (mm): minimal distance of neurons
R_DEN_MU, R_DEN_SD = 150e-3, 20e-3   # dendritic radius (mm), mean and SD
DL = 10e-3                       # axon segment length (mm)
PHI_SD = 0.1                     # SD of the change of direction per segment (rad)
ALPHA = 0.5                      # connection probability of an axon in a dendritic disc
W_LOW, W_HIGH = 300e-3, 200e-3   # stripe widths (mm)
STEP_H = 0.1                     # stripe height (mm): axon length lost per crossing
P_DOWN, P_UP = 0.0033, 0.00045   # probability to cross a border downwards / upwards


def place_neurons(n, radius, rng):
    """n positions, uniform on a disc centred at (radius, radius), no two
    closer than R_SOMA."""
    xy = np.empty((n, 2))
    for i in range(n):
        while True:
            a, theta = radius * np.sqrt(rng.random()), 2 * np.pi * rng.random()
            xy[i] = radius + a * np.cos(theta), radius + a * np.sin(theta)
            if i == 0 or ((xy[:i] - xy[i]) ** 2).sum(1).min() >= R_SOMA**2:
                break
    return xy[:, 0], xy[:, 1]


def stripe(x):
    """Stripe index of position x: even = low, odd = high."""
    period = W_LOW + W_HIGH
    return (2 * np.floor(x / period) + (x % period >= W_LOW)).astype(int)


def _meet_border(xi, yi, phi, length, rng):
    """One axon step that would change height: deflect along the border or
    cross it. Returns the new tip, direction and remaining axon length.
    (Stripe borders are parallel to y, so only x decides.)"""
    for attempt in range(101):
        xj, yj = xi + DL * np.cos(phi), yi + DL * np.sin(phi)
        a, b = stripe(xi), stripe(xj)
        if a % 2 == b % 2:                       # same height: nothing to do
            return xj, yj, phi, length
        p_cross = P_UP if b % 2 else P_DOWN
        # direction relative to the border (which points along +y)
        angle = np.angle(np.exp(1j * (phi - np.pi / 2)))
        if abs(angle) <= np.pi / 6 or rng.random() < 1 - p_cross:
            phi = (np.pi / 2 if angle < 0 else -np.pi / 2) + PHI_SD / 10 * rng.normal()
        else:
            return xj, yj, phi, length - STEP_H
    # stuck: stay, turn randomly, do not lose length
    return xi, yi, phi + 2 * PHI_SD * rng.normal(), length + DL


def grow(substrate, L, rng, rho=400, radius=1.5, keep_paths=False):
    """Grow one culture. substrate: 'flat' or 'tracks'; L: mean axon length
    (mm); rho: neurons per mm^2; radius: culture radius (mm).
    Returns x, y, W and, if keep_paths, the path of every axon (list of
    arrays; otherwise an empty list)."""
    tracks = substrate == "tracks"
    n = int(np.pi * radius**2 * rho)
    x, y = place_neurons(n, radius, rng)
    high = stripe(x) % 2 == 1 if tracks else np.zeros(n, bool)
    r_den2 = (R_DEN_MU + R_DEN_SD * rng.normal(size=n)) ** 2
    length = L / np.sqrt(np.pi / 2) * np.sqrt(-2 * np.log(1 - rng.random(n)))
    phi = 2 * np.pi * rng.random(n)
    xi, yi = x.copy(), y.copy()
    W = np.zeros((n, n), bool)
    paths = [[(x[i], y[i])] for i in range(n)] if keep_paths else []

    for step in range(1, int(length.max() / DL)):
        active = np.flatnonzero(step * DL < length)
        xj, yj = xi.copy(), yi.copy()
        xj[active] += DL * np.cos(phi[active])
        yj[active] += DL * np.sin(phi[active])
        if tracks:
            for i in active[stripe(xi[active]) % 2 != stripe(xj[active]) % 2]:
                xj[i], yj[i], phi[i], length[i] = _meet_border(
                    xi[i], yi[i], phi[i], length[i], rng)
        # connections: tips inside dendritic discs
        inside = (xj[active, None] - x) ** 2 + (yj[active, None] - y) ** 2 < r_den2
        src, tgt = np.nonzero(inside)
        src = active[src]
        keep = src != tgt
        if tracks:                               # different heights: rarely
            tip_high = stripe(xj[src]) % 2 == 1
            p = np.where(tip_high == high[tgt], 1.0, np.where(high[tgt], P_UP, P_DOWN))
            keep &= rng.random(len(src)) < p
        src, tgt = src[keep], tgt[keep]
        W[tgt, src] = rng.random(len(src)) < ALPHA    # redrawn at every step inside
        xi, yi = xj, yj
        if keep_paths:
            for i in active:
                paths[i].append((xi[i], yi[i]))
        phi += PHI_SD * rng.normal(size=n)
    return x, y, W, [np.array(p) for p in paths]


def r90(W, x, y):
    """Locality: 90th percentile of the distances of connected pairs (mm)."""
    tgt, src = np.nonzero(W)
    return np.percentile(np.hypot(x[tgt] - x[src], y[tgt] - y[src]), 90)
