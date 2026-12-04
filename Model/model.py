"""Branching network of probabilistic binary units with self-excitation.

Unit i is active at step t+1 with probability

    p_i(t+1) = p_ext + p_self s_i(t) + (m - p_self) / k_i * sum_j W[i, j] s_j(t),

with W[i, j] = 1 if j -> i (row = target) and k_i the in-degree of unit i.
Every row of the coupling matrix M = p_self I + (m - p_self) W / k_i sums to m,
so m is its leading eigenvalue for any arrangement of connections, and every
unit has the mean rate p_ext / (1 - m).

The model is linear, so its autocorrelations follow exactly from the discrete
Lyapunov equation C = M C M^T + D (paper, Methods).
"""
import numpy as np
from scipy import sparse

M_BRANCH = 0.98                  # branching parameter m
P_SELF = 0.88                    # self-excitation probability
LAGS = np.arange(0, 301)         # time lags (steps)


def coupling(W, m=M_BRANCH, p_self=P_SELF):
    """Coupling matrix M = p_self I + (m - p_self) W / k_i."""
    A = W.astype(float)
    return p_self * np.eye(len(A)) + (m - p_self) * A / A.sum(1, keepdims=True)


def lyapunov(M, D, tol=1e-13):
    """Solution C = sum_n M^n D (M^T)^n of C = M C M^T + D (doubling)."""
    C, A = D.copy(), M.copy()
    while np.abs(A).max() > tol:
        C = C + A @ C @ A.T
        A = A @ A
    return C


def autocorrelation(W, noise="binary", lags=LAGS, population=False, tol=1e-7):
    """Exact mean single-unit autocorrelation AC(lag) (and, if population, the
    autocorrelation of the summed activity).

    noise = "binary": the noise of the binary units. Its variances D_i differ
        between units; they are found self-consistently such that all units
        have the same variance (same mean rate), by solving the Lyapunov
        equation repeatedly.
    noise = "equal": D = identity. Used for Figure 1, where every unit has the
        same in-degree; there it differs from "binary" by less than 2e-4.
    """
    M = coupling(W)
    d = np.ones(len(M))
    while True:
        C = lyapunov(M, np.diag(d))                     # covariance at lag 0
        var = np.diag(C).copy()
        if noise == "equal" or np.abs(var / var.mean() - 1).max() < tol:
            break
        d *= var.mean() / var
    if W.mean() < 0.05:
        M = sparse.csr_matrix(M)
    var_pop = C.sum()
    single, pop = np.empty(len(lags)), np.empty(len(lags))
    for n in range(len(lags)):                          # lags 0, 1, 2, ... steps
        single[n] = np.mean(np.diag(C) / var)
        pop[n] = C.sum() / var_pop
        C = M @ C                                       # C(lag + 1) = M C(lag)
    return (single, pop) if population else single


def integrated_tau(ac):
    """Effective timescale tau_eff: area under the autocorrelation over lags
    0-300 (trapezoidal rule, steps)."""
    return ac.sum(-1) - 0.5 * (ac[..., 0] + ac[..., -1])


TAU_UNCOUPLED = integrated_tau(P_SELF ** LAGS)          # about 7.8 steps


# ----------------------------------------------------------------------------
# Simulation of the binary units
# ----------------------------------------------------------------------------
BURN_IN = 1_000                  # steps discarded before recording


def simulate(W, T, rng, p_ext, m=M_BRANCH, p_self=P_SELF, record=None):
    """T steps of the binary units after a burn-in. Returns the activity as a
    (T, N) uint8 array, or only the columns `record` (unit indices)."""
    M = sparse.csr_matrix(coupling(W, m, p_self))
    s = (rng.random(len(W)) < p_ext / (1 - m)).astype(float)
    cols = np.arange(len(W)) if record is None else record
    out = np.empty((T, len(cols)), dtype=np.uint8)
    for t in range(-BURN_IN, T):
        s = (rng.random(len(W)) < p_ext + M @ s).astype(float)
        if t >= 0:
            out[t] = s[cols]
    return out


def measured_ac(S, rate, lags=LAGS, chunk=16):
    """Single-unit autocorrelation of simulated activity S (T, N), averaged
    over units. The known mean rate is subtracted instead of the sample mean,
    which would bias the estimate downwards at all lags."""
    T = len(S)
    n_fft = 1 << int(np.ceil(np.log2(2 * T)))
    ac = np.zeros(len(lags))
    for c in range(0, S.shape[1], chunk):
        X = S[:, c:c + chunk].astype(float) - rate
        F = np.fft.rfft(X, n_fft, axis=0)
        cov = np.fft.irfft(F * F.conj(), n_fft, axis=0)[lags] / (T - lags)[:, None]
        ac += (cov / cov[0]).sum(1)
    return ac / S.shape[1]


# ----------------------------------------------------------------------------
# Network measures (W[i, j] = 1 if j -> i)
# ----------------------------------------------------------------------------
def reciprocity(W):
    """Fraction of connections that are reciprocated."""
    return (W & W.T).sum() / W.sum()


def transitivity(W):
    """3 x triangles / connected triples, on the undirected network.
    (Single precision: exact for the triangle counts here, and the values the
    published controls were computed with.)"""
    S = (W | W.T).astype(np.float32)
    deg = S.sum(1)
    return np.einsum("ij,ji->", S @ S, S) / (deg * (deg - 1)).sum()
