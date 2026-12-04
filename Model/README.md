# Connectivity motifs shape single-neuron timescales independently of spatial locality

Code for the model results (Figures 1 and 2) of

> E. Seiffert, A. M. Houben, J. Soriano, A. Levina. *Connectivity motifs shape
> single-neuron timescales independently of spatial locality.*

## Quick start

Python 3.10 or newer with numpy, scipy and matplotlib (tested with Python 3.13,
numpy 2.4, scipy 1.15, matplotlib 3.10):

    pip install -r requirements.txt
    python3 fig1.py      # about 30 s
    python3 fig2.py      # a few seconds

The figures are written to `figures/`. The precomputed results in `data/` are
used, so the long computations below are not needed to draw the figures.

## Files

| file | content |
|---|---|
| `model.py` | branching network of binary units: exact autocorrelation (Lyapunov equation), effective timescale τ_eff, simulation, reciprocity and transitivity |
| `networks.py` | networks of Figure 1 (local, clustered, reciprocal, random) and degree-preserving rewiring |
| `growth_model.py` | axonal growth on flat and striped substrates; re-implementation of `gen_W.py` from [nc_sim](https://github.com/akkeh/nc_sim) (Houben, Garcia-Ojalvo & Soriano), same rules and parameters |
| `growth_analysis.py` | grows the cultures of Figure 2, sparse plating, rewired controls, exact autocorrelations → `data/growth_analysis.npz` |
| `simulations.py` | direct simulations that check the exact autocorrelations (circles in Figures 1 and 2e) → `data/simulations_*.npz` |
| `fig1.py`, `fig1_sketches.py` | Figure 1 |
| `fig2.py` | Figure 2 |
| `figstyle.py` | plot style |
| `test_code.py` | tests (`python3 test_code.py`, under 1 min) |

## Recomputing the data

    python3 growth_analysis.py      # about 30 min on 5 cores
    python3 simulations.py fig1     # about 30 min on 9 cores
    python3 simulations.py sparse   # several hours on 10 cores
    python3 simulations.py dense    # several hours on 8 cores

`growth_analysis.py` prints the numbers quoted in the text (network measures,
τ_eff of the cultures and the controls); `fig1.py` prints those of Figure 1.
All random numbers come from seeded generators, so every run gives the same
networks and results.

## Model

Unit *i* is active at step *t*+1 with probability
p_ext + p_self s_i(t) + (m − p_self)/k_i Σ_j W_ij s_j(t), with m = 0.98 and
p_self = 0.88. W_ij = 1 if unit *j* projects to unit *i*, and k_i is the
in-degree of unit *i*. Every unit thus has branching parameter m, and the
networks differ only in the arrangement of their connections.

The analysis of the neuronal culture recordings (Figure 3) is in
[`../Analyze_data`](../Analyze_data). The spike data are available at https://data.mendeley.com/datasets/8yp4xb6d3s/1.
