"""Figure 1, first two columns: small illustrative networks for each row.

    row a   local              vs  less local         (lattice, connection radius)
    row b   high transitivity  vs  low transitivity   (closed triangles shaded,
                                                        each a directed cycle)
    row c   high reciprocity   vs  low reciprocity    (reciprocal pairs in red)

These are drawings only; the autocorrelations in fig1.py are computed on the
large networks of networks.py, built with the same rules.
"""
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle, Polygon
from scipy.spatial import Delaunay


ACCENT = "#FF6666"     # the "more structured" network of each pair
DARK = "#2B2B2B"       # the "less structured" network of each pair
EDGE_GREY = "#B5B5B5"
IN_GREY = "#8A8A8A"    # incoming connections of the focal unit (row a)


# ----------------------------------------------------------------------------
# Sketch networks (small, for illustration only)
# ----------------------------------------------------------------------------
def poisson_disc(n, rmin, rng):
    pts = []
    while len(pts) < n:
        p = rng.random(2)
        if all(np.hypot(*(p - q)) > rmin for q in pts):
            pts.append(p)
    return np.array(pts)


def neighbour_pairs(pts, max_rel_len=1.5):
    """Delaunay neighbours, without the long skinny edges along the hull."""
    pairs = set()
    for s in Delaunay(pts).simplices:
        pairs |= {tuple(sorted((s[a], s[b]))) for a, b in ((0, 1), (1, 2), (0, 2))}
    pairs = sorted(pairs)
    length = np.array([np.hypot(*(pts[i] - pts[j])) for i, j in pairs])
    return [e for e, l in zip(pairs, length) if l < max_rel_len * np.median(length)]


def pick_edges(n, cand, m, triangle_weight, rng, iters=6000, tri_target=0, cyclic=False):
    """Choose m of the candidate edges: maximise (or, with a negative weight,
    minimise) |triangles - tri_target| while keeping degrees even. With
    cyclic=True, only edge sets whose triangles can all be oriented as directed
    cycles are accepted (see cyclic_orientation)."""
    def score(mask):
        S = np.zeros((n, n))
        for (i, j), on in zip(cand, mask):
            if on:
                S[i, j] = S[j, i] = 1
        deg = S.sum(1)
        tri = np.trace(S @ S @ S) / 6
        reach = np.linalg.matrix_power(S + np.eye(n), n) > 0     # same component?
        n_comp = round((1 / reach.sum(1)).sum())
        s = triangle_weight * abs(tri - tri_target) - 0.6 * deg.var() - 4 * (n_comp - 1)
        if cyclic and cyclic_orientation(n, [e for e, on in zip(cand, mask) if on]) is None:
            s -= 1000
        return s, tri

    mask = np.zeros(len(cand), bool)
    mask[rng.choice(len(cand), m, replace=False)] = True
    best, tri = score(mask)
    for _ in range(iters):
        trial = mask.copy()
        trial[rng.choice(np.nonzero(mask)[0])] = False
        trial[rng.choice(np.nonzero(~mask)[0])] = True
        s, t = score(trial)
        if s >= best:
            mask, best, tri = trial, s, t
    return [e for e, on in zip(cand, mask) if on], int(tri)


def triangles_of(n, edges):
    S = np.zeros((n, n), bool)
    for i, j in edges:
        S[i, j] = S[j, i] = True
    return [(i, j, k) for i in range(n) for j in range(i + 1, n)
            for k in range(j + 1, n) if S[i, j] and S[j, k] and S[i, k]]


def cyclic_orientation(n, edges):
    """Direction (i, j) = i -> j for every edge that lies in a triangle, such
    that every triangle is a directed cycle; None if that is impossible (e.g.
    four fully connected units). Triangles sharing an edge are oriented one
    after another, each following an already directed edge."""
    todo, direction = triangles_of(n, edges), {}
    while todo:
        # prefer a triangle with an already directed edge (it fixes the rotation)
        t = next((t for t in todo if any(frozenset(e) in direction
                                         for e in zip(t, t[1:] + t[:1]))), todo[0])
        todo.remove(t)
        cycle = list(t)
        for a, b in zip(t, t[1:] + t[:1]):
            if direction.get(frozenset((a, b))) == (b, a):
                cycle = cycle[::-1]
                break
        for a, b in zip(cycle, cycle[1:] + cycle[:1]):
            if direction.setdefault(frozenset((a, b)), (a, b)) != (a, b):
                return None
    return direction


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def _clean(ax, title=None):
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, pad=3)


def _nodes(ax, pts, size=14, colors="white", edge=DARK):
    ax.scatter(pts[:, 0], pts[:, 1], s=size, c=colors, edgecolors=edge,
               linewidths=0.7, zorder=5)


def _link(ax, p, q, color, lw, rad=0.0, arrow=False, shrink=3.2, zorder=2, alpha=1):
    ax.add_patch(FancyArrowPatch(
        p, q, connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>" if arrow else "-", mutation_scale=5.5,
        shrinkA=shrink, shrinkB=shrink, color=color, lw=lw, alpha=alpha,
        zorder=zorder, capstyle="round"))


def draw_lattice_sketch(ax, sigma, title, seed, L=9, k=2, k_out=4, k_in=3,
                        mirror_shortest=False):
    """Lattice of units; one focal unit with k_out outgoing (red) and k_in
    incoming (grey) connections, all within the shaded disc, which marks the
    connectivity radius (2 sigma). mirror_shortest: move the shortest outgoing
    link to the mirror-image unit left of the focal unit (avoids overlapping links)."""
    rng = np.random.default_rng(seed)
    pts = np.array([(x, y) for x in range(L) for y in range(L)], float)
    focal = (L // 2) * L + L // 2

    def partners(i, n, radius=np.inf):
        d2 = ((pts - pts[i])**2).sum(1)
        p = np.exp(-d2 / (2 * sigma**2)) * (d2 <= radius**2)
        p[i] = 0
        return rng.choice(len(pts), n, replace=False, p=p / p.sum())

    ax.add_patch(Circle(pts[focal], 2 * sigma, fc=ACCENT, ec="none", alpha=0.16,
                        zorder=0, clip_on=True))
    for i in range(len(pts)):
        if i != focal:
            for j in partners(i, k):
                if j != focal:
                    _link(ax, pts[i], pts[j], EDGE_GREY, 0.55, rad=0.12, shrink=2)
    mine = partners(focal, k_out + k_in, radius=2 * sigma)
    targets, sources = mine[:k_out], mine[k_out:]
    if mirror_shortest:                  # pts[i] = (i // L, i % L)
        s = np.argmin(((pts[targets] - pts[focal])**2).sum(1))
        x, y = pts[targets[s]].astype(int)
        x = min(x, 2 * (L // 2) - x)     # left of the focal unit
        assert x * L + y not in mine, "mirrored target already linked"
        targets[s] = x * L + y
    for j in targets:
        _link(ax, pts[focal], pts[j], ACCENT, 1.2, rad=0.12, arrow=True, shrink=2.5,
              zorder=4)
    for j in sources:
        _link(ax, pts[j], pts[focal], IN_GREY, 1.0, rad=0.12, arrow=True, shrink=2.5,
              zorder=3)
    col = np.array(["white"] * len(pts), dtype=object)
    col[targets] = ACCENT
    col[focal] = DARK
    _nodes(ax, pts, size=11, colors=list(col))
    ax.set_xlim(-0.6, L - 0.4)
    ax.set_ylim(-0.6, L - 0.4)
    _clean(ax, title)


def make_clustering_sketches(seed=5, n=20, mean_degree=3.0):
    rng = np.random.default_rng(seed)
    pts = poisson_disc(n, 0.17, rng)
    cand = neighbour_pairs(pts)
    m = int(round(mean_degree * n / 2))
    clustered, _ = pick_edges(n, cand, m, +1.0, rng, cyclic=True)
    unclustered, _ = pick_edges(n, cand, m, -5.0, rng, tri_target=1)
    return pts, directed(n, clustered, rng), directed(n, unclustered, rng)


def directed(n, edges, rng):
    """Triangle edges as directed cycles, every other edge in a random direction."""
    cyc = cyclic_orientation(n, edges)
    assert cyc is not None, "triangles cannot all be directed cycles"
    return [cyc.get(frozenset(e), e if rng.random() < 0.5 else e[::-1]) for e in edges]


def draw_clustering_sketch(ax, pts, edges, title):
    for tri in triangles_of(len(pts), edges):
        ax.add_patch(Polygon(pts[list(tri)], fc=ACCENT, ec="none", alpha=0.35, zorder=1))
    for i, j in edges:                           # directed: i -> j
        _link(ax, pts[i], pts[j], DARK, 0.9, arrow=True, shrink=3.2)
    _nodes(ax, pts, size=20)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    _clean(ax, title)


def make_reciprocity_sketches(seed=3, n=16, n_directed=26, pairs_high=11, pairs_low=1,
                              extra_high=((11, 7),)):
    """Same units and (before add_missing_directions) the same number of
    directed connections in both sketches; only the number of reciprocated
    pairs differs. Afterwards every unit has at least one input and one output.
    extra_high: one-way links (source, target) added by hand to the high
    sketch (unit indices for this seed)."""
    rng = np.random.default_rng(seed)
    pts = poisson_disc(n, 0.2, rng)
    cand = neighbour_pairs(pts)
    out = []
    for n_pairs in (pairs_high, pairs_low):
        n_links = n_directed - n_pairs            # connected pairs of units
        links, _ = pick_edges(n, cand, n_links, -2.0, rng, iters=3000)
        order = rng.permutation(len(links))
        recip = [links[o] for o in order[:n_pairs]]
        oneway = [links[o] if rng.random() < 0.5 else links[o][::-1]
                  for o in order[n_pairs:]]
        out.append((recip, oneway))
    for i in (1, 0):                              # low, then high reciprocity
        recip, oneway = out[i]
        out[i] = (recip, add_missing_directions(n, cand, recip, oneway, rng))
    recip, oneway = out[0]
    linked = {frozenset(e) for e in recip + oneway}
    for e in extra_high:
        assert tuple(sorted(e)) in cand and frozenset(e) not in linked, f"{e}: not a free neighbour pair"
    out[0] = (recip, oneway + list(extra_high))
    return pts, out[0], out[1]


def add_missing_directions(n, cand, recip, oneway, rng):
    """Change the one-way links until no unit has only incoming or only
    outgoing links: add a link between unlinked neighbours where that helps,
    otherwise reverse an existing one-way link (for units whose neighbours are
    all linked already). Each step takes a move that leaves the fewest such
    units."""
    both = {i for e in recip for i in e}

    def n_lacking(ow):
        src, tgt = both | {i for i, _ in ow}, both | {j for _, j in ow}
        return len(src ^ tgt)

    oneway = list(oneway)
    while (bad := n_lacking(oneway)) > 0:
        linked = {frozenset(e) for e in recip + oneway}
        adds = [oneway + [(i, j)] for a, b in cand if frozenset((a, b)) not in linked
                for i, j in ((a, b), (b, a))]
        flips = [oneway[:k] + [e[::-1]] + oneway[k + 1:] for k, e in enumerate(oneway)]
        for moves in (adds, flips):
            scores = [n_lacking(ow) for ow in moves]
            if moves and min(scores) < bad:
                best = [ow for ow, sc in zip(moves, scores) if sc == min(scores)]
                oneway = best[rng.integers(len(best))]
                break
        else:
            raise AssertionError("could not give every unit both directions")
    return oneway


def draw_reciprocity_sketch(ax, pts, recip, oneway, title):
    for i, j in oneway:
        _link(ax, pts[i], pts[j], DARK, 0.8, arrow=True, shrink=3.4)
    for i, j in recip:
        _link(ax, pts[i], pts[j], ACCENT, 1.1, rad=0.22, arrow=True, shrink=3.4, zorder=3)
        _link(ax, pts[j], pts[i], ACCENT, 1.1, rad=0.22, arrow=True, shrink=3.4, zorder=3)
    _nodes(ax, pts, size=24)
    ax.set_xlim(-0.06, 1.06)
    ax.set_ylim(-0.06, 1.06)
    _clean(ax, title)


# ----------------------------------------------------------------------------
# The six sketches, by figure row
# ----------------------------------------------------------------------------
def sketch_rows():
    """{row letter: (draw_A, draw_B)}; each draw_* takes a matplotlib Axes."""
    pts_b, clustered, unclustered = make_clustering_sketches()
    pts_c, hi, lo = make_reciprocity_sketches()
    return {
        "a": (lambda ax: draw_lattice_sketch(ax, 0.75, "local", seed=1),
              lambda ax: draw_lattice_sketch(ax, 2.0, "less local", seed=2,
                                             mirror_shortest=True)),
        "b": (lambda ax: draw_clustering_sketch(ax, pts_b, clustered, "high transitivity"),
              lambda ax: draw_clustering_sketch(ax, pts_b, unclustered, "low transitivity")),
        "c": (lambda ax: draw_reciprocity_sketch(ax, pts_c, *hi, "high reciprocity"),
              lambda ax: draw_reciprocity_sketch(ax, pts_c, *lo, "low reciprocity")),
    }
