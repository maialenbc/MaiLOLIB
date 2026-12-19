"""Generators and structural indicators of linear ordering problem (LOP) instances.

An LOP instance is an n x n matrix A. The objective of a permutation sigma is
f(sigma) = sum_{i<j} a_{sigma(i), sigma(j)}, to be maximised.

Generators:
    base_matrix(n, beta, distribution, rng)   antisymmetric matrix with ties
    cycles_instance(a, alpha, rng)            cycle-controlled instance
    np_instance(a, w)                         NP-controlled instance

Indicators:
    tie_proportion, density_3cycles, np_weight,
    reversed_edges (reversed_prop, reversed_ratio), indicators

Instance files (plain text, the format of the LOLIB library files):
    read_instance, write_instance
"""
import math

import numpy as np

# Distributions of the entries of the base matrix.
DISTRIBUTIONS = {
    "normal": lambda rng, size: rng.normal(0.0, 1.0, size),     # N(0, 1)
    "uniform": lambda rng, size: rng.uniform(-1.0, 1.0, size),   # U(-1, 1)
    "laplace": lambda rng, size: rng.laplace(0.0, 1.0, size),    # Laplace(0, 1)
}

# Differences a_ij - a_ji are rounded to this number of decimals before comparing
# them, so that floating-point noise is neither a tie nor an orientation.
DECIMALS = 10


# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------
def base_matrix(n, beta, distribution, rng):
    """Antisymmetric base matrix A.

    a_ij ~ distribution for i < j and a_ji = -a_ij; then each pair is tied
    (a_ij = a_ji = 0) independently with probability beta.
    """
    i, j = np.triu_indices(n, 1)
    upper = DISTRIBUTIONS[distribution](rng, i.size)
    upper[rng.random(i.size) < beta] = 0.0
    a = np.zeros((n, n))
    a[i, j] = upper
    a[j, i] = -upper
    return a + 0.0                    # turns -0.0 into 0.0


def cycles_instance(a, alpha, rng):
    """Cycle-controlled instance from the base matrix A.

    The magnitudes |a_ij| are oriented as a random permutation sigma (consistent matrix,
    no cycles), and then each pair is flipped (m_ij <-> m_ji) with probability alpha
    (induces cycles).
    The ties of A are kept.
    """
    n = a.shape[0]
    position = np.empty(n, dtype=int)
    position[rng.permutation(n)] = np.arange(n)
    m = np.abs(a) * np.sign(position[None, :] - position[:, None])   # + if i before j
    i, j = np.triu_indices(n, 1)
    flip = rng.random(i.size) < alpha
    m[i[flip], j[flip]], m[j[flip], i[flip]] = m[j[flip], i[flip]], m[i[flip], j[flip]]
    return m + 0.0


def np_instance(a, w):
    """NP-controlled instance from the base matrix A, with NP weight exactly w.

    M = sqrt(1 - w) P / sd(f_P) + sqrt(w) H / sd(f_H), where A = P + H is the
    P-NP decomposition of A. Var(f_M) = 1.
    """
    p, h = p_np_decomposition(a)
    return (np.sqrt(1 - w) * p / np.sqrt(lop_variance(p))
            + np.sqrt(w) * h / np.sqrt(lop_variance(h)))


def p_np_decomposition(a):
    """P-NP decomposition A = P + H (Benavides et al., 2025).

    Closed form of Benavides (2026, PhD thesis, Theorem 3.2):
    p_ij = ((n-1) r_i + c_i + r_j + (n-1) c_j) / (n (n-2)) and H = A - P, with r and
    c the row and column sums of A; both diagonals are zero.
    """
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    r, c = a.sum(axis=1), a.sum(axis=0)
    p = ((n - 1) * (r[:, None] + c[None, :]) + c[:, None] + r[None, :]) / (n * (n - 2))
    np.fill_diagonal(p, 0.0)
    h = a - p
    np.fill_diagonal(h, 0.0)
    return p, h


def lop_variance(a):
    """Variance of f over all permutations, for any matrix A: S / 6 + R / 3, with
        T = (A - A^T) / 2 its reduced form,
        S = sum_{i,j} t_ij^2, the sum of the squared entries of T,
        R = sum_i r_i(T)^2, the sum of the squared row sums of T.
    """
    a = np.asarray(a, dtype=float)
    t = (a - a.T) / 2
    return float((t ** 2).sum() / 6 + (t.sum(axis=1) ** 2).sum() / 3)


# ----------------------------------------------------------------------------
# Indicators. Any real matrix is accepted: matrices that are not antisymmetric
# (e.g. LOLIB) are handled through their reduced form (A - A^T) / 2, which has
# the same orientations, ties and weights.
# ----------------------------------------------------------------------------
def _upper_differences(a):
    """a_ij - a_ji for every pair i < j, rounded to DECIMALS."""
    a = np.asarray(a, dtype=float)
    return np.round(a - a.T, DECIMALS)[np.triu_indices(a.shape[0], 1)]


def tie_proportion(a):
    """Proportion of the n(n-1)/2 pairs that are tied (a_ij = a_ji)."""
    return float(np.mean(_upper_differences(a) == 0))


def density_3cycles(a):
    """Number of 3-cycles of the preference digraph (i -> j iff a_ij > a_ji),
    divided by C(n, 3)."""
    a = np.asarray(a, dtype=float)
    d = (np.round(a - a.T, DECIMALS) > 0).astype(float)
    n = d.shape[0]
    return float(np.sum((d @ d) * d.T) / 3 / math.comb(n, 3))


def np_weight(a):
    """Weight of the NP-hard component, W = Var(f_H) / Var(f_A) (0 if all pairs are tied).

    Closed form on the reduced form T = (A - A^T)/2: W = (n S - 2 R) / (n (S + 2 R)),
    with S = sum_{i,j} t_ij^2, the sum of the squared entries of T, and
    R = sum_i r_i(T)^2, the sum of the squared row sums of T.
    """
    a = np.asarray(a, dtype=float)
    t = (a - a.T) / 2
    n = t.shape[0]
    s, r = (t ** 2).sum(), (t.sum(axis=1) ** 2).sum()
    return float((n * s - 2 * r) / (n * (s + 2 * r))) if s + 2 * r > 0 else 0.0


def reversed_edges(a):
    """Edges oriented against the P component of A.

    Among the edges that are non-tied in A and oriented by P (p_ij != p_ji), an edge
    is reversed if sign(a_ij - a_ji) != sign(p_ij - p_ji). Returns
      proportion: reversed edges / considered edges,
      ratio:      mean |a_ij - a_ji| of the reversed edges / mean of the others,
    or NaN when they are undefined (see README).
    """
    p, _ = p_np_decomposition(a)
    d_a, d_p = _upper_differences(a), _upper_differences(p)
    considered = (d_a != 0) & (d_p != 0)
    if not considered.any():
        return np.nan, np.nan
    rev = considered & (np.sign(d_a) != np.sign(d_p))
    kept = considered & ~rev
    proportion = rev.sum() / considered.sum()
    if rev.any() and kept.any():
        ratio = np.abs(d_a[rev]).mean() / np.abs(d_a[kept]).mean()
    else:
        ratio = np.nan
    return float(proportion), float(ratio)


def indicators(a):
    """All the indicators of an instance, as a dict."""
    proportion, ratio = reversed_edges(a)
    return {"tie_prop": tie_proportion(a),
            "density_3cycles": density_3cycles(a),
            "np_weight": np_weight(a),
            "reversed_prop": proportion,
            "reversed_ratio": ratio}


# ----------------------------------------------------------------------------
# Instance files: plain text (any extension) with n followed by the n x n entries
# row by row, separated by whitespace; the format of the LOLIB library files.
# ----------------------------------------------------------------------------
def read_instance(path):
    with open(path) as f:
        tokens = f.read().split()
    n = int(tokens[0])
    return np.array(tokens[1:1 + n * n], dtype=float).reshape(n, n)


def write_instance(path, a):
    """Values are written with the shortest representation that reads back exactly."""
    rows = [" ".join(np.format_float_positional(x + 0.0, unique=True, trim="-") for x in row)
            for row in np.asarray(a, dtype=float)]
    with open(path, "w") as f:
        f.write(f"{len(rows)}\n" + "\n".join(rows) + "\n")
