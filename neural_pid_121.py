"""
Neural PID [1,2,1] and [2,1,1]: amortised exact Gaussian(-copula) PID for one scalar source,
one 2-variable source and one scalar target (4x4 covariance, pid_mvn varsizes [1, 2, 1] or
[2, 1, 1]).

The network predicts only the CCS redundancy (Ince, 2017) as a fraction of the joint mutual
information. I(X1;T), I(X2;T) and I(X1,X2;T) are exact closed forms, and the atoms come from
the Williams-Beer lattice as in pid_mvn.calc_pi_mvn. Atoms are in bits and sum exactly to
I(X1,X2;T).

The teacher is Iccs_mvn with full covariance blocks (see iccs_mvn_fixed.py: the original
Python port keeps only the diagonal of multivariate blocks).

One network serves both orders. CCS redundancy is symmetric in the two sources, so [2,1,1]
is [1,2,1] with the sources swapped: NeuralPID211Estimator reorders the covariance, runs
the [1,2,1] model and swaps the unique atoms (and their p-values) back.

Inference is pure NumPy/SciPy (no torch needed).

Usage
-----
    from neural_pid_121 import NeuralPID121Estimator, NeuralPID211Estimator, correlation_from_data

    est = NeuralPID121Estimator.load("neural_pid_121_output")      # X1: (N,) or (N,1), X2: (N,2)
    C = correlation_from_data(X1, X2, y, target="binary")          # or "continuous"
    res = est.predict_from_covariance(C, n_samples=len(y))
    res["atoms"]       # [redundancy, unique_x1, unique_x2, synergy] in bits
    res["p_values"]    # atom-specific p-values

    est = NeuralPID211Estimator.load("neural_pid_121_output")      # X1: (N,2), X2: (N,) or (N,1)
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import erf

try:
    import gcmi
except ImportError:          # only needed for correlation_from_data
    gcmi = None

LN2 = math.log(2.0)
MIN_DET = 1e-8
N_PARAMS = 4                 # canonical [rho1, rho2, b0, b1]
N_FEATURES = 6

__all__ = [
    "NeuralPID121Estimator",
    "NeuralPID211Estimator",
    "RedundancyNet",
    "correlation_from_data",
    "canonical_from_cov",
    "closed_form_mi",
    "assemble_atoms",
    "pid_features",
]


# ============================================================
# Canonical form and exact pieces
# ============================================================
# Order [x, ya, yb, t]: x the scalar source (source 1), y the 2-variable source (source 2).
# Iccs is invariant to invertible linear maps within a source, so x is standardised (sign
# chosen so that rho1 >= 0), y is whitened and rotated so its target vector is (rho2, 0), and
# its second axis is reflected so that b1 >= 0. A 4x4 covariance reduces to
# p = [rho1, rho2, b0, b1], with b = corr(x, whitened y).

def whitened_blocks(Cs):
    """(k,4,4) covariances ordered [x, ya, yb, t] -> b (k,2) = corr(x, whitened y),
    a1 (k,) = corr(x, t), a2 (k,2) = whitened y's target vector. Any whitening works."""
    Cs = np.asarray(Cs, dtype=np.float64).reshape(-1, 4, 4)
    d = np.sqrt(np.einsum("kii->ki", Cs))
    R = Cs / (d[:, :, None] * d[:, None, :])
    try:
        W = np.linalg.inv(np.linalg.cholesky(R[:, 1:3, 1:3]))
    except np.linalg.LinAlgError as e:
        raise ValueError("The 2-variable source's covariance block is singular (collinear variables).") from e
    a1 = R[:, 0, 3]
    a2 = np.einsum("kij,kj->ki", W, R[:, 1:3, 3])
    b = np.einsum("kij,kj->ki", W, R[:, 1:3, 0])
    return b, a1, a2


def canonical_from_whitened(b, a1, a2):
    """Rotate y so its target vector is (rho2, 0); flip x so rho1 >= 0; reflect y's second
    axis so b1 >= 0. Broadcasts over leading dims. Returns (..., 4) = [rho1, rho2, b0, b1]."""
    r2 = np.hypot(a2[..., 0], a2[..., 1])
    u = np.where(r2 > 0, a2[..., 0] / np.where(r2 > 0, r2, 1), 1.0)
    v = np.where(r2 > 0, a2[..., 1] / np.where(r2 > 0, r2, 1), 0.0)
    b0 = u * b[..., 0] + v * b[..., 1]                 # b in rotated coordinates (Q^T b)
    b1 = -v * b[..., 0] + u * b[..., 1]
    s = np.where(a1 < 0, -1.0, 1.0)
    return np.stack([np.abs(a1), r2, s * b0, np.abs(b1)], axis=-1)


def canonical_from_cov(Cs):
    return canonical_from_whitened(*whitened_blocks(Cs))


def cov_from_canonical(p):
    r1, r2, b0, b1 = p
    return np.array([[1, b0, b1, r1],
                     [b0, 1, 0, r2],
                     [b1, 0, 1, 0],
                     [r1, r2, 0, 1.0]])


def _cross_terms(p):
    r1, r2, b0, b1 = np.moveaxis(np.asarray(p, dtype=np.float64), -1, 0)
    det_s = 1.0 - b0 ** 2 - b1 ** 2          # det of the 3x3 source correlation matrix
    # R^2 = |a2|^2 + (rho1 - b.a2)^2 / (1 - |b|^2), a2 = (rho2, 0)
    rsq = r2 ** 2 + (r1 - b0 * r2) ** 2 / np.where(det_s > 0, det_s, np.inf)
    return r1, r2, rsq, det_s


def closed_form_mi(p):
    """I(X1;T), I(X2;T), I(X1,X2;T) in bits from canonical parameters (vectorised)."""
    r1, r2, rsq, _ = _cross_terms(p)
    I1 = -0.5 * np.log1p(-r1 ** 2) / LN2
    I2 = -0.5 * np.log1p(-r2 ** 2) / LN2
    JMI = -0.5 * np.log1p(-np.clip(rsq, 0.0, 1.0 - 1e-15)) / LN2
    return I1, I2, JMI


def valid_canonical(p, min_det=MIN_DET):
    r1, r2, rsq, det_s = _cross_terms(p)
    return (det_s > min_det) & (det_s * (1.0 - rsq) > min_det) & (r1 < 1) & (r2 < 1)


def wishart_corr(Sigma0, n_samples, n_draws, rng):
    """Sample correlation matrices of N Gaussian samples drawn from Sigma0 (Bartlett
    decomposition of Wishart(N-1, Sigma0)). Sigma0 (k,d,d), n_samples (k,) -> (k,n_draws,d,d)."""
    Sigma0 = np.asarray(Sigma0, dtype=np.float64)
    k, d, _ = Sigma0.shape
    df = np.maximum(np.asarray(n_samples, dtype=np.float64).reshape(k), d + 1.0) - 1.0
    L = np.linalg.cholesky(Sigma0)
    A = np.zeros((k, n_draws, d, d))
    il = np.tril_indices(d, -1)
    A[:, :, il[0], il[1]] = rng.standard_normal((k, n_draws, len(il[0])))
    dof = np.broadcast_to(df[:, None, None] - np.arange(d)[None, None, :], (k, n_draws, d))
    A[:, :, np.arange(d), np.arange(d)] = np.sqrt(rng.chisquare(dof))
    LA = np.einsum("kij,knjl->knil", L, A)
    W = LA @ np.swapaxes(LA, -1, -2)
    s = np.sqrt(np.einsum("...ii->...i", W))
    return W / (s[..., :, None] * s[..., None, :])


def atom_pvalues(obs, null_m1, null_m2, null_c1, null_c2, n_null):
    """Atom-specific p-values from four null ensembles of atoms (k, n_null, 4):
    m1/m2: source 1/2 has no marginal relation to T (R = 0 under either -> p_R = max);
    c1/c2: T independent of source 1/2 given the other (U1 from c1, U2 from c2,
    S needs both sources to add information -> p_S = max).
    Returns p (k,4) and the mean/SD of the null that gave each p."""
    def pv(null, o):
        return (1 + np.sum(null >= o[:, None] - 1e-15, axis=1)) / (n_null + 1)
    pr1, pr2 = pv(null_m1[..., 0], obs[:, 0]), pv(null_m2[..., 0], obs[:, 0])
    ps1, ps2 = pv(null_c1[..., 3], obs[:, 3]), pv(null_c2[..., 3], obs[:, 3])
    p = np.column_stack([np.maximum(pr1, pr2), pv(null_c1[..., 1], obs[:, 1]),
                         pv(null_c2[..., 2], obs[:, 2]), np.maximum(ps1, ps2)])
    nR = np.where((pr1 >= pr2)[:, None], null_m1[..., 0], null_m2[..., 0])
    nS = np.where((ps1 >= ps2)[:, None], null_c1[..., 3], null_c2[..., 3])
    nulls = np.stack([nR, null_c1[..., 1], null_c2[..., 2], nS], axis=-1)
    return p, nulls.mean(1), nulls.std(1)


def assemble_atoms(R_raw, I1, I2, JMI, forcenn=True):
    """Williams-Beer lattice exactly as calc_pi_mvn: R, U1, U2 clipped at 0 if forcenn, S never."""
    R = np.maximum(R_raw, 0.0) if forcenn else R_raw
    U1, U2 = I1 - R, I2 - R
    if forcenn:
        U1, U2 = np.maximum(U1, 0.0), np.maximum(U2, 0.0)
    S = JMI - R - U1 - U2
    return np.stack([R, U1, U2, S], axis=-1)


# ============================================================
# Preprocessing
# ============================================================

def copnorm_cols(X):
    """gcmi copula normalisation of each column of X (N x k)."""
    if gcmi is None:
        raise ImportError("gcmi is required: pip install 'gcmi @ git+https://github.com/robince/gcmi.git#subdirectory=python'")
    X = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    return np.asarray(gcmi.copnorm(X.T), dtype=np.float64).T


def binary_indicator(y):
    """Binary target as a 0/1 indicator (NOT copula-normalised)."""
    y = np.asarray(y)
    levels = np.unique(y)
    if len(levels) != 2:
        raise ValueError(f"Binary target needs exactly 2 levels, got {len(levels)}.")
    return (y == levels[1]).astype(np.float64)


def correlation_from_data(X1, X2, y, target="binary"):
    """4x4 correlation matrix [X1 columns, X2 columns, target] for one scalar source and one
    2-column source, in either order ([1,2,1] or [2,1,1]). Every source variable is
    gcmi-copnormed; binary target as a 0/1 indicator, continuous target copnormed."""
    X1 = np.asarray(X1, dtype=np.float64).reshape(len(X1), -1)
    X2 = np.asarray(X2, dtype=np.float64).reshape(len(X2), -1)
    if sorted((X1.shape[1], X2.shape[1])) != [1, 2]:
        raise ValueError("One source must have 1 column and the other 2.")
    Z = copnorm_cols(np.column_stack([X1, X2]))
    if target == "binary":
        zt = binary_indicator(y)
    elif target == "continuous":
        zt = copnorm_cols(y)[:, 0]
    else:
        raise ValueError("target must be 'binary' or 'continuous'")
    return np.corrcoef(np.column_stack([Z, zt]), rowvar=False)


# ============================================================
# Network (NumPy forward pass of the trained MLP)
# ============================================================

def pid_features(p):
    """[direction of (rho1, rho2) in [-1,1], strength s, 2*R^2-1, b0, b1, |b|]."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, N_PARAMS)
    r1, r2, rsq, _ = _cross_terms(p)
    s = np.hypot(r1, r2)
    phi = np.where(s > 0, np.arctan2(r2, r1) / (np.pi / 2), 0.5)
    nb = np.hypot(p[:, 2], p[:, 3])
    return np.column_stack([2 * phi - 1, s, 2 * np.clip(rsq, 0, 1) - 1, p[:, 2], p[:, 3], nb])


def _gelu(x):
    """Exact (erf) GELU, identical to torch.nn.GELU()."""
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


class RedundancyNet:
    """Predicts rho = raw CCS redundancy / I(X1,X2;T).
    Weights: redundancy_net_121.npz with W0, b0, ..., Wk, bk (W in torch layout: out x in).
    Row blocks run in parallel threads (NumPy/SciPy release the GIL)."""

    def __init__(self, weights, n_threads=None, block=8_192):
        n = len([k for k in weights if k.startswith("W")])
        self.layers = [(np.asarray(weights[f"W{i}"], np.float64), np.asarray(weights[f"b{i}"], np.float64))
                       for i in range(n)]
        self.n_threads = n_threads or min(8, os.cpu_count() or 1)
        self.block = block

    @classmethod
    def load(cls, path, **kw):
        with np.load(path) as w:
            return cls({k: w[k] for k in w.files}, **kw)

    def _mlp(self, x):
        for W, b in self.layers[:-1]:
            x = _gelu(x @ W.T + b)
        W, b = self.layers[-1]
        return (x @ W.T + b)[:, 0]

    def __call__(self, F):
        starts = range(0, len(F), self.block)
        if len(starts) > 1 and self.n_threads > 1:
            with ThreadPoolExecutor(self.n_threads) as pool:
                return np.concatenate(list(pool.map(lambda i: self._mlp(F[i:i + self.block]), starts)))
        return self._mlp(F) if len(F) else np.empty(0)


# ============================================================
# Estimators
# ============================================================

class NeuralPID121Estimator:
    """predict_from_covariance(C, n_samples) for one 4x4 matrix ordered
    [x1, x2a, x2b, target]; predict_batch(Cs, n_samples) for many at once.
    `model` is any callable mapping pid_features -> rho (NumPy RedundancyNet, or the torch
    model during training)."""

    def __init__(self, model, n_null=1000, p_value_thresh=0.05, seed=0):
        self.model = model
        self.n_null = n_null
        self.p_value_thresh = p_value_thresh
        self.rng = np.random.default_rng(seed)

    @classmethod
    def load(cls, model_dir="neural_pid_121_output", n_threads=None, **kw):
        return cls(RedundancyNet.load(Path(model_dir) / "redundancy_net_121.npz", n_threads=n_threads), **kw)

    def _raw_redundancy(self, p, JMI):
        p = np.asarray(p, dtype=np.float64)
        flat = p.reshape(-1, N_PARAMS)
        rho = self.model(pid_features(flat)) if len(flat) else np.empty(0)
        rho = rho.reshape(np.shape(JMI))
        zero = (p[..., 0] == 0) | (p[..., 1] == 0) | (JMI <= 0)
        return np.where(zero, 0.0, rho * JMI)

    def atoms_from_canonical(self, p, forcenn=True):
        """Returns (atoms [...,4], raw redundancy, I(X1;T), I(X2;T), I(X1,X2;T))."""
        I1, I2, JMI = closed_form_mi(p)
        R_raw = self._raw_redundancy(p, JMI)
        return assemble_atoms(R_raw, I1, I2, JMI, forcenn), R_raw, I1, I2, JMI

    def _n(self, n_samples):
        return np.maximum(np.asarray(n_samples, dtype=np.float64).reshape(-1, 1), 5.0)

    def null_canonical(self, b, n_samples, n_null):
        """Global null (T independent of both sources): target cross-correlations c = G u sqrt(R^2),
        G G^T the observed 3x3 source correlation, u uniform on the sphere and
        R^2 ~ Beta(3/2, (N-4)/2) (exact for Gaussian sources, any independent target)."""
        k = len(b)
        Cxx = np.zeros((k, 3, 3))
        Cxx[:, np.arange(3), np.arange(3)] = 1.0
        Cxx[:, 0, 1:] = b
        Cxx[:, 1:, 0] = b
        G = np.linalg.cholesky(Cxx)
        u = self.rng.standard_normal((k, n_null, 3))
        u /= np.linalg.norm(u, axis=-1, keepdims=True)
        rsq = self.rng.beta(1.5, (self._n(n_samples) - 4.0) / 2.0, size=(k, n_null))
        c = np.einsum("kij,knj->kni", G, u) * np.sqrt(rsq)[..., None]
        return canonical_from_whitened(np.broadcast_to(b[:, None], (k, n_null, 2)), c[..., 0], c[..., 1:])

    def marginal_null(self, b, a1, a2, zero, n_samples, n_null):
        """H0: source `zero` (1 or 2) has no correlation with T, with the other source's
        relation to T and the source block at their observed values (the other source's target
        correlations are shrunk only if needed to keep the matrix positive definite).
        Parametric bootstrap: sample correlation matrices from Wishart(N-1, Sigma0)."""
        k = len(b)
        S = np.zeros((k, 4, 4))
        S[:, np.arange(4), np.arange(4)] = 1.0
        S[:, 0, 1:3] = b
        S[:, 1:3, 0] = b
        if zero == 2:                       # keep x's target correlation
            q = a1 ** 2 / (1.0 - (b ** 2).sum(-1))
            keep = a1 * np.where(q > 0.999, np.sqrt(0.999 / np.maximum(q, 1e-300)), 1.0)
            S[:, 0, 3] = S[:, 3, 0] = keep
        else:                               # keep y's target vector
            M = np.eye(2) - b[:, :, None] * b[:, None, :]
            q = np.einsum("ki,ki->k", a2, np.linalg.solve(M, a2[..., None])[..., 0])
            keep = a2 * np.where(q > 0.999, np.sqrt(0.999 / np.maximum(q, 1e-300)), 1.0)[:, None]
            S[:, 1:3, 3] = keep
            S[:, 3, 1:3] = keep
        W = wishart_corr(S, n_samples, n_null, self.rng)
        return canonical_from_cov(W.reshape(-1, 4, 4)).reshape(k, n_null, N_PARAMS)

    def conditional_null(self, b, a1, a2, test, n_samples, n_null):
        """H0: T is independent of source `test` (1 or 2) given the other source. Exact for
        Gaussian data conditional on the observed sources and the other source's relation to T:
        the tested source's target correlations are (regression on the other) + L g sqrt(1-|a_other|^2),
        with L L' its residual covariance given the other source and g the partial correlation
        vector (uniform direction; |g|^2 ~ Beta(p/2, (N-4)/2), p = size of the tested source)."""
        k = len(b)
        n = self._n(n_samples)
        bb = np.broadcast_to(b[:, None], (k, n_null, 2))
        if test == 2:                       # y given x
            mean = b * a1[:, None]
            Sres = np.eye(2) - b[:, :, None] * b[:, None, :]
            L = np.linalg.cholesky(Sres)
            u = self.rng.standard_normal((k, n_null, 2))
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
            g2 = self.rng.beta(1.0, (n - 4.0) / 2.0, size=(k, n_null))
            scale = np.sqrt(np.maximum(1.0 - a1 ** 2, 0.0))[:, None]
            new = mean[:, None] + np.einsum("kij,knj->kni", L, u) * (np.sqrt(g2) * scale)[..., None]
            return canonical_from_whitened(bb, np.broadcast_to(a1[:, None], (k, n_null)), new)
        # x given y
        mean = np.einsum("ki,ki->k", b, a2)
        L = np.sqrt(np.maximum(1.0 - (b ** 2).sum(-1), 0.0))
        g = np.sqrt(self.rng.beta(0.5, (n - 4.0) / 2.0, size=(k, n_null)))
        g *= self.rng.choice([-1.0, 1.0], size=(k, n_null))
        scale = np.sqrt(np.maximum(1.0 - (a2 ** 2).sum(-1), 0.0))
        new = mean[:, None] + (L * scale)[:, None] * g
        return canonical_from_whitened(bb, new, np.broadcast_to(a2[:, None], (k, n_null, 2)))

    def predict_batch(self, Cs, n_samples, forcenn=True, n_null=None, p_value_thresh=None,
                      null="atom", max_rows=1_000_000):
        """Cs: (k, 4, 4) covariance/correlation matrices ordered [x1, x2a, x2b, target].
        n_samples: scalar or (k,) effective sample sizes (only used for the null).
        null="atom" (default): each atom is tested against a null under which it is 0
          (R: either source unrelated to T; U1/U2: T independent of that source given the
          other; S: either source adds nothing given the other). JMI: global null.
        null="global": every atom against "T unrelated to both sources"."""
        if null not in ("atom", "global"):
            raise ValueError("null must be 'atom' or 'global'")
        b, a1, a2 = whitened_blocks(Cs)
        p = canonical_from_whitened(b, a1, a2)
        atoms, R_raw, I1, I2, JMI = self.atoms_from_canonical(p, forcenn)
        out = {"atoms": atoms, "atoms_raw": assemble_atoms(R_raw, I1, I2, JMI, False),
               "mi_source1": I1, "mi_source2": I2, "jmi": JMI, "canonical": p}

        n_null = self.n_null if n_null is None else n_null
        thr = self.p_value_thresh if p_value_thresh is None else p_value_thresh
        if n_null and n_null > 0:
            k = len(p)
            n_samples = np.broadcast_to(np.asarray(n_samples, dtype=np.float64), (k,))
            pv = np.empty((k, 4)); p_jmi = np.empty(k)
            mu = np.empty((k, 4)); sd = np.empty((k, 4))
            step = max(1, max_rows // (n_null * (4 if null == "atom" else 1)))
            for i in range(0, k, step):
                sl = slice(i, min(k, i + step))
                ns = n_samples[sl]
                pg = self.null_canonical(b[sl], ns, n_null)            # global null (JMI)
                null_jmi = closed_form_mi(pg)[2]
                p_jmi[sl] = (1 + np.sum(null_jmi >= JMI[sl][:, None] - 1e-15, axis=1)) / (n_null + 1)
                if null == "global":
                    null_atoms = self.atoms_from_canonical(pg, forcenn)[0]
                    pv[sl] = (1 + np.sum(null_atoms >= atoms[sl][:, None, :] - 1e-15, axis=1)) / (n_null + 1)
                    mu[sl], sd[sl] = null_atoms.mean(1), null_atoms.std(1)
                else:
                    bs, x1, x2 = b[sl], a1[sl], a2[sl]
                    ens = [self.marginal_null(bs, x1, x2, 1, ns, n_null),
                           self.marginal_null(bs, x1, x2, 2, ns, n_null),
                           self.conditional_null(bs, x1, x2, 1, ns, n_null),
                           self.conditional_null(bs, x1, x2, 2, ns, n_null)]
                    ens = [self.atoms_from_canonical(e, forcenn)[0] for e in ens]
                    pv[sl], mu[sl], sd[sl] = atom_pvalues(atoms[sl], *ens, n_null)
            out.update(null_mu=mu, null_sigma=sd, p_values=pv, p_jmi=p_jmi,
                       significant_atoms=np.where(pv < thr, atoms, 0.0))
        return out

    def predict_from_covariance(self, C, n_samples, **kw):
        res = self.predict_batch(np.asarray(C)[None], n_samples, **kw)
        return {k: v[0] for k, v in res.items()}


# [2,1,1] order [x1a, x1b, x2, t] -> [1,2,1] order [x2, x1a, x1b, t]
PERM_211_TO_121 = [2, 0, 1, 3]
_SWAP_ATOM_KEYS = ("atoms", "atoms_raw", "null_mu", "null_sigma", "p_values", "significant_atoms")


class NeuralPID211Estimator:
    """Same model for covariances ordered [x1a, x1b, x2, target] (varsizes [2,1,1]).
    The sources are swapped into [1,2,1] order, and U1/U2 (with their nulls and p-values) and
    I(X1;T)/I(X2;T) are swapped back, so atoms are [R, unique_x1, unique_x2, S] in YOUR order.
    `canonical` is reported in the [1,2,1] parameterisation (rho1 belongs to the scalar x2)."""

    def __init__(self, model, **kw):
        self.inner = NeuralPID121Estimator(model, **kw)

    @classmethod
    def load(cls, model_dir="neural_pid_121_output", n_threads=None, **kw):
        return cls(RedundancyNet.load(Path(model_dir) / "redundancy_net_121.npz", n_threads=n_threads), **kw)

    def __getattr__(self, name):              # n_null, p_value_thresh, rng, ...
        return getattr(self.__dict__["inner"], name)

    def predict_batch(self, Cs, n_samples, **kw):
        Cs = np.asarray(Cs, dtype=np.float64).reshape(-1, 4, 4)
        out = self.inner.predict_batch(Cs[:, PERM_211_TO_121][:, :, PERM_211_TO_121], n_samples, **kw)
        for key in _SWAP_ATOM_KEYS:
            if key in out:
                out[key] = out[key][..., [0, 2, 1, 3]]
        out["mi_source1"], out["mi_source2"] = out["mi_source2"], out["mi_source1"]
        return out

    def predict_from_covariance(self, C, n_samples, **kw):
        res = self.predict_batch(np.asarray(C)[None], n_samples, **kw)
        return {k: v[0] for k, v in res.items()}
