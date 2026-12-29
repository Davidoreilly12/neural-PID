"""
Neural PID [2,1,2] and [1,2,2]: amortised Gaussian(-copula) PID for one 2-variable source, one
scalar source and one 2-variable TARGET (5x5 covariance, pid_mvn varsizes [2, 1, 2] or [1, 2, 2]).

It completes Neural PID [2,2,1]: for two 2-variable nodes A, B and a scalar T, [2,2,1] gives the PID
with T as the target, and this model gives the PIDs with A or with B as the target. Pica et al. (2017)
need all three to split redundancy into source and non-source redundancy.

The network predicts only the raw CCS redundancy (Ince, 2017). I(X1;Y), I(X2;Y) and I(X1,X2;Y) are
exact closed forms, and the atoms come from the Williams-Beer lattice as in pid_mvn.calc_pi_mvn.

One network serves both orders: CCS redundancy is symmetric in the sources, so NeuralPID122Estimator
reorders the covariance, runs the [2,1,2] model and swaps the unique atoms back.

NOTE: raw CCS redundancy can exceed the information in either source, most of all with this target
size. The unique atoms are then negative (forcenn=False) or clipped (forcenn=True).

Usage
-----
    from neural_pid_212 import NeuralPID212Estimator, correlation_from_data
    est = NeuralPID212Estimator.load("neural_pid_212_output")
    C = correlation_from_data(X1, x2, Y, binary_source=True)   # X1 (N,2), x2 (N,), Y (N,2)
    res = est.predict_from_covariance(C, n_samples=len(Y))
    res["atoms"]       # [redundancy, unique_x1, unique_x2, synergy] in bits
"""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import erf

from neural_pid_221 import atom_pvalues, assemble_atoms, binary_indicator, canonical_from_cov, copnorm_cols, wishart_corr

LN2 = math.log(2.0)
PERM_212 = [3, 4, 0, 1, 2]        # [x1a, x1b, x2, ya, yb] -> [ya, yb, x1a, x1b, x2], the [2,2,1] layout
SOURCES = ([0, 1], [2])           # positions of the two sources in [2,1,2] order
TARGET = [3, 4]


def correlation_from_data(X1, X2, Y, binary_source=False):
    """5x5 correlation matrix [X1, X2, Y]. One source has 2 columns and the other 1; Y has 2 columns.
    Every variable is gcmi-copnormed, except a binary scalar source with binary_source=True (0/1)."""
    X1, X2, Y = (np.asarray(v).reshape(len(v), -1) for v in (X1, X2, Y))
    if sorted((X1.shape[1], X2.shape[1])) != [1, 2] or Y.shape[1] != 2:
        raise ValueError("Give one source with 2 columns, one with 1 column, and a target with 2 columns.")
    f = lambda X: binary_indicator(X[:, 0])[:, None] if binary_source and X.shape[1] == 1 else copnorm_cols(X)
    return np.corrcoef(np.column_stack([f(X1), f(X2), copnorm_cols(Y)]), rowvar=False)


def information(p):
    """From canonical parameters [rho_y, rho_1, B00, B01, B10, B11] (rho_y, rho_1: canonical correlation
    of the scalar source with Y and with X1; B: whitened Y x X1 block): I(X1;Y), I(X2;Y), I(X1,X2;Y) and
    I(X1;X2), in bits."""
    p = np.asarray(p, dtype=np.float64)
    ry, r1, a, b, c, d = np.moveaxis(p, -1, 0)
    m00, m11, m01 = 1 - a * a - c * c, 1 - b * b - d * d, -(a * b + c * d)
    det = m00 * m11 - m01 ** 2                               # det of [Y, X1]
    d0, d1 = r1 - a * ry, -b * ry
    q = (m11 * d0 ** 2 - 2 * m01 * d0 * d1 + m00 * d1 ** 2) / np.where(det > 0, det, np.inf)
    tiny = 1e-300
    I1 = -0.5 * np.log(np.maximum(det, tiny)) / LN2
    I2 = -0.5 * np.log1p(-np.clip(ry ** 2, 0, 1 - 1e-15)) / LN2
    I12 = -0.5 * np.log1p(-np.clip(r1 ** 2, 0, 1 - 1e-15)) / LN2
    I2_all = -0.5 * np.log1p(-np.clip(ry ** 2 + q, 0, 1 - 1e-15)) / LN2     # I(X2; Y, X1)
    return I1, I2, np.maximum(I1 + I2_all - I12, 0), I12


def output_scale(I1, I2, JMI):
    """The network predicts R / sqrt(u v), with u = I(X1;Y) + I(X1;Y|X2) and v = I(X2;Y) + I(X2;Y|X1).
    Neither the joint nor the single informations work: R stays above 0 when one source's own information
    goes to 0, and is minute next to a joint information dominated by the 2-variable source."""
    return np.sqrt((I1 + np.maximum(JMI - I2, 0)) * (I2 + np.maximum(JMI - I1, 0)))


def pid_features(p):
    """[direction of (rho_y, rho_1), strength, B00, B01, B10, B11, singular values of B,
    share of u and of v that is unconditional (see output_scale)]"""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 6)
    I1, I2, J, _ = information(p)
    s = np.hypot(p[:, 0], p[:, 1])
    phi = np.where(s > 0, np.arctan2(p[:, 1], p[:, 0]) / (np.pi / 2), 0.5)
    B = p[:, 2:]
    fro, det = (B ** 2).sum(1), B[:, 0] * B[:, 3] - B[:, 1] * B[:, 2]
    disc = np.sqrt(np.maximum(fro ** 2 - 4 * det ** 2, 0.0))
    u, v = I1 + np.maximum(J - I2, 0), I2 + np.maximum(J - I1, 0)
    return np.column_stack([2 * phi - 1, s, B, np.sqrt(np.maximum((fro + disc) / 2, 0)), np.sqrt(np.maximum((fro - disc) / 2, 0)),
                            2 * I1 / np.maximum(u, 1e-300) - 1, 2 * I2 / np.maximum(v, 1e-300) - 1])


def _gelu(x):
    """Exact (erf) GELU, identical to torch.nn.GELU()."""
    return 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))


class RedundancyNet:
    """Predicts raw CCS redundancy / output_scale. Weights: redundancy_net_212.npz (W0, b0, ...)."""

    def __init__(self, weights, n_threads=None, block=8_192):
        n = len([k for k in weights if k.startswith("W")])
        self.layers = [(np.asarray(weights[f"W{i}"], np.float64), np.asarray(weights[f"b{i}"], np.float64)) for i in range(n)]
        self.n_threads, self.block = n_threads or min(8, os.cpu_count() or 1), block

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


class NeuralPID212Estimator:
    """predict_from_covariance(C, n_samples) for one 5x5 matrix ordered [x1a, x1b, x2, ya, yb];
    predict_batch(Cs, n_samples) for many. Atoms: [R, unique_x1, unique_x2, S]."""

    def __init__(self, model, n_null=1000, p_value_thresh=0.05, seed=0):
        self.model, self.n_null, self.p_value_thresh = model, n_null, p_value_thresh
        self.rng = np.random.default_rng(seed)

    @classmethod
    def load(cls, model_dir="neural_pid_212_output", n_threads=None, **kw):
        return cls(RedundancyNet.load(Path(model_dir) / "redundancy_net_212.npz", n_threads=n_threads), **kw)

    def atoms_from_canonical(self, p, forcenn=True):
        """Returns (atoms [...,4], raw redundancy, I(X1;Y), I(X2;Y), I(X1,X2;Y))."""
        p = np.asarray(p, dtype=np.float64)
        I1, I2, J, _ = information(p)
        out = self.model(pid_features(p.reshape(-1, 6))).reshape(I1.shape) * output_scale(I1, I2, J)
        R = np.where((I1 <= 0) | (I2 <= 0), 0.0, out)        # CCS is exactly 0 if a source is unrelated to Y
        return assemble_atoms(R, I1, I2, J, forcenn), R, I1, I2, J

    def _null(self, C, zero, conditional, n_samples, n_null):
        """Wishart bootstrap from the observed matrix with one source (0 or 1) made unrelated to Y: on its
        own (conditional=False), or given the other source (True). The other source's relation to Y is kept,
        shrunk only if the matrix would otherwise not be positive definite."""
        z, o = SOURCES[zero], SOURCES[1 - zero]
        S = np.array(C, dtype=np.float64, copy=True)
        g = lambda a, b: S[:, a][:, :, b]
        if conditional:
            new = g(z, o) @ np.linalg.solve(g(o, o), g(o, TARGET))
        else:
            new = np.zeros((len(S), len(z), 2))
            K = g(o, TARGET)
            M = np.linalg.inv(S[:, :3, :3])[:, o][:, :, o]
            q = np.linalg.eigvals(np.linalg.solve(g(TARGET, TARGET), np.swapaxes(K, 1, 2) @ M @ K)).real.max(1)
            K = K * np.where(q > 0.999, np.sqrt(0.999 / np.maximum(q, 1e-300)), 1.0)[:, None, None]
            S[np.ix_(range(len(S)), o, TARGET)] = K
            S[np.ix_(range(len(S)), TARGET, o)] = np.swapaxes(K, 1, 2)
        S[np.ix_(range(len(S)), z, TARGET)] = new
        S[np.ix_(range(len(S)), TARGET, z)] = np.swapaxes(new, 1, 2)
        W = wishart_corr(S, n_samples, n_null, self.rng).reshape(-1, 5, 5)
        return canonical_from_cov(W[:, PERM_212][:, :, PERM_212]).reshape(len(S), n_null, 6)

    def predict_batch(self, Cs, n_samples, forcenn=True, n_null=None, p_value_thresh=None, max_rows=400_000):
        """Cs: (k,5,5) covariance or correlation matrices ordered [x1a, x1b, x2, ya, yb]. n_samples:
        effective sample size(s), used only for the nulls. Each atom is tested against a null under which it
        is 0: R, either source unrelated to Y; U1/U2, Y independent of that source given the other; S,
        either source adds nothing given the other. n_null=0 skips the tests."""
        Cs = np.asarray(Cs, dtype=np.float64).reshape(-1, 5, 5)
        d = np.sqrt(np.einsum("kii->ki", Cs))
        Cs = Cs / (d[:, :, None] * d[:, None, :])
        p = canonical_from_cov(Cs[:, PERM_212][:, :, PERM_212])
        atoms, R, I1, I2, J = self.atoms_from_canonical(p, forcenn)
        out = {"atoms": atoms, "atoms_raw": assemble_atoms(R, I1, I2, J, False), "mi_source1": I1, "mi_source2": I2, "jmi": J, "canonical": p}
        n_null = self.n_null if n_null is None else n_null
        thr = self.p_value_thresh if p_value_thresh is None else p_value_thresh
        if n_null and n_null > 0:
            n = np.broadcast_to(np.asarray(n_samples, dtype=np.float64), (len(p),))
            pv, mu, sd = (np.empty((len(p), 4)) for _ in range(3))
            step = max(1, max_rows // (4 * n_null))
            for i in range(0, len(p), step):
                sl = slice(i, i + step)
                ens = [self.atoms_from_canonical(self._null(Cs[sl], z, c, n[sl], n_null), forcenn)[0] for c in (False, True) for z in (0, 1)]
                pv[sl], mu[sl], sd[sl] = atom_pvalues(atoms[sl], *ens, n_null)
            out.update(null_mu=mu, null_sigma=sd, p_values=pv, significant_atoms=np.where(pv < thr, atoms, 0.0))
        return out

    def predict_from_covariance(self, C, n_samples, **kw):
        return {k: v[0] for k, v in self.predict_batch(np.asarray(C)[None], n_samples, **kw).items()}


PERM_122_TO_212 = [1, 2, 0, 3, 4]      # [x1, x2a, x2b, ya, yb] -> [x2a, x2b, x1, ya, yb]
_SWAP_ATOM_KEYS = ("atoms", "atoms_raw", "null_mu", "null_sigma", "p_values", "significant_atoms")


class NeuralPID122Estimator:
    """Same model for matrices ordered [x1, x2a, x2b, ya, yb] (varsizes [1,2,2]). Atoms are returned as
    [R, unique_x1, unique_x2, S] in YOUR order; `canonical` is reported for the [2,1,2] order."""

    def __init__(self, model, **kw):
        self.inner = NeuralPID212Estimator(model, **kw)

    @classmethod
    def load(cls, model_dir="neural_pid_212_output", n_threads=None, **kw):
        return cls(RedundancyNet.load(Path(model_dir) / "redundancy_net_212.npz", n_threads=n_threads), **kw)

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def predict_batch(self, Cs, n_samples, **kw):
        Cs = np.asarray(Cs, dtype=np.float64).reshape(-1, 5, 5)
        out = self.inner.predict_batch(Cs[:, PERM_122_TO_212][:, :, PERM_122_TO_212], n_samples, **kw)
        for key in _SWAP_ATOM_KEYS:
            if key in out:
                out[key] = out[key][..., [0, 2, 1, 3]]
        out["mi_source1"], out["mi_source2"] = out["mi_source2"], out["mi_source1"]
        return out

    def predict_from_covariance(self, C, n_samples, **kw):
        return {k: v[0] for k, v in self.predict_batch(np.asarray(C)[None], n_samples, **kw).items()}
