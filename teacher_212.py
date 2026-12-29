"""Teacher for Neural PID [2,1,2]: raw CCS redundancy with a 2-variable target.

Same estimator as iccs_mvn_fixed.Iccs_mvn (local co-information, kept where its sign and the signs of the three
changes in surprise agree), written as quadratic forms and averaged over scrambled Sobol points. CCS does not
change under invertible maps within a variable, so the six canonical numbers of Neural PID [2,2,1] are enough:
[rho_y, rho_1, B00, B01, B10, B11], with Y the 2-variable target, X1 the 2-variable source, x2 the scalar source."""
import os

import numba as nb
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

LN2 = np.log(2)


def cov(p):
    """5x5 covariance ordered [ya, yb, x1a, x1b, x2]"""
    r1, r2, a, b, c, d = p
    return np.array([[1, 0, a, b, r1], [0, 1, c, d, 0], [a, c, 1, 0, r2], [b, d, 0, 1, 0], [r1, 0, r2, 0, 1.]])


def swap(p):
    """The two 2-variable nodes exchanged"""
    return np.asarray(p)[..., [1, 0, 2, 4, 3, 5]]


def points(k, seed):
    """2^k standard normal points in 5 dimensions"""
    return ndtri(np.clip(qmc.Sobol(5, seed=seed).random_base2(k), 1e-12, 1 - 1e-12))


def _ratio(C, a, t):
    """log p(a|t) - log p(a) = c + z'Qz"""
    n = len(C); Q = np.zeros((n, n)); Ca = C[np.ix_(a, a)]
    F = C[np.ix_(a, t)] @ np.linalg.inv(C[np.ix_(t, t)]); K = Ca - F @ C[np.ix_(t, a)]
    L = np.zeros((len(a), n)); L[range(len(a)), a] = 1; L[:, t] -= F
    Q = -.5 * L.T @ np.linalg.inv(K) @ L; Q[np.ix_(a, a)] += .5 * np.linalg.inv(Ca)
    return .5 * (np.linalg.slogdet(Ca)[1] - np.linalg.slogdet(K)[1]), Q


@nb.njit(cache=True)
def _average(Z, q, c):
    t = 0.; w = np.zeros((3, 15))
    for f in range(3):
        k = 0
        for i in range(5):
            for j in range(i + 1): w[f, k] = q[f, i, j] + (q[f, j, i] if i != j else 0.); k += 1
    for n in range(len(Z)):
        x, y, b = c[0], c[1], c[2]; k = 0
        for i in range(5):
            for j in range(i + 1): u = Z[n, i] * Z[n, j]; x += w[0, k] * u; y += w[1, k] * u; b += w[2, k] * u; k += 1
        l = x + y - b
        if (x > 0 and y > 0 and b > 0 and l > 0) or (x < 0 and y < 0 and b < 0 and l < 0): t += l
    return t / len(Z)


def redundancy(C, s1, s2, t, Z):
    """Raw CCS redundancy (bits) of sources s1, s2 about t (index lists into C)"""
    L = np.linalg.cholesky(C); r = [_ratio(C, a, t) for a in (s1, s2, s1 + s2)]
    return _average(Z, np.stack([L.T @ x[1] @ L for x in r]), np.array([x[0] for x in r])) / LN2


def teacher(p, Z):
    return redundancy(cov(p), [2, 3], [4], [0, 1], Z)


def weak_cases(n, rng):
    """Weak scalar source (correlations log-uniform from 0.003 to 0.56), any cross block"""
    out = []
    while len(out) < n:
        q = lambda: np.linalg.qr(rng.standard_normal((2, 2)))[0]
        B = q() @ np.diag(rng.uniform(0, .97, 2) * rng.choice([1, .3], 2)) @ q().T; r = 10 ** rng.uniform(-2.5, -.25, 2)
        p = np.array([*r, *B.ravel()]); s = 1 if p[4] >= 0 else -1; u = 1 if p[3] >= 0 else -1; p[3] *= u; p[4] *= s; p[5] *= s * u
        if np.linalg.eigvalsh(cov(p))[0] > 1e-3: out.append(p)
    return np.array(out)


def spanning_cases(n, rng):
    """Every combination of signal and noise correlation. In whitened coordinates a [2,1,2] system is three free
    pairs: s, the canonical correlations of X1 with Y; a, the correlations of x2 with Y; and e, the noise
    correlations (partial correlations of x2 with X1 given Y). Directions are uniform. Each strength is, with equal
    chance, uniform in (0, 0.99) or log-uniform in (0.001, 0.99), independently of the others."""
    from neural_pid_221 import canonical_from_cov
    size = lambda k: np.where(rng.random((n, k)) < .5, rng.uniform(0, .99, (n, k)), 10 ** rng.uniform(-3, np.log10(.99), (n, k)))
    turn = lambda: (lambda t: np.column_stack([np.cos(t), np.sin(t)]))(rng.uniform(0, 2 * np.pi, n))
    s, a, e = size(2), size(1) * turn(), size(1) * turn()
    C = np.zeros((n, 5, 5)); C[:, range(5), range(5)] = 1; i = [0, 1]; j = [2, 3]
    C[:, i, j] = C[:, j, i] = s; C[:, i, 4] = C[:, 4, i] = a
    C[:, j, 4] = C[:, 4, j] = s * a + e * np.sqrt((1 - s ** 2) * (1 - (a ** 2).sum(1))[:, None])
    return canonical_from_cov(C)


def signal_noise(p):
    """(strength of a, strength of e) of canonical parameters; see spanning_cases"""
    p = np.asarray(p, float).reshape(-1, 6); U, s, V = np.linalg.svd(p[:, 2:].reshape(-1, 2, 2))
    a = U[:, 0] * p[:, :1]; x = V[:, :, 0] * p[:, 1:2]
    return np.abs(p[:, 0]), np.hypot(*((x - s * a) / np.sqrt(np.maximum((1 - s ** 2) * (1 - p[:, :1] ** 2), 1e-300))).T)


def batch(P, seed, path):
    """Rows [canonical parameters, redundancy]. Written whole or not at all, so a stopped run resumes."""
    if os.path.exists(path): return
    R = []
    for k in range(0, len(P), 200):
        Z = points(17, seed + k // 200); R += [(*p, teacher(p, Z)) for p in P[k:k + 200]]
    np.save(path + ".part.npy", np.array(R)); os.replace(path + ".part.npy", path)
