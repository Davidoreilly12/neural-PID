"""Training cases that span all signal and noise correlations, for the scalar-target models
[1,1,1], [1,2,1] and [2,2,1]. The training scripts add them to their own cases.

In whitened coordinates a system has two free parts:
  signal  a1, a2: the correlations of each source with the target T
  noise   N: the correlations between the sources given T
Each strength is drawn on its own (half uniform in 0-0.99, half log-uniform from 0.001 to 0.99),
in every direction. The teacher is the Iccs_mvn estimator averaged over two sets of 65,536
scrambled Sobol points (teacher_212.py; needs numba). Half the difference between the two sets
is stored as the teacher's error.
"""
import numpy as np

import neural_pid_121
import neural_pid_221
import teacher_212 as teacher

DIMS = {"111": (1, 1), "121": (1, 2), "221": (2, 2)}
N_CASES = {"train": 100_000, "validation": 10_000, "test": 10_000}
CHUNK = 1000


def _strength(n, k, rng):
    return np.where(rng.random((n, k)) < 0.5, rng.uniform(0, 0.99, (n, k)),
                    10 ** rng.uniform(-3, np.log10(0.99), (n, k)))


def _rotation(n, k, rng):
    g = rng.standard_normal((n, k, k))
    return np.linalg.qr(g)[0] * np.sign(rng.standard_normal((n, 1, k)))


def spanning_cases(model, n, rng):
    """Correlation matrices (n, d, d) and the model's own parameters for each."""
    d, e = DIMS[model]
    a1 = _rotation(n, d, rng)[:, :, 0] * _strength(n, 1, rng)
    a2 = _rotation(n, e, rng)[:, :, 0] * _strength(n, 1, rng)
    k = min(d, e)
    noise = np.einsum("nik,nk,njk->nij", _rotation(n, d, rng)[:, :, :k], _strength(n, k, rng),
                      _rotation(n, e, rng)[:, :, :k])
    chol = lambda v: np.linalg.cholesky(np.eye(v.shape[1]) - v[:, :, None] * v[:, None])
    B = a1[:, :, None] * a2[:, None] + chol(a1) @ noise @ np.swapaxes(chol(a2), 1, 2)
    C = np.zeros((n, d + e + 1, d + e + 1))
    i = np.arange(d + e + 1)
    C[:, i, i] = 1
    C[:, :d, d:-1], C[:, d:-1, :d] = B, np.swapaxes(B, 1, 2)
    C[:, :d, -1] = C[:, -1, :d] = a1
    C[:, d:-1, -1] = C[:, -1, d:-1] = a2
    if model == "111":
        return C, C[:, [0, 0, 1], [1, 2, 2]]
    return C, (neural_pid_121 if model == "121" else neural_pid_221).canonical_from_cov(C)


def _informations(C, d):
    logdet = lambda i: np.linalg.slogdet(C[:, i][:, :, i])[1]
    k = C.shape[1]
    x1, x2, t = list(range(d)), list(range(d, k - 1)), [k - 1]
    mi = lambda s: np.maximum(0.5 * (logdet(s) + logdet(t) - logdet(s + t)) / np.log(2), 0)
    return np.column_stack([mi(x1), mi(x2), mi(x1 + x2)])


def _chunk(model, C, p, seed):
    d, k = DIMS[model][0], C.shape[1]
    x1, x2, t = list(range(d)), list(range(d, k - 1)), [k - 1]
    R = []
    for j in range(0, len(C), 200):
        Z = [teacher.points(16, seed + 2 * (j // 200) + h) for h in (0, 1)]
        for c in C[j:j + 200]:
            M = np.eye(5)
            M[:k, :k] = c
            a, b = (teacher.redundancy(M, x1, x2, t, z) for z in Z)
            R.append(((a + b) / 2, abs(a - b) / 2))
    return np.column_stack([p, R, _informations(C, d), np.full(len(C), 3.0)])


def spanning_rows(model, part, n_jobs=-1):
    """Rows in the format of the model's training script, with generator code 3."""
    from joblib import Parallel, delayed
    x, y = list(DIMS).index(model), list(N_CASES).index(part)
    C, p = spanning_cases(model, N_CASES[part], np.random.default_rng(1000 + 10 * x + y))
    base = 100_000 * (3 * x + y + 1)
    return np.concatenate(Parallel(n_jobs=n_jobs, batch_size=1)(
        delayed(_chunk)(model, C[i:i + CHUNK], p[i:i + CHUNK], base + 10 * (i // CHUNK))
        for i in range(0, len(C), CHUNK)))
