# ============================================================
# NEURAL PID [1,2,1] / [2,1,1]: AMORTISED EXACT GAUSSIAN PID FOR ONE SCALAR SOURCE,
# ONE 2-VARIABLE SOURCE AND ONE TARGET
#
# Same design as the [1,1,1] and [2,2,1] Neural PIDs:
#   - The network learns ONLY the Monte Carlo CCS redundancy (Iccs_mvn) as a fraction of
#     the joint MI. I(X1;T), I(X2;T), I(X1,X2;T) are exact closed forms and the lattice is
#     applied as calc_pi_mvn does (forcenn clips R, U1, U2, not S).
#   - The teacher is the CORRECTED Iccs_mvn (full covariance blocks; see iccs_mvn_fixed.py).
#
# Canonical input (exact): x standardised with rho1 >= 0, y whitened and rotated so its
# target vector is (rho2, 0), second axis reflected so b1 >= 0 -> p = [rho1, rho2, b0, b1].
#
# One network serves [1,2,1] and [2,1,1]: CCS redundancy is symmetric in the two sources,
# so [2,1,1] is [1,2,1] with the sources swapped (NeuralPID211Estimator in neural_pid_121.py).
#
# The math shared with inference (canonical form, closed forms, nulls, estimators) is
# imported from neural_pid_121.py, so training and inference cannot drift apart.
# ============================================================

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import scipy.special as sps        # used as sps.ndtri (a bare ufunc import does not pickle into joblib workers)
import scipy.linalg as sla

sys.path.insert(0, str(Path(__file__).resolve().parent))
from neural_pid_121 import (                       # noqa: E402
    LN2, N_FEATURES, N_PARAMS, NeuralPID121Estimator, NeuralPID211Estimator,
    assemble_atoms, canonical_from_cov, canonical_from_whitened, closed_form_mi,
    correlation_from_data, cov_from_canonical, pid_features, valid_canonical,
)

try:
    from joblib import Parallel, delayed
    HAVE_JOBLIB = True
except ImportError:
    HAVE_JOBLIB = False

sys.path.insert(0, "/content/PyPID_mvn")
try:
    import iccs_mvn_fixed          # corrected pid_mvn port; only used to cross-check the teacher
except ImportError:
    iccs_mvn_fixed = None

from spanning_data import spanning_rows

# ============================================================
# CONFIGURATION
# ============================================================

CONFIG = {
    "output_dir": "/content/drive/MyDrive/neural_pid_121_output",
    "n_train": 100_000,
    "n_val": 10_000,
    "n_test": 10_000,
    "teacher_nmc": 200_000,         # Monte Carlo samples per teacher example (pid_mvn uses 100,000)
    "mix": (0.3, 0.5, 0.2),         # (uniform, weak-target, from simulated data)
    "s_min": 1e-3,                  # smallest target strength hypot(rho1, rho2) sampled
    "min_det": 1e-8,                # reject near-singular covariance matrices
    "data_n_min": 20,
    "data_n_max": 20_000,
    # Network.
    "hidden_dim": 128,
    "n_hidden_layers": 4,
    "batch_size": 1024,
    "epochs": 300,
    "learning_rate": 1e-3,
    "weight_decay": 1e-6,
    "model_error_floor": 0.05,      # floor on the per-example noise SD (R/JMI units) in the loss weights
    "checkpoint_every": 10,
    # Generation.
    "n_jobs": -1,
    "chunk": 100,
    "seed": 42,
    # Inference defaults.
    "n_null": 1000,
    "p_value_thresh": 0.05,
}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 1. THE EXACT CCS REDUNDANCY (TEACHER)
# ============================================================

def _log_ratio(a, t, Caa, cat):
    """log p(a | t) - log p(a) for Gaussian a (n x k) and unit-variance target t (n,)."""
    La = np.linalg.cholesky(Caa)
    Lc = np.linalg.cholesky(Caa - np.outer(cat, cat))
    za = sla.solve_triangular(La, a.T, lower=True, check_finite=False)
    zc = sla.solve_triangular(Lc, (a - t[:, None] * cat).T, lower=True, check_finite=False)
    return (-0.5 * (zc * zc).sum(0) + 0.5 * (za * za).sum(0)
            - np.log(np.diag(Lc)).sum() + np.log(np.diag(La)).sum())


def iccs_cov(C, idx1, idx2, nmc, rng, z=None):
    """Raw CCS redundancy (bits) and Monte Carlo SE for a 4x4 covariance whose target is
    the last variable and whose sources are idx1, idx2 (lists). Same estimator as Iccs_mvn
    (local co-information kept where sign(dhx) = sign(dhy) = sign(dhxy) = sign(lnii),
    averaged over all samples), with full covariance blocks."""
    C = np.asarray(C, dtype=np.float64)
    d = np.sqrt(np.diag(C))
    if z is None:
        z = rng.standard_normal((nmc, 4)) @ np.linalg.cholesky(C).T
    z = z / d
    Rm = C / np.outer(d, d)
    t = z[:, 3]
    f = lambda idx: _log_ratio(z[:, idx], t, Rm[np.ix_(idx, idx)], Rm[idx, 3])
    dhx, dhy, dhxy = f(list(idx1)), f(list(idx2)), f(list(idx1) + list(idx2))
    lnii = dhx + dhy - dhxy
    sx = np.sign(dhx)
    keep = (sx == np.sign(lnii)) & (sx == np.sign(dhy)) & (sx == np.sign(dhxy))
    lnii = np.where(keep, lnii, 0.0)
    return lnii.mean() / LN2, lnii.std(ddof=1) / math.sqrt(len(lnii)) / LN2


def iccs_redundancy(p, nmc, rng, z=None):
    """Teacher on canonical parameters (same estimator as iccs_cov). In canonical coordinates
    y's target vector is (rho2, 0) with identity covariance, so dhy only involves y's first
    axis. Exactly 0 when either source is unrelated to T."""
    r1, r2 = float(p[0]), float(p[1])
    if r1 == 0.0 or r2 == 0.0:
        return 0.0, 0.0
    C = cov_from_canonical(p)
    if z is None:
        z = rng.standard_normal((nmc, 4)) @ np.linalg.cholesky(C).T
    x, t = z[:, :3], z[:, 3]
    v1, v2 = 1.0 - r1 * r1, 1.0 - r2 * r2
    dhx = -0.5 * math.log(v1) - (x[:, 0] - r1 * t) ** 2 / (2 * v1) + 0.5 * x[:, 0] ** 2
    dhy = -0.5 * math.log(v2) - (x[:, 1] - r2 * t) ** 2 / (2 * v2) + 0.5 * x[:, 1] ** 2
    Cxx, c = C[:3, :3], C[:3, 3]
    Ccond = Cxx - np.outer(c, c)
    e = x - t[:, None] * c
    dhxy = (-0.5 * (np.linalg.slogdet(Ccond)[1] - np.linalg.slogdet(Cxx)[1])
            - 0.5 * np.einsum("ni,ij,nj->n", e, np.linalg.inv(Ccond), e, optimize=True)
            + 0.5 * np.einsum("ni,ij,nj->n", x, np.linalg.inv(Cxx), x, optimize=True))
    lnii = dhx + dhy - dhxy
    sx = np.sign(dhx)
    keep = (sx == np.sign(lnii)) & (sx == np.sign(dhy)) & (sx == np.sign(dhxy))
    lnii = np.where(keep, lnii, 0.0)
    return lnii.mean() / LN2, lnii.std(ddof=1) / math.sqrt(len(lnii)) / LN2


def _valid(p):
    return valid_canonical(p, CONFIG["min_det"])


# ============================================================
# 2. TRAINING DISTRIBUTION
# ============================================================

def vine_corr(d, rng, lim=0.99):
    """Random d x d correlation matrix from partial correlations drawn uniformly in
    (-lim, lim) (C-vine; Lewandowski, Kurowicka & Joe 2009). Always valid, and every
    pairwise correlation can reach +-lim. Variable order is shuffled."""
    P = np.zeros((d, d))
    S = np.eye(d)
    for k in range(d - 1):
        for i in range(k + 1, d):
            P[k, i] = rng.uniform(-lim, lim)
            r = P[k, i]
            for l in range(k - 1, -1, -1):
                r = r * math.sqrt((1 - P[l, i] ** 2) * (1 - P[l, k] ** 2)) + P[l, i] * P[l, k]
            S[k, i] = S[i, k] = r
    perm = rng.permutation(d)
    return S[np.ix_(perm, perm)]


def _random_corr4(rng):
    if rng.random() < 0.5:
        return vine_corr(4, rng)
    A = rng.standard_normal((4, int(rng.integers(4, 11))))
    return A @ A.T


def uniform_example(rng):
    """Random 4x4 covariance: vine (full range of every correlation) or A A^T."""
    while True:
        p = canonical_from_cov(_random_corr4(rng)[None])[0]
        if _valid(p):
            return p


def weak_example(rng):
    """Canonical parameters drawn directly: |b| uniform or close to 1, target strength s
    log-uniform down to s_min, extra density near the axes (one source nearly unrelated)."""
    while True:
        nb = 1 - 10 ** rng.uniform(-4, -1) if rng.random() < 0.2 else rng.uniform(0, 1)
        psi = rng.uniform(0, 2 * np.pi)
        b = nb * np.array([math.cos(psi), math.sin(psi)])
        u = rng.random()
        if u < 0.7:
            th = rng.uniform(0, np.pi / 2)
        else:
            small = 10 ** rng.uniform(-4, math.log10(0.2))
            th = small if u < 0.85 else np.pi / 2 - small
        s = 10 ** rng.uniform(math.log10(CONFIG["s_min"]), 0)
        p = canonical_from_whitened(b, np.array(s * math.cos(th)), np.array([s * math.sin(th), 0.0]))
        if _valid(p):
            return p


def _synthetic_signal(sub, rng, freqs, t):
    phase = rng.uniform(0, 2 * np.pi, len(freqs))
    amp = rng.uniform(0.5, 1.0, len(freqs))
    sig = (amp[:, None] * np.sin(2 * np.pi * freqs[:, None] * t[None, :] + phase[:, None])).sum(0)
    sig -= sig.mean()
    sd = sig.std()
    return sig / sd if sd > 0 else sig


def simulate_emg_121(n, rng):
    """EMG simulator with three channels (one for the scalar source, two for the other).
    Signal correlations: one channel's envelope is gated by the binary task y1; each other
    channel is gated by a copy of y1 that agrees with it with signal correlation drawn
    uniformly in (-0.99, 0.99). Noise correlations: a 3x3 matrix whose partial correlations
    are drawn uniformly in (-0.99, 0.99). Channel order is shuffled."""
    sig_corr = np.concatenate([[1.0], rng.uniform(-0.99, 0.99, 2)])
    trials = max(1, min(100, n // 100))
    sub = max(10, n // trials)
    freqs = np.arange(1, 151, dtype=np.float64)
    t = np.arange(sub, dtype=np.float64) / sub
    e = np.stack([np.concatenate([_synthetic_signal(sub, rng, freqs, t) for _ in range(trials)])
                  for _ in range(3)], axis=1)
    noise = rng.standard_normal((sub * trials, 3)) @ np.linalg.cholesky(vine_corr(3, rng)).T
    y1 = np.tile(np.concatenate([np.zeros(sub), np.ones(sub)]), trials)[: sub * trials]
    gates = []
    for sc in sig_corr:
        agree = rng.random(len(y1)) < abs(sc)
        gates.append(np.where(agree, y1, 1 - y1) if sc >= 0 else np.where(agree, 1 - y1, y1))
    X = e * np.stack(gates, axis=1)[:, rng.permutation(3)] + noise
    return X[:n, :1], X[:n, 1:], y1[:n]


def data_example(rng):
    """Covariance computed from simulated data at finite N (sampling noise included)."""
    while True:
        n = int(10 ** rng.uniform(math.log10(CONFIG["data_n_min"]), math.log10(CONFIG["data_n_max"])))
        kind = rng.integers(3)
        if kind == 0:
            X1, X2, y = simulate_emg_121(n, rng)
            target = "binary"
        else:
            C = _random_corr4(rng)
            d = np.sqrt(np.diag(C)); C = C / np.outer(d, d)
            k = 10 ** rng.uniform(-2, 0)                  # weaken the target
            C[:3, 3] *= k; C[3, :3] *= k
            Z = rng.standard_normal((n, 4)) @ np.linalg.cholesky(C).T
            X1, X2 = Z[:, :1], Z[:, 1:3]
            if kind == 1:                                  # binary target, random prevalence
                prev = 10 ** rng.uniform(-2, math.log10(0.5))
                y = (Z[:, 3] > sps.ndtri(1 - prev)).astype(np.int8)
                target = "binary"
            else:
                y = Z[:, 3]
                target = "continuous"
        if target == "binary" and min(np.sum(y == 0), np.sum(y != 0)) < 2:
            continue
        C = correlation_from_data(X1, X2, y, target)
        if not np.all(np.isfinite(C)):
            continue
        try:
            p = canonical_from_cov(C[None])[0]
        except ValueError:
            continue
        if _valid(p):
            return p


GENERATORS = (uniform_example, weak_example, data_example)
N_COLS = 10      # rho1, rho2, b0, b1, R_raw, R_se, I1, I2, JMI, generator id


def generate_chunk(n, seed, nmc, mix):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, N_COLS))
    cum = np.cumsum(mix)
    for i in range(n):
        kind = int(np.searchsorted(cum, rng.random() * cum[-1], side="right"))
        p = GENERATORS[kind](rng)
        R, se = iccs_redundancy(p, nmc, rng)
        I1, I2, JMI = closed_form_mi(p)
        out[i] = (*p, R, se, I1, I2, JMI, kind)
    return out


def generate_dataset(name, n_examples, seed_offset):
    out_dir = Path(CONFIG["output_dir"])
    final = out_dir / f"{name}.npz"
    if final.exists():
        print(f"Loading existing {name} set: {final}")
        return np.load(final)["rows"]

    partial = out_dir / f"{name}_partial.npz"
    chunk = CONFIG["chunk"]
    sizes = [min(chunk, n_examples - i) for i in range(0, n_examples, chunk)]
    rows = np.load(partial)["rows"] if partial.exists() else np.zeros((0, N_COLS))
    done = int(np.searchsorted(np.cumsum(sizes), len(rows), side="right"))
    rows = rows[: int(np.sum(sizes[:done]))]
    if done:
        print(f"Resuming {name}: {len(rows):,}/{n_examples:,}")

    n_jobs = CONFIG["n_jobs"] if HAVE_JOBLIB else 1
    per_round = 4 * (max(1, torch.get_num_threads()) if n_jobs == -1 else max(1, n_jobs))
    t0 = time.time()
    base = CONFIG["seed"] * 1_000_003 + seed_offset
    for start in range(done, len(sizes), per_round):
        idx = range(start, min(start + per_round, len(sizes)))
        args = [(sizes[k], base + k, CONFIG["teacher_nmc"], CONFIG["mix"]) for k in idx]
        if HAVE_JOBLIB and n_jobs != 1:
            parts = Parallel(n_jobs=n_jobs)(delayed(generate_chunk)(*a) for a in args)
        else:
            parts = [generate_chunk(*a) for a in args]
        rows = np.vstack([rows] + parts)
        np.savez_compressed(partial, rows=rows)
        rate = (len(rows) - sum(sizes[:done])) / max(time.time() - t0, 1e-9)
        print(f"\r  {name}: {len(rows):,}/{n_examples:,} ({rate:,.1f}/s)", end="")
    print()
    # Cases spanning all signal and noise correlations (spanning_data.py).
    rows = np.concatenate([rows, spanning_rows("121", name)])
    np.savez_compressed(final, rows=rows)
    if partial.exists():
        partial.unlink()
    return rows


# ============================================================
# 3. NETWORK AND TRAINING
# ============================================================

class RedundancyNet(nn.Module):
    """Predicts rho = R_raw / JMI from pid_features (6 inputs)."""

    def __init__(self, hidden_dim=128, n_hidden_layers=4):
        super().__init__()
        layers = [nn.Linear(N_FEATURES, hidden_dim), nn.GELU()]
        for _ in range(n_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU()]
        layers.append(nn.Linear(hidden_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, f):
        return self.mlp(f).squeeze(-1)


class TorchRho:
    """Adapter so the estimator can call the torch model on NumPy features."""

    def __init__(self, model, device):
        self.model, self.device = model.eval(), device

    def __call__(self, F, batch=262_144):
        out = np.empty(len(F))
        with torch.no_grad():
            for i in range(0, len(F), batch):
                x = torch.tensor(F[i:i + batch], dtype=torch.float64, device=self.device)
                out[i:i + batch] = self.model(x).cpu().numpy()
        return out


def training_arrays(rows):
    p, R, se, JMI = rows[:, :4], rows[:, 4], rows[:, 5], rows[:, 8]
    ok = (JMI > 1e-12) & (p[:, 0] > 0) & (p[:, 1] > 0) & np.isfinite(R) & np.isfinite(se)
    F = pid_features(p[ok])
    rho = R[ok] / JMI[ok]
    se_rho = se[ok] / JMI[ok]
    w = 1.0 / (se_rho ** 2 + CONFIG["model_error_floor"] ** 2)
    return F, rho, w / w.mean()


def train_model(model, train, val, device):
    out_dir = Path(CONFIG["output_dir"])
    to_t = lambda a: torch.tensor(a, dtype=torch.float64)
    train_ds = torch.utils.data.TensorDataset(*(to_t(a) for a in train))
    val_ds = torch.utils.data.TensorDataset(*(to_t(a) for a in val))
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=8192)

    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG["epochs"], eta_min=1e-6)
    ckpt_path = out_dir / "checkpoint.pt"
    best, history, start = np.inf, [], 0
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, history, start = ck["best"], ck["history"], ck["epoch"] + 1
        print(f"Resuming training at epoch {start + 1}")

    def wmse(xb, yb, wb):
        return torch.mean(wb * (model(xb) - yb) ** 2)

    for epoch in range(start, CONFIG["epochs"]):
        model.train()
        tl = []
        for xb, yb, wb in train_loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            opt.zero_grad()
            loss = wmse(xb, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl.append(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = np.mean([wmse(x.to(device), y.to(device), w.to(device)).item() for x, y, w in val_loader])
        history.append((epoch, float(np.mean(tl)), float(vl)))
        if (epoch + 1) % 10 == 0 or epoch == start:
            print(f"Epoch {epoch + 1:4d}/{CONFIG['epochs']} | train {np.mean(tl):.5e} | val {vl:.5e}", flush=True)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), out_dir / "redundancy_net_best.pt")
        if (epoch + 1) % CONFIG["checkpoint_every"] == 0:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "best": best, "history": history, "epoch": epoch}, ckpt_path)
    np.save(out_dir / "training_history.npy", np.asarray(history))
    model.load_state_dict(torch.load(out_dir / "redundancy_net_best.pt", map_location=device))
    return history


# ============================================================
# 4. EVALUATION
# ============================================================

def _random_within_source_map(C, rng):
    """Random invertible linear maps within each source ([x | ya, yb]) and a rescaled target."""
    M = np.zeros((4, 4))
    M[0, 0] = rng.uniform(0.2, 5) * rng.choice([-1, 1])
    M[1:3, 1:3] = rng.standard_normal((2, 2)) + 2 * np.eye(2)
    M[3, 3] = rng.uniform(0.2, 5) * rng.choice([-1, 1])
    return M @ C @ M.T


def _random_cov4(rng):
    A = rng.standard_normal((4, 6))
    return A @ A.T


def evaluate(est, test_rows, out_dir):
    report = {}
    names = ["R", "U1", "U2", "S"]
    p, R_t, se_t, I1, I2, JMI = test_rows[:, :4], test_rows[:, 4], test_rows[:, 5], *test_rows[:, 6:9].T

    # 4a. Test set vs teacher, binned by the strongest source-target correlation.
    pred, R_raw_p, *_ = est.atoms_from_canonical(p, forcenn=True)
    teach = assemble_atoms(R_t, I1, I2, JMI, True)
    strength = np.maximum(p[:, 0], p[:, 1])
    bins = [0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    print("\nTest set: network vs single teacher run (bits). 'excess' removes the teacher's own MC noise.")
    print(f"{'max rho bin':>14} {'n':>6} {'mean JMI':>10} {'teacher se(R)':>13} "
          + " ".join(f"{'MAE ' + n:>10}" for n in names) + f" {'excess RMSE R':>14}")
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (strength > lo) & (strength <= hi)
        if m.sum() == 0:
            continue
        mae = np.abs(pred[m] - teach[m]).mean(0)
        excess = math.sqrt(max(np.mean((R_raw_p[m] - R_t[m]) ** 2) - np.mean(se_t[m] ** 2), 0.0))
        print(f"{f'({lo}, {hi}]':>14} {m.sum():6d} {JMI[m].mean():10.2e} {se_t[m].mean():13.2e} "
              + " ".join(f"{v:10.2e}" for v in mae) + f" {excess:14.2e}")
        rows.append(dict(bin=f"({lo},{hi}]", n=int(m.sum()), mean_jmi=float(JMI[m].mean()),
                         teacher_se=float(se_t[m].mean()), excess_rmse_R=excess,
                         **{f"mae_{n}": float(v) for n, v in zip(names, mae)}))
    report["test_by_strength"] = rows
    report["test_mae_all"] = {n: float(v) for n, v in zip(names, np.abs(pred - teach).mean(0))}

    # 4b. Unrelated target -> all atoms exactly 0; one unrelated source -> R exactly 0.
    rng = np.random.default_rng(123)
    for _ in range(20):
        C = _random_cov4(rng)
        C0 = C.copy(); C0[:3, 3] = C0[3, :3] = 0
        assert np.all(est.predict_from_covariance(C0, 900, n_null=0)["atoms"] == 0)
        C1 = C.copy(); C1[0, 3] = C1[3, 0] = 0
        assert est.predict_from_covariance(C1, 900, n_null=0)["atoms"][0] == 0
        C2 = C.copy(); C2[1:3, 3] = C2[3, 1:3] = 0
        assert est.predict_from_covariance(C2, 900, n_null=0)["atoms"][0] == 0
    print("\nUnrelated target -> all atoms exactly 0; unrelated source -> redundancy exactly 0: OK")

    # 4c. Exact invariance to linear maps within each source.
    diffs = []
    for _ in range(200):
        C = _random_cov4(rng)
        a = est.predict_from_covariance(C, 900, n_null=0)["atoms"]
        b = est.predict_from_covariance(_random_within_source_map(C, rng), 900, n_null=0)["atoms"]
        diffs.append(np.abs(a - b).max())
    print(f"Invariance to within-source linear maps: max |diff| = {max(diffs):.1e} bits")
    report["invariance_max_diff"] = float(max(diffs))

    # 4d. [2,1,1] estimator = [1,2,1] estimator with the sources swapped.
    est211 = NeuralPID211Estimator(est.model)
    d211 = []
    for _ in range(200):
        C = _random_cov4(rng)
        a = est.predict_from_covariance(C, 900, n_null=0)["atoms"]
        P = [1, 2, 0, 3]                                   # [x, ya, yb, t] -> [ya, yb, x, t]
        b = est211.predict_from_covariance(C[np.ix_(P, P)], 900, n_null=0)["atoms"]
        d211.append(np.abs(a[[0, 2, 1, 3]] - b).max())
    print(f"[2,1,1] estimator vs [1,2,1] with swapped sources: max |diff| = {max(d211):.1e} bits")
    report["swap_211_max_diff"] = float(max(d211))

    # 4e. High-precision reference on weak targets: network vs one pid_mvn-sized exact run.
    ref_rows = []
    for _ in range(150):
        pw = weak_example(rng)
        if max(pw[0], pw[1]) > 0.3:
            continue
        J_ = closed_form_mi(pw)[2]
        ref = np.mean([iccs_redundancy(pw, 200_000, rng)[0] for _ in range(10)])   # 2M samples
        single = iccs_redundancy(pw, 100_000, rng)[0]                              # like pid_mvn
        net = est._raw_redundancy(pw[None], np.array([J_]))[0]
        ref_rows.append((J_, ref, single, net))
    ref_rows = np.array(ref_rows)
    e_single = np.abs(ref_rows[:, 2] - ref_rows[:, 1])
    e_net = np.abs(ref_rows[:, 3] - ref_rows[:, 1])
    print(f"\nWeak targets (max rho <= 0.3, n={len(ref_rows)}), raw redundancy vs a 2M-sample reference:")
    print(f"  one exact run (100k samples, as pid_mvn): MAE {e_single.mean():.2e} bits, "
          f"median relative to JMI {np.median(e_single / ref_rows[:, 0]):.3f}")
    print(f"  network:                                  MAE {e_net.mean():.2e} bits, "
          f"median relative to JMI {np.median(e_net / ref_rows[:, 0]):.3f}")
    report["weak_reference"] = dict(n=len(ref_rows), mae_single_exact=float(e_single.mean()),
                                    mae_network=float(e_net.mean()),
                                    median_rel_single=float(np.median(e_single / ref_rows[:, 0])),
                                    median_rel_network=float(np.median(e_net / ref_rows[:, 0])))

    # 4f. Cross-check of the teacher against the corrected pid_mvn port, in BOTH orders.
    if iccs_mvn_fixed is not None:
        res = {}
        for order, P, vs in (("121", [0, 1, 2, 3], [1, 2, 1]), ("211", [1, 2, 0, 3], [2, 1, 1])):
            diffs, sds = [], []
            for _ in range(8):
                C = _random_cov4(rng)
                runs = np.array([iccs_mvn_fixed.calc_pi_mvn(iccs_mvn_fixed.Lattice2D(), C[np.ix_(P, P)], vs,
                                                           iccs_mvn_fixed.Iccs_mvn, forcenn=True).PI
                                 for _ in range(3)])
                pc = canonical_from_cov(C[None])[0]
                Rr = np.mean([iccs_redundancy(pc, 200_000, rng)[0] for _ in range(5)])
                ours = assemble_atoms(Rr, *closed_form_mi(pc), True)
                if order == "211":
                    ours = ours[[0, 2, 1, 3]]
                diffs.append(np.abs(runs.mean(0) - ours).max()); sds.append(runs.std(0).max())
            print(f"Corrected pid_mvn [{','.join(map(str, vs))}] cross-check: max |pid_mvn mean - teacher| = "
                  f"{max(diffs):.2e} bits (pid_mvn run-to-run SD up to {max(sds):.2e})")
            res[order] = dict(max_diff=float(max(diffs)), max_sd=float(max(sds)))
        report["pid_mvn_fixed"] = res

    # 4g. Global-null calibration: independent targets, false-positive rate at alpha = 0.05.
    print("\nGlobal-null calibration (independent target, 300 datasets each): false-positive rate at 0.05")
    print(f"{'N':>6} {'sources':>10} {'target':>12}  " + " ".join(f"{n:>6}" for n in names + ["JMI"]))
    structures = {
        "indep": np.eye(3),
        "within": np.array([[1, 0, 0], [0, 1, 0.8], [0, 0.8, 1.0]]),
        "mixed": None,
    }
    cal = []
    for N in (30, 300, 3000):
        for sname, Cx in structures.items():
            for tgt, prev in (("gaussian", None), ("binary", 0.5), ("binary", 0.1)):
                Cs = []
                for _ in range(300):
                    if Cx is None:
                        A = rng.standard_normal((3, 5)); Cm = A @ A.T
                    else:
                        Cm = Cx
                    X = rng.standard_normal((N, 3)) @ np.linalg.cholesky(Cm).T
                    if tgt == "gaussian":
                        y = rng.standard_normal(N); kind = "continuous"
                    else:
                        y = (rng.random(N) < prev).astype(int); kind = "binary"
                        if y.min() == y.max():
                            y[0] = 1 - y[0]
                    Cs.append(correlation_from_data(X[:, :1], X[:, 1:], y, kind))
                res = est.predict_batch(np.array(Cs), N, n_null=500, null="global")
                fpr = list((res["p_values"] < 0.05).mean(0)) + [float((res["p_jmi"] < 0.05).mean())]
                label = tgt if prev is None else f"binary p={prev}"
                print(f"{N:6d} {sname:>10} {label:>12}  " + " ".join(f"{v:6.3f}" for v in fpr), flush=True)
                cal.append(dict(N=N, sources=sname, target=label,
                                **{f"fpr_{n}": float(v) for n, v in zip(names + ["JMI"], fpr)}))
    report["null_calibration_global"] = cal

    with open(Path(out_dir) / "evaluation.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def save_package(model, out_dir):
    out_dir = Path(out_dir)
    torch.save(model.state_dict(), out_dir / "redundancy_net_121.pt")
    # NumPy copy of the weights for torch-free inference (neural_pid_121.py).
    linears = [m for m in model.mlp if isinstance(m, nn.Linear)]
    np.savez(out_dir / "redundancy_net_121.npz",
             **{f"W{i}": m.weight.detach().cpu().numpy() for i, m in enumerate(linears)},
             **{f"b{i}": m.bias.detach().cpu().numpy() for i, m in enumerate(linears)})
    meta = {
        "varsizes": [[1, 2, 1], [2, 1, 1]],
        "network_input": "pid_features(canonical): [2*phi-1, s, 2*R^2-1, b0, b1, |b|]",
        "canonical": "[1,2,1] order: x standardised (rho1 >= 0), y whitened and rotated so its target "
                     "vector is (rho2, 0), b = corr(x, whitened y) with b1 >= 0",
        "network_output": "rho = raw CCS redundancy / I(X1,X2;T)",
        "teacher": "Iccs_mvn with full covariance blocks (np.ix_ fix), varsizes [1,2,1]",
        "order_211": "NeuralPID211Estimator: same network, sources swapped (CCS redundancy is symmetric)",
        "atoms": ["redundancy", "unique_source1", "unique_source2", "synergy"],
        "lattice": "Williams-Beer as pid_mvn.calc_pi_mvn; forcenn clips R, U1, U2 (not S)",
        "binary_target": "0/1 indicator (no copula normalisation)",
        "continuous_variables": "gcmi.copnorm (every source variable, and continuous targets)",
        "null": "atom-specific (default): marginal Wishart nulls for R, conditional nulls for U1/U2/S; "
                "global null for JMI: R^2 ~ Beta(3/2, (N-4)/2)",
        "teacher_nmc": CONFIG["teacher_nmc"],
        "hidden_dim": CONFIG["hidden_dim"],
        "n_hidden_layers": CONFIG["n_hidden_layers"],
        "precision": "float64",
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2))


# ============================================================
# 5. RUN
# ============================================================

if __name__ == "__main__":
    out_dir = Path(CONFIG["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(CONFIG["seed"])
    torch.set_default_dtype(torch.float64)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device, "| joblib:", HAVE_JOBLIB, "| pid_mvn cross-check:", iccs_mvn_fixed is not None)

    train_rows = generate_dataset("train", CONFIG["n_train"], 0)
    val_rows = generate_dataset("validation", CONFIG["n_val"], 10_000_000)
    test_rows = generate_dataset("test", CONFIG["n_test"], 20_000_000)

    model = RedundancyNet(CONFIG["hidden_dim"], CONFIG["n_hidden_layers"]).to(device=device, dtype=torch.float64)
    train_model(model, training_arrays(train_rows), training_arrays(val_rows), device)
    save_package(model, out_dir)

    pid_estimator = NeuralPID121Estimator(TorchRho(model, device), n_null=CONFIG["n_null"],
                                          p_value_thresh=CONFIG["p_value_thresh"])
    evaluate(pid_estimator, test_rows, out_dir)
    print("\nSaved model package to", out_dir)
