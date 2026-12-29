"""Train Neural PID [2,1,2] (also used for [1,2,2]).

    python train_neural_pid_212.py data 4     # teacher answers, 4 parallel jobs; resumes if stopped
    python train_neural_pid_212.py train      # needs torch

Cases: the canonical matrices of the [2,2,1] model, with either 2-variable node as the target (at random),
plus 60,000 cases with a
weak scalar source and 220,000 spanning all signal and noise correlations (teacher_212). Teacher: the same estimator as iccs_mvn_fixed.Iccs_mvn, averaged over
131,072 scrambled Sobol points instead of random draws."""
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "neural_pid_212_output"
SRC = Path(__file__).parent / "neural_pid_221_output"
DATA = (("train", 50_000, 200_000, 10_000), ("validation", 5_000, 10_000, 20_000), ("test", 5_000, 10_000, 30_000))   # name, weak cases, spanning cases, seed


def make_data(n_jobs):
    from joblib import Parallel, delayed
    import teacher_212 as te
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    for name, weak, span, seed in DATA:
        P = np.load(SRC / f"{name}.npz")["rows"]
        P = P[P[:, -1] != 3, :6]        # without its own spanning cases (spanning_data.py)
        f = rng.random(len(P)) < .5
        P[f] = te.swap(P[f])
        P = np.concatenate([P, te.weak_cases(weak, rng), te.spanning_cases(span, np.random.default_rng(seed))])
        files = [OUT / "parts" / f"{name}_{k // 1000:03d}.npy" for k in range(0, len(P), 1000)]
        Parallel(n_jobs=n_jobs, batch_size=1)(delayed(te.batch)(P[i * 1000:(i + 1) * 1000], seed + 5 * i, str(x)) for i, x in enumerate(files))
        np.savez_compressed(OUT / f"{name}.npz", rows=np.concatenate([np.load(x) for x in files]))


def train(epochs=300, hidden=128, depth=4, batch=1024, lr=1e-3, wd=1e-6, threads=8):
    """Training settings of the [2,2,1] model: 4 x 128 GELU MLP, float64, AdamW, cosine schedule to 1e-6, gradient
    clipping at 1, best validation epoch kept. Its loss weights, 1 / (teacher SE^2 + 0.05^2), are constant here:
    the error of the Sobol teacher is far below 0.05."""
    import torch
    from torch import nn
    from neural_pid_212 import information, output_scale, pid_features
    torch.manual_seed(42); torch.set_num_threads(threads); torch.set_default_dtype(torch.float64)

    def arrays(part):
        R = np.load(OUT / f"{part}.npz")["rows"]; I1, I2, J, _ = information(R[:, :6])
        return torch.tensor(pid_features(R[:, :6])), torch.tensor(R[:, 6] / output_scale(I1, I2, J))
    (X, y), (Xv, yv) = arrays("train"), arrays("validation")
    layers, d = [], X.shape[1]
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.GELU()]; d = hidden
    net = nn.Sequential(*layers, nn.Linear(d, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    best, hist, t0 = np.inf, [], time.time()
    for e in range(epochs):
        tot = 0.
        for i in torch.randperm(len(X)).split(batch):
            loss = ((net(X[i])[:, 0] - y[i]) ** 2).mean(); opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); tot += loss.item() * len(i)
        sched.step()
        with torch.no_grad(): v = ((net(Xv)[:, 0] - yv) ** 2).mean().item()
        hist.append((e, tot / len(X), v)); np.save(OUT / "training_history.npy", np.array(hist))
        if v < best:
            best = v; lin = [m for m in net if isinstance(m, nn.Linear)]; torch.save(net.state_dict(), OUT / "redundancy_net_212.pt")
            np.savez(OUT / "redundancy_net_212.npz", **{f"W{i}": m.weight.detach().numpy() for i, m in enumerate(lin)}, **{f"b{i}": m.bias.detach().numpy() for i, m in enumerate(lin)})
        if e % 10 == 0 or e == epochs - 1: print(f"epoch {e:3d}  train RMSE {hist[-1][1] ** .5:.5f}  validation RMSE {v ** .5:.5f}  best {best ** .5:.5f}  {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    make_data(int(sys.argv[2])) if sys.argv[1] == "data" else train()
