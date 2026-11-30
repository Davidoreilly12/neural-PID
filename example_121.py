"""Neural PID [1,2,1] and [2,1,1] examples: one scalar source, one 2-channel source, one target."""

import numpy as np

from neural_pid_121 import NeuralPID121Estimator, NeuralPID211Estimator, correlation_from_data

rng = np.random.default_rng(0)
est121 = NeuralPID121Estimator.load("neural_pid_121_output", n_null=1000)
est211 = NeuralPID211Estimator.load("neural_pid_121_output", n_null=1000)
names = ["Redundancy", "Unique X1", "Unique X2", "Synergy"]


def show(title, res):
    print(f"\n{title}")
    print(f"  I(X1;T) = {res['mi_source1']:.5f}  I(X2;T) = {res['mi_source2']:.5f}  "
          f"I(X1,X2;T) = {res['jmi']:.5f} bits (p = {res['p_jmi']:.4f})")
    for name, atom, p in zip(names, res["atoms"], res["p_values"]):
        print(f"  {name:11s} {atom:.5f} bits ({atom / max(res['jmi'], 1e-300):6.1%} of JMI)   p = {p:.4f}")


# 1. [1,2,1], binary target: a scalar source and a 2-channel source share the label (redundant)
N = 2000
y = (rng.random(N) < 0.3).astype(int)
shared = 0.5 * y + rng.standard_normal(N)
x1 = shared + 0.5 * rng.standard_normal(N)                                       # (N,)
X2 = np.column_stack([rng.standard_normal(N), shared + 0.5 * rng.standard_normal(N)])  # (N, 2)
C = correlation_from_data(x1, X2, y, "binary")                                   # order [x1, x2a, x2b, t]
show("[1,2,1] binary target", est121.predict_from_covariance(C, n_samples=N))

# 2. The same data in [2,1,1] order: identical R and S, unique atoms swap places
C = correlation_from_data(X2, x1, y, "binary")                                   # order [x2a, x2b, x1, t]
show("[2,1,1] same data, sources swapped", est211.predict_from_covariance(C, n_samples=N))

# 3. [1,2,1], continuous target = scalar source + one channel of the 2-channel source (synergy)
x1 = rng.standard_normal(N); X2 = rng.standard_normal((N, 2))
t = x1 + X2[:, 1] + rng.standard_normal(N)
show("[1,2,1] continuous target", est121.predict_from_covariance(correlation_from_data(x1, X2, t, "continuous"),
                                                                 n_samples=N))

# 4. Many (scalar, 2-channel) pairs at once, e.g. gene expression vs a 2-feature module
n_scalar, n_pairs, N = 6, 4, 1500
y = (rng.random(N) < 0.5).astype(int)
S = rng.standard_normal((N, n_scalar)); S[:, :2] += 0.3 * y[:, None]
P = rng.standard_normal((N, n_pairs, 2)); P[:, 0, :] += 0.3 * y[:, None]
pairs = [(i, j) for i in range(n_scalar) for j in range(n_pairs)]
Cs = np.stack([correlation_from_data(S[:, i], P[:, j], y, "binary") for i, j in pairs])
res = est121.predict_batch(Cs, n_samples=N)
sig = res["p_values"] < 0.05
print(f"\n{len(pairs)} (scalar, 2-channel) pairs: significant redundancy in {sig[:, 0].sum()}, "
      f"synergy in {sig[:, 3].sum()}")
best = int(np.argmax(res["jmi"]))
print(f"Most informative pair {pairs[best]}: atoms = {np.round(res['atoms'][best], 5)}")
