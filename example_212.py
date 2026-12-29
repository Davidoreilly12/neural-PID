"""Neural PID [2,1,2] and [1,2,2] examples: a 2-variable source, a scalar source and a 2-variable target."""

import numpy as np

from neural_pid_212 import NeuralPID122Estimator, NeuralPID212Estimator, correlation_from_data

rng = np.random.default_rng(0)
est212 = NeuralPID212Estimator.load("neural_pid_212_output", n_null=1000)
est122 = NeuralPID122Estimator.load("neural_pid_212_output", n_null=1000)


def show(title, res):
    print(f"\n{title}\n  I(X1;Y) = {res['mi_source1']:.5f}  I(X2;Y) = {res['mi_source2']:.5f}  I(X1,X2;Y) = {res['jmi']:.5f} bits")
    for name, atom, p in zip(("Redundancy", "Unique X1", "Unique X2", "Synergy"), res["atoms"], res["p_values"]):
        print(f"  {name:11s} {atom:.5f} bits   p = {p:.4f}")


# Two genes (expression, accessibility) that share a signal, which also differs between cell types.
N = 2000
cell_type = (rng.random(N) < 0.3).astype(int)
signal = 0.6 * cell_type + rng.standard_normal(N)
gene1 = signal[:, None] + rng.standard_normal((N, 2))
gene2 = signal[:, None] + rng.standard_normal((N, 2))

C = correlation_from_data(gene2, cell_type, gene1, binary_source=True)      # order [x1a, x1b, x2, ya, yb]
show("[2,1,2]: what gene 2 and the cell type say about gene 1", est212.predict_from_covariance(C, n_samples=N))

C = correlation_from_data(cell_type, gene2, gene1, binary_source=True)      # order [x1, x2a, x2b, ya, yb]
show("[1,2,2]: the same, sources in the other order", est122.predict_from_covariance(C, n_samples=N))
