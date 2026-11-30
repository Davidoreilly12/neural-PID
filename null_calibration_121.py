"""Calibration of the atom-specific nulls for the [1,2,1] and [2,1,1] estimators.

Same scenarios as null_calibration.py (latent t = a*X1[:,0] + b*X2[:,0] + noise;
binary target = t > median):
  A  all independent                         every atom null
  B  X1 informative, X2 independent           R, U2, S null; U1 real
  C  X2[:,0] noisy copy of X1[:,0], T from X1  U2, S null; R, U1 real
  D  X1, X2 independent, T from both          U1, U2 real
Usage: python null_calibration_121.py [121|211] [model_dir]
"""
import sys
import numpy as np

from neural_pid_121 import NeuralPID121Estimator, NeuralPID211Estimator, correlation_from_data


def make(scen, N, p1, p2, target, rng):
    X1 = rng.standard_normal((N, p1))
    X2 = rng.standard_normal((N, p2))
    a, b = {"A": (0, 0), "B": (0.35, 0), "C": (0.35, 0), "D": (0.35, 0.35)}[scen]
    if scen == "C":
        X2[:, 0] = X1[:, 0] + 0.7 * rng.standard_normal(N)
    t = a * X1[:, 0] + b * X2[:, 0] + rng.standard_normal(N)
    y = t if target == "continuous" else (t > np.median(t)).astype(int)
    return X1, X2, y


def main():
    which = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else "neural_pid_121_output"
    cls, (p1, p2) = (NeuralPID121Estimator, (1, 2)) if which == "121" else (NeuralPID211Estimator, (2, 1))
    est = cls.load(model_dir, n_null=500, seed=1)
    rng = np.random.default_rng(0)
    truth = {"A": "all null", "B": "R:0 U1:+ U2:0 S:0", "C": "R:+ U1:+ U2:0 S:0", "D": "U1:+ U2:+"}
    print(f"[{p1},{p2},1] fraction p < 0.05 over 300 datasets (atom null / global null)")
    for scen in "ABCD":
        for N in (100, 1000):
            for tg in ("continuous", "binary"):
                Cs = np.array([correlation_from_data(*make(scen, N, p1, p2, tg, rng), tg) for _ in range(300)])
                ra = est.predict_batch(Cs, N, null="atom")
                rg = est.predict_batch(Cs, N, null="global")
                fa, fg = (ra["p_values"] < 0.05).mean(0), (rg["p_values"] < 0.05).mean(0)
                cells = "  ".join(f"{n}={x:.2f}/{y:.2f}" for n, x, y in zip(("R", "U1", "U2", "S"), fa, fg))
                print(f"{scen:>4} {N:5d} {tg:>10}   {cells}  JMI={(ra['p_jmi'] < 0.05).mean():.2f}", flush=True)
        print(f"      truth {scen}: {truth[scen]}")


if __name__ == "__main__":
    main()
