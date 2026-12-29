"""Tests of Neural PID [2,1,2] / [1,2,2]; writes neural_pid_212_output/evaluation.json"""
import json
import time

import numpy as np

import iccs_mvn_fixed as im
import teacher_212 as te
from neural_pid_212 import NeuralPID122Estimator, NeuralPID212Estimator, PERM_122_TO_212, PERM_212, information

est, e122 = NeuralPID212Estimator.load(n_null=300), NeuralPID122Estimator.load(n_null=300)
rng = np.random.default_rng(7); np.random.seed(7); rep = {}
R = np.load("neural_pid_212_output/test.npz")["rows"]; p, r = R[:, :6], R[:, 6]
net = est.atoms_from_canonical(p)[1]; I1, I2, J, _ = information(p); m = np.maximum(p[:, 0], p[:, 1]); rep["test"] = []
print("held-out cases, by the scalar source's strongest canonical correlation: n, mean joint, mean R, mean error of R, RMSE")
for a, b in ((0, .01), (.01, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1)):
    k = (m > a) & (m <= b); q = dict(bin=f"({a},{b}]", n=int(k.sum()), joint=float(J[k].mean()), R=float(np.abs(r[k]).mean()), mae=float(np.abs(net - r)[k].mean()), rmse=float(((net - r)[k] ** 2).mean() ** .5)); rep["test"].append(q)
    print(f"{q['bin']:12}{q['n']:6} {q['joint']:.4f} {q['R']:.2e} {q['mae']:.2e} {q['rmse']:.2e}")
b = [0, .05, .2, .4, .6, .8, .95, 1]; A, N = te.signal_noise(p); q = np.histogram2d(A, N, [b, b])[0]
cell = lambda w: np.histogram2d(A, N, [b, b], weights=w)[0] / np.maximum(q, 1)
rep["signal_noise"] = dict(edges=b, n=q.tolist(), mae=cell(np.abs(net - r)).tolist(), joint=cell(J).tolist(), R=cell(np.abs(r)).tolist())
print("rows: signal strength, columns: noise strength, edges", b); print("cases\n", q.astype(int)); print("mean error of R x 1e4\n", (cell(np.abs(net - r)) * 1e4).round(1)); print("mean error, % of the joint information\n", (cell(np.abs(net - r)) / cell(J) * 100).round(3))
over = np.maximum(r, 0) > np.minimum(I1, I2) * 1.02; rep["above_single_source"] = float(over.mean()); print("raw CCS above the smaller source's information:", f"{over.mean():.0%}")

ref = []                                                  # weak cases: network, training teacher and one pid_mvn-size run against 2^21 points
for i in rng.permutation(np.flatnonzero(m <= .3))[:60]:
    C = te.cov(p[i]); L = np.linalg.cholesky(C); z = rng.standard_normal((100_000, 5))
    ref.append((te.teacher(p[i], te.points(20, 1000 + i)), net[i], r[i], te.teacher(p[i], z)))
ref = np.array(ref); e = np.abs(ref[:, 1:] - ref[:, :1]).mean(0); rep["weak_reference"] = dict(network=e[0], teacher=e[1], random_100k=e[2]); print("60 weak cases against 1M points, mean error: network %.2e, teacher %.2e, 100,000 random points %.2e; mean R %.2e" % (*e, np.abs(ref[:, 0]).mean()))

def cov5():
    A = rng.standard_normal((5, 7)); return A @ A.T
d = []; same = []; inv = []
im.PID_MC_SAMPLES = 100_000
for _ in range(8):
    C = cov5(); a = est.predict_from_covariance(C, 1000, n_null=0)["atoms"]; run = np.array([im.calc_pi_mvn(im.Lattice2D(), C, [2, 1, 2], im.Iccs_mvn, forcenn=True).PI for _ in range(3)])
    P = [2, 0, 1, 3, 4]; D = C[np.ix_(P, P)]; b = e122.predict_from_covariance(D, 1000, n_null=0)["atoms"]; run2 = np.array([im.calc_pi_mvn(im.Lattice2D(), D, [1, 2, 2], im.Iccs_mvn, forcenn=True).PI for _ in range(3)])
    M = np.zeros((5, 5)); M[:2, :2] = rng.standard_normal((2, 2)); M[2, 2] = -1.7; M[3:, 3:] = rng.standard_normal((2, 2))
    d.append((np.abs(run.mean(0) - a).max(), np.abs(run2.mean(0) - b).max(), max(run.std(0).max(), run2.std(0).max()))); same.append(np.abs(a - b[[0, 2, 1, 3]]).max()); inv.append(np.abs(est.predict_from_covariance(M @ C @ M.T, 1000, n_null=0)["atoms"] - a).max())
d = np.array(d).max(0); rep["pid_mvn"] = dict(max_212=d[0], max_122=d[1], run_sd=d[2]); rep["order_difference"] = max(same); rep["invariance"] = max(inv)
print("largest gap to pid_mvn (8 random matrices): [2,1,2] %.1e, [1,2,2] %.1e; its own run-to-run SD up to %.1e" % tuple(d)); print("[2,1,2] against [1,2,2]:", max(same), "| change under linear maps:", max(inv))

n, k = 1000, 300; rep["null"] = {}                         # share of data sets with p < .05
def data(kind):
    y = rng.standard_normal((n, 2)); x = rng.standard_normal((n, 2)); s = rng.standard_normal(n)
    if kind == "X1 only": x += .4 * y
    if kind == "x2 a noisy copy of X1": x += .4 * y; s = x[:, 0] + s
    if kind == "both, independent": x[:, 0] += .4 * y[:, 0]; s += .4 * y[:, 1]
    return np.corrcoef(np.column_stack([x, s, y]).T)
for kind in ("none", "X1 only", "x2 a noisy copy of X1", "both, independent"):
    f = (est.predict_batch(np.array([data(kind) for _ in range(k)]), n)["p_values"] < .05).mean(0); rep["null"][kind] = f.tolist(); print(f"p < .05, {kind:24} R {f[0]:.2f} U1 {f[1]:.2f} U2 {f[2]:.2f} S {f[3]:.2f}")
Cs = np.array([cov5() for _ in range(20000)]); z = time.time(); est.predict_batch(Cs, n, n_null=0); rep["us_per_pair"] = (time.time() - z) / 20000 * 1e6; print("microseconds per pair", round(rep["us_per_pair"], 1))
json.dump(rep, open("neural_pid_212_output/evaluation.json", "w"), indent=2)
