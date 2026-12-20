"""Mundlak の方法を多項ロジットに適用する（第 26 章）。
世帯ごとの平均価格を説明変数に加えたときに、価格の係数がどう変わるかを見る。
入力: data/margarine_choice.csv（choice_data.py の出力）。標準誤差は世帯でクラスター。"""
import numpy as np, pandas as pd
from scipy import optimize

import os
DATADIR = os.environ.get("DATA_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")   # 84.51° 版は data/cj8451
d = pd.read_csv(os.path.join(DATADIR, "margarine_choice.csv"))
J = 5; P = d[[f"p{j}" for j in range(J)]].values; y = d.y.values
hh = np.unique(d.hh.values, return_inverse=True)[1]; G = hh.max() + 1; N = len(d)
Pm = d.groupby("hh")[[f"p{j}" for j in range(J)]].transform("mean").values   # 世帯ごとの平均価格（ブランド別）
lag = np.zeros((N, J)); ok = d.lag.values >= 0; lag[np.arange(N)[ok], d.lag.values[ok]] = 1.0

def design(use_mean, use_lag):
    X = [np.eye(J)[None, :, 1:].repeat(N, 0), P[:, :, None]]
    names = [f"a{j}" for j in range(1, J)] + ["price"]
    if use_mean: X.append(Pm[:, :, None]); names.append("mean_price")
    if use_lag: X.append(lag[:, :, None]); names.append("lag")
    return np.concatenate(X, axis=2), names

def fit(X):
    K = X.shape[2]
    def prob(b):
        u = X @ b; u -= u.max(1, keepdims=True); e = np.exp(u); return e / e.sum(1, keepdims=True)
    def nll(b): return -np.log(prob(b)[np.arange(N), y]).sum()
    def grad(b):
        p = prob(b); return -(X[np.arange(N), y] - (p[:, :, None] * X).sum(1)).sum(0)
    r = optimize.minimize(nll, np.zeros(K), jac=grad, method="BFGS")
    b = r.x; p = prob(b); xb = (p[:, :, None] * X).sum(1)
    H = np.einsum("nj,njk,njl->kl", p, X, X) - xb.T @ xb
    s = X[np.arange(N), y] - xb; S = np.zeros((G, K)); np.add.at(S, hh, s)
    Hi = np.linalg.inv(H); V = Hi @ (S.T @ S) @ Hi
    return b, np.sqrt(np.diag(V)), -r.fun

def estimates():
    """図 25.2 (b) 用：平均価格なし・ありの価格の係数と、平均価格の係数（推定値, 標準誤差）。"""
    X0, _ = design(0, 0); b0, s0, _ = fit(X0)
    X1, n1 = design(1, 0); b1, s1, _ = fit(X1)
    i0 = J - 1; return {"price_nomean": (b0[i0], s0[i0]), "price_mean": (b1[i0], s1[i0]), "mean_price": (b1[i0 + 1], s1[i0 + 1])}

if __name__ == "__main__":
    print("N", N, "households", G, "obs/hh median", float(pd.Series(hh).value_counts().median()))
    print("sd of price: total %.3f, between households %.3f, within %.3f" % (P.std(), Pm.std(), (P - Pm).std()))
    for um, ul in [(0, 0), (1, 0), (0, 1), (1, 1)]:
        X, names = design(um, ul); b, se, ll = fit(X)
        out = "  ".join(f"{n} {b[i]:.3f} ({se[i]:.3f})" for i, n in enumerate(names) if not n.startswith("a"))
        print(f"mean={um} lag={ul}  loglik {ll:.1f}  {out}")
