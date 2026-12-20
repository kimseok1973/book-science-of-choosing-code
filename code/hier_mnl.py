"""階層多項ロジットモデル（図 12.2、13.1、27.5 用）。
データ: data/margarine_choice.csv（choice_data.py で作る）。上位 5 ブランドのマーガリン（カップ）の選択。
効用 U_hj = a_hj + b_h * 価格_j + g_h * [前回 j を選んだ]   （ブランド A の a は 0 と置く）
推定はランダムウォーク・メトロポリスとギブスの組み合わせ（Rossi, Allenby & McCulloch 2005 の rhierMnlRwMixture と同じ考え方、
混合の成分は 1 つ）。世帯ごとのパラメータは多変量正規分布 N(mu, Sigma) にしたがい、mu と Sigma には弱い共役事前分布を置く。
世帯の間で共通とするパラメータは、全データの尤度でランダムウォーク・メトロポリスにより更新する。
使い方: python hier_mnl.py [モデル名 ...]  → data/mnl_<モデル名>.npz"""
import os, sys, time
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATADIR = os.environ.get("DATA_DIR") or os.path.join(HERE, "data")
J = 5
NAMES = ["a_B", "a_C", "a_D", "a_E", "price", "lag"]   # パラメータの並び

# モデル: 世帯ごと（random）と共通（common）のパラメータの添字。lag を含まないモデルは g = 0。
MODELS = {
    "pooled":   dict(random=[], common=[0, 1, 2, 3, 4, 5]),   # 異質性なし
    "het_a":    dict(random=[0, 1, 2, 3], common=[4, 5]),     # ブランドの好みだけ世帯ごと
    "het_ab":   dict(random=[0, 1, 2, 3, 4], common=[5]),     # 好みと価格感度を世帯ごと
    "het_abg":  dict(random=[0, 1, 2, 3, 4, 5], common=[]),   # 状態依存の大きさも世帯ごと
    "zero_ab":  dict(random=[0, 1, 2, 3, 4], common=[]),      # 状態依存なし（ゼロ次）、好みと価格感度を世帯ごと
    "het_ab_shuf": dict(random=[0, 1, 2, 3, 4], common=[5], shuffle=True),  # プラセボ：世帯の中で購買の順序を並べ替えたデータ
}

def load(shuffle=False, seed=1):
    """shuffle=True のときは、世帯の中で購買機会の順序を無作為に並べ替え、前回選んだブランドを付け直す（プラセボ）。
    好みの違いだけで生じる連続は並べ替えても残るが、直前の購買の影響は消える。"""
    import pandas as pd
    d = pd.read_csv(os.path.join(DATADIR, "margarine_choice.csv")).sort_values(["hh", "day"], kind="stable").reset_index(drop=True)
    if shuffle:
        rng = np.random.default_rng(seed)
        d = d.assign(r=rng.uniform(size=len(d))).sort_values(["hh", "r"]).reset_index(drop=True)
        prev = d.groupby("hh").y.shift(1)
        first = prev.isna()
        d.loc[~first, "lag"] = prev[~first].astype(int)   # 並べ替え後の最初の購買機会は元の前回のブランドを使う
        d["lag"] = d.lag.astype(int)
    hh_codes, hh = np.unique(d.hh.values, return_inverse=True)
    P = d[[f"p{j}" for j in range(J)]].values
    L = np.zeros((len(d), J)); L[np.arange(len(d)), d.lag.values] = 1
    last = (d.groupby("hh").cumcount(ascending=False) == 0).values if "day" in d else np.zeros(len(d), bool)
    last = np.array(last, dtype=bool)   # 新しい pandas では .values が読み取り専用になることがある
    if shuffle: last[:] = False
    return dict(y=d.y.values, P=P, L=L, hh=hh, H=len(hh_codes), hh_codes=hh_codes, n=len(d), last=last)

def loglik_occ(theta_occ, D):
    """theta_occ: 購買機会ごとのパラメータ（n × 6）。購買機会ごとの対数尤度を返す。"""
    a = np.c_[np.zeros(D["n"]), theta_occ[:, :4]]
    u = a + theta_occ[:, [4]] * D["P"] + theta_occ[:, [5]] * D["L"]
    u = u - u.max(1, keepdims=True)
    return u[np.arange(D["n"]), D["y"]] - np.log(np.exp(u).sum(1))

def fit(name, D, iters=80000, burn=30000, thin=50, seed=20261117, holdout=False):
    """holdout=True のときは各世帯の最後の購買機会を推定に使わず、その予測の対数尤度を記録する。"""
    rng = np.random.default_rng(seed)
    spec = MODELS[name]; R, Cc = spec["random"], spec["common"]; nR, nC = len(R), len(Cc)
    H, hh = D["H"], D["hh"]
    nocc = np.bincount(hh, minlength=H)
    th_c = np.zeros(6)                     # 共通のパラメータ（使わない成分は 0 のまま）
    B = np.zeros((H, nR))                  # 世帯ごとのパラメータ
    mu = np.zeros(nR); Sig = np.eye(nR)
    nu0 = nR + 3; S0 = nu0 * np.eye(nR) * 0.5     # Sigma の事前分布 IW(nu0, S0)
    A_mu = 0.01                                     # mu の事前分布 N(0, Sigma / A_mu)
    sc_c = 0.05; acc_c = 0; sc_r = 2.93 / np.sqrt(max(nR, 1)); acc_r = []
    def theta_occ(Bm, thc):
        t = np.tile(thc, (D["n"], 1))
        if nR: t[:, R] = Bm[hh]
        return t
    wt = (~D["last"]).astype(float) if holdout else np.ones(D["n"])
    LL = lambda Bm, thc: loglik_occ(theta_occ(Bm, thc), D) * wt
    ll = LL(B, th_c); llh = np.bincount(hh, ll, minlength=H)
    draws = dict(mu=[], Sig=[], common=[], Bmean=np.zeros((H, nR)), Bsq=np.zeros((H, nR)), ll=[], B_g=[])
    keep = 0; t0 = time.time()
    for it in range(iters):
        # 1. 世帯ごとのパラメータ（世帯ごとに独立なメトロポリス）
        if nR:
            Lc = np.linalg.cholesky(Sig); Si = np.linalg.inv(Sig)
            Bp = B + sc_r * rng.standard_normal((H, nR)) @ Lc.T / np.sqrt(1 + nocc / 4)[:, None]   # 購買機会の多い世帯ほど小さく動かす
            llp = LL(Bp, th_c); llhp = np.bincount(hh, llp, minlength=H)
            dB, dBp = B - mu, Bp - mu
            lp = -0.5 * np.einsum("ij,jk,ik->i", dB, Si, dB); lpp = -0.5 * np.einsum("ij,jk,ik->i", dBp, Si, dBp)
            acc = np.log(rng.uniform(size=H)) < (llhp + lpp - llh - lp)
            B[acc] = Bp[acc]; llh = np.where(acc, llhp, llh); acc_r.append(acc.mean())
            ll = LL(B, th_c)
            # 2. mu と Sigma（共役）
            Bbar = B.mean(0)
            S = S0 + (B - Bbar).T @ (B - Bbar) + (H * A_mu / (H + A_mu)) * np.outer(Bbar, Bbar)
            Sig = stats.invwishart.rvs(df=nu0 + H, scale=S, random_state=rng).reshape(nR, nR)
            mu = rng.multivariate_normal(H * Bbar / (H + A_mu), Sig / (H + A_mu))
        # 3. 共通のパラメータ（全データの尤度、事前分布 N(0, 10^2)）
        if nC:
            prop = th_c.copy(); prop[Cc] += sc_c * rng.standard_normal(nC)
            llp = LL(B, prop)
            lr = llp.sum() - ll.sum() - 0.5 * (prop[Cc] ** 2 - th_c[Cc] ** 2).sum() / 100
            if np.log(rng.uniform()) < lr:
                th_c = prop; ll = llp; acc_c += 1
            llh = np.bincount(hh, ll, minlength=H)
            if it < burn and it % 100 == 99:      # 慣らしの期間に採択率が 0.25 前後になるよう調整
                rate = acc_c / 100; sc_c *= np.exp(rate - 0.25); acc_c = 0
        if nR and it < burn and it % 100 == 99:
            sc_r *= np.exp(np.mean(acc_r[-100:]) - 0.3)
        if it >= burn and (it - burn) % thin == 0:
            keep += 1
            draws["mu"].append(mu.copy()); draws["Sig"].append(Sig.copy()); draws["common"].append(th_c.copy())
            draws["Bmean"] += B; draws["Bsq"] += B ** 2
            draws["ll"].append((loglik_occ(theta_occ(B, th_c), D)[D["last"]] if holdout else ll).astype(np.float32))
            if nR and 5 in R: draws["B_g"].append(B[:, R.index(5)].copy())
        if it % 1000 == 0:
            print(f"{name} it {it} ll {ll.sum():.1f} acc_r {np.mean(acc_r[-100:]) if acc_r else 0:.2f} sc_c {sc_c:.3f} {time.time() - t0:.0f}s", flush=True)
    out = dict(mu=np.array(draws["mu"]), Sig=np.array(draws["Sig"]), common=np.array(draws["common"]),
               Bmean=draws["Bmean"] / keep, Bsd=np.sqrt(np.maximum(draws["Bsq"] / keep - (draws["Bmean"] / keep) ** 2, 0)),
               ll=np.array(draws["ll"]), random=np.array(R, dtype=int), common_idx=np.array(Cc, dtype=int),
               nocc=nocc, hh=hh)
    if draws["B_g"]: out["B_g"] = np.array(draws["B_g"])
    np.savez_compressed(os.path.join(DATADIR, f"mnl_{name}{'_ho' if holdout else ''}.npz"), **out)
    print(name, "saved", keep, "draws", f"{time.time() - t0:.0f}s")

if __name__ == "__main__":
    args = sys.argv[1:]; ho = "--holdout" in args; args = [a for a in args if a != "--holdout"]
    for name in (args or list(MODELS)):
        D = load(shuffle=MODELS[name].get("shuffle", False)); print(name, "occasions", D["n"], "households", D["H"], "holdout", ho)
        fit(name, D, holdout=ho)
