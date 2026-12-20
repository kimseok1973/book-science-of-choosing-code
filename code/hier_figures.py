"""階層多項ロジットモデルの結果の図（図 12.2、13.1、27.5）。先に hier_mnl.py で data/mnl_*.npz を作っておく。
使い方: python hier_figures.py [12.2 13.1 27.5]"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from figstyle import C, save, DATADIR, note
from ic import waic, psis_loo
SRC = os.environ.get("DATA_LABEL", "dunnhumby"); PERIOD = os.environ.get("PERIOD_LABEL", "2 年間")   # 84.51° 版は "84.51° Complete Journey"、"1 年間"

def load(name):
    return np.load(os.path.join(DATADIR, f"mnl_{name}.npz"))

def param(z, k):
    """パラメータ k の事後サンプル（世帯ごとのパラメータなら母集団の平均 mu）。"""
    R, Cc = list(z["random"]), list(z["common_idx"])
    return z["mu"][:, R.index(k)] if k in R else z["common"][:, k]

def fig12_1():
    z = load("zero_ab"); R = list(z["random"]); i = R.index(4)
    b = z["Bmean"][:, i]; n = z["nocc"] + 1        # 前回のない最初の購買機会も数える
    mu = z["mu"][:, i].mean(); sd = np.sqrt(z["Sig"][:, i, i]).mean()
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    jit = n * np.exp(np.random.default_rng(1).uniform(-0.08, 0.08, len(n)))
    ax[0].scatter(jit, b, s=6, alpha=0.4, color=C["blue"], lw=0)
    ax[0].axhline(mu, color=C["red"], lw=1.2, label=f"世帯全体の平均（{mu:.2f}）")
    edges = np.array([2, 4, 6, 9, 13, 20, 35, 120]); mid, p10, p90 = [], [], []
    for lo_, hi_ in zip(edges[:-1], edges[1:]):
        m_ = (n >= lo_) & (n < hi_)
        if m_.sum() >= 15:
            mid.append(np.exp(np.log(n[m_]).mean())); p10.append(np.percentile(b[m_], 10)); p90.append(np.percentile(b[m_], 90))
    ax[0].plot(mid, p10, color=C["orange"], lw=1.2, marker="o", ms=3, label="推定値の 10% 点と 90% 点")
    ax[0].plot(mid, p90, color=C["orange"], lw=1.2, marker="o", ms=3)
    print("fig12.1 bands", np.round(mid, 1), np.round(p10, 2), np.round(p90, 2))
    ax[0].set_xscale("log"); ax[0].set_xticks([3, 5, 10, 20, 50, 100]); ax[0].set_xticklabels(["3", "5", "10", "20", "50", "100"])
    ax[0].set_xlabel(f"世帯の購買機会の数（{PERIOD}、対数目盛）"); ax[0].set_ylabel("価格の係数（世帯ごとの事後平均）")
    ax[0].set_title("(a) 購買機会の数と推定値", fontsize=10); ax[0].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.03, 0.45))
    lo, hi = np.percentile(b, [0.5, 99.5]); xs = np.linspace(min(lo, mu - 3 * sd), max(hi, mu + 3 * sd), 200)
    ax[1].hist(b, bins=40, density=True, color=C["light"], edgecolor="white", label="世帯ごとの推定値")
    ax[1].plot(xs, stats.norm.pdf(xs, mu, sd), color=C["red"], lw=1.2, label="推定した世帯全体の分布")
    ax[1].set_xlabel("価格の係数"); ax[1].set_ylabel("密度"); ax[1].set_title("(b) 推定値の分布", fontsize=10)
    ax[1].legend(frameon=False, fontsize=8)
    note(fig, 0.99, 0.005, f"{SRC}・マーガリン（カップ）の上位 5 ブランド、{len(b):,} 世帯。階層多項ロジットモデル（状態依存なし）。",
             ha="right", fontsize=6.5, color=C["gray"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    q = np.quantile(n, [0.25, 0.75])
    print("fig12.1 mu", round(mu, 3), "sd", round(sd, 3), "spread of estimates: few occ", round(b[n <= q[0]].std(), 3),
          "many occ", round(b[n >= q[1]].std(), 3), "sd of estimates all", round(b.std(), 3))
    save(fig, "fig12_2")

def fig13_1():
    rows = [("異質性なし", "pooled", C["gray"]),
            ("ブランドの好みを世帯ごとに", "het_a", C["blue"]),
            ("好みと価格感度を世帯ごとに", "het_ab", C["blue"]),
            ("同上、購買の順序を並べ替えたデータ\n（直前の購買の影響を消したプラセボ）", "het_ab_shuf", C["orange"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    for r, (lab, nm, col) in enumerate(rows):
        g = param(load(nm), 5); m, lo, hi = g.mean(), *np.percentile(g, [5, 95])
        ax.errorbar(m, -r, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=6, capsize=3)
        ax.text(hi + 0.06, -r, f"{m:.2f}", va="center", fontsize=8.5)
        print("fig13.1", nm, round(m, 3), round(lo, 3), round(hi, 3))
    ax.set_yticks(-np.arange(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.axvline(0, color="black", lw=0.6); ax.set_xlim(left=-0.1)
    ax.set_xlabel("「前回買ったブランド」の係数（状態依存の推定値）")
    note(fig, 0.99, 0.005, f"{SRC}・マーガリン（カップ）の上位 5 ブランド。点は事後平均、線は 90% 区間。", ha="right", fontsize=6.5, color=C["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig13_1")

def fig27_5():
    from scipy.special import logsumexp
    rows = [("異質性なし", "pooled"), ("好みだけ世帯ごと", "het_a"), ("好みと価格感度を世帯ごと", "het_ab"),
            ("状態依存の大きさも世帯ごと", "het_abg"), ("状態依存なし\n（好みと価格感度を世帯ごと）", "zero_ab")]
    res = []
    for lab, nm in rows:
        ll = load(nm)["ll"].astype(float); w = waic(ll); l = psis_loo(ll)
        h = load(nm + "_ho")["ll"].astype(float); e = logsumexp(h, axis=0) - np.log(h.shape[0])
        res.append(dict(lab=lab, w=w[0], ws=w[1], l=l[0], ls=l[1], kbad=int((l[2] > 0.7).sum()), p=w[2],
                        h=e.sum(), hs=np.sqrt(len(e) * e.var()), hn=len(e)))
        print("fig26.5", nm, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in res[-1].items() if k != "lab"})
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1]))
    for i, r in enumerate(res):
        ax[0].errorbar(r["w"], -i + 0.12, xerr=r["ws"], fmt="o", color=C["blue"], ms=5, capsize=2, label="WAIC" if i == 0 else None)
        ax[0].errorbar(r["l"], -i - 0.12, xerr=r["ls"], fmt="s", color=C["orange"], ms=5, capsize=2, label="PSIS-LOO" if i == 0 else None)
        ax[1].errorbar(r["h"], -i, xerr=r["hs"], fmt="D", color=C["green"], ms=5, capsize=2)
    ax[0].set_yticks(-np.arange(len(res))); ax[0].set_yticklabels([r["lab"] for r in res], fontsize=8.5)
    ax[0].set_xlabel("elpd（推定に使った購買機会、大きいほどよい）"); ax[0].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0.03, 0.45))
    ax[0].set_title("(a) WAIC と LOO", fontsize=10)
    ax[1].set_xlabel(f"対数尤度（推定に使わなかった {res[0]['hn']:,} 回）"); ax[1].set_title("(b) 各世帯の最後の購買機会の予測", fontsize=10)
    note(fig, 0.99, 0.005, f"{SRC}・マーガリン（カップ）の上位 5 ブランド。誤差棒は標準誤差。(a) は購買機会ごとの対数尤度から計算。"
             f"階層モデルでは LOO の近似が不安定な購買機会が多い（パレート k > 0.7 が {min(r['kbad'] for r in res[1:])}〜{max(r['kbad'] for r in res[1:])} 件）。", ha="right", fontsize=6.3, color=C["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig27_5")

ALL = {"12.2": fig12_1, "13.1": fig13_1, "27.5": fig27_5}
if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)): ALL[k]()
