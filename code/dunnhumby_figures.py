"""84.51° The Complete Journey による図（ビール・エールなどのカテゴリー）。
先に cj8451/extract_cj8451.R で code/data/cj8451/ に CSV を作り、source cj8451/env_cj8451.sh で設定を読み込んでおく。
設定を読み込まずに実行すると、旧版のデータ（dunnhumby）用の既定の期間と注記になる。
使い方: python dunnhumby_figures.py [図番号 ...]
ブランドはメーカーコード（MANUFACTURER）で識別し、購買回数の多い順にブランド A, B, ... と呼ぶ。
購買機会: ビールを含む 1 回の買い物（BASKET_ID）。その買い物で最も金額の大きいブランドをその機会のブランドとする。"""
import os, sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import optimize, special, stats
from figstyle import C, SEQ, save, DATADIR, note

SRC = os.environ.get("DATA_LABEL", "dunnhumby")   # 図の注記に書くデータ名（84.51° 版は "84.51° Complete Journey"）
rng = np.random.default_rng(20261117)
YEAR1 = tuple(int(x) for x in os.environ.get("YEAR1", "1,355").split(",")); YEAR2 = (356, 711)   # 84.51° 版は YEAR1=1,364（52 週）

def load(name="beer"):
    tx = pd.read_csv(os.path.join(DATADIR, f"{name}_tx.csv"), dtype={"PRODUCT_ID": str, "BASKET_ID": str})
    pr = pd.read_csv(os.path.join(DATADIR, f"{name}_products.csv"), dtype=str)
    tx = tx.merge(pr, on="PRODUCT_ID", how="left")
    tx = tx[(tx.QUANTITY > 0) & (tx.SALES_VALUE > 0)].copy()
    occ = (tx.groupby(["household_key", "BASKET_ID", "MANUFACTURER"], as_index=False)
             .agg(DAY=("DAY", "first"), WEEK_NO=("WEEK_NO", "first"), STORE_ID=("STORE_ID", "first"), v=("SALES_VALUE", "sum")))
    occ = occ.sort_values("v", ascending=False).drop_duplicates(["household_key", "BASKET_ID"])
    occ = occ.sort_values(["household_key", "DAY", "BASKET_ID"]).reset_index(drop=True)
    rank = occ.MANUFACTURER.value_counts()
    labels = {m: f"ブランド {chr(65 + i)}" for i, m in enumerate(rank.index[:12])}
    occ["brand"] = occ.MANUFACTURER.map(labels).fillna("その他")
    return tx, occ, labels

VIS = None
def visits():
    global VIS
    if VIS is None: VIS = pd.read_csv(os.path.join(DATADIR, "visits.csv"))
    return VIS

def panel_households():
    v = visits(); return np.sort(v.household_key.unique())

def counts_in(occ, lo, hi, hh):
    c = occ[(occ.DAY >= lo) & (occ.DAY <= hi)].groupby("household_key").size()
    return c.reindex(hh, fill_value=0)

# ---------------- 図 1.1 ----------------
def fig01_1(tx, occ, labels):
    v = visits()
    # 観測の初めの 16 週は記録のある世帯が増えていくので除き、17 週目からの 86 週を 43 週ずつの前半と後半に分ける
    q = [int(x) for x in os.environ.get("FIG1_P", "110,410,411,711").split(",")]; P1, P2 = tuple(q[:2]), tuple(q[2:])   # 84.51° 版は 1,182,183,364（26 週ずつ）
    nw = (P1[1] - P1[0] + 1) // 7
    act = set(v[(v.DAY >= P1[0]) & (v.DAY <= P1[1])].household_key) & set(v[v.DAY >= P2[0]].household_key)
    hh = np.array(sorted(act))
    y1 = counts_in(occ, *P1, hh); y2 = counts_in(occ, *P2, hh)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
    bins = list(range(0, 11)) + [11]
    def dist(y):
        z = np.minimum(y.values, 11); return np.array([(z == k).mean() for k in range(12)])
    d1, d2 = dist(y1), dist(y2); xs = np.arange(12)
    ax[0].bar(xs - 0.2, d1 * 100, 0.4, color=C["blue"], label=f"前半（{nw} 週）")
    ax[0].bar(xs + 0.2, d2 * 100, 0.4, color=C["orange"], label=f"後半（{nw} 週）")
    ax[0].set_xticks(xs); ax[0].set_xticklabels([str(k) for k in range(11)] + ["11+"])
    ax[0].set_xlabel(f"{nw} 週間にビールを買った回数"); ax[0].set_ylabel("世帯の割合（%）")
    ax[0].set_title("世帯全体の分布"); ax[0].legend(frameon=False)
    b = y1 > 0
    j1 = y1[b] + rng.uniform(-0.3, 0.3, b.sum()); j2 = y2[b] + rng.uniform(-0.3, 0.3, b.sum())
    ax[1].scatter(j1, j2, s=5, alpha=0.35, color=C["gray"], lw=0)
    g = pd.DataFrame({"a": np.minimum(y1[b], 30), "b": y2[b]}).groupby("a").b.agg(["mean", "size"])
    lo = g.index[g["size"] < 10]; g = (g[g.index < lo.min()] if len(lo) else g)["mean"]   # 世帯が 10 未満になる回数から先は平均がぶれるので描かない（2026-12-07）
    ax[1].plot(g.index, g.values, color=C["red"], marker="o", ms=3, label="前半の回数ごとの後半の平均")
    lim = 40; ax[1].plot([0, lim], [0, lim], color="black", lw=0.6, ls="--", label="同じ回数")
    ax[1].set_xlim(0, lim); ax[1].set_ylim(0, lim)
    ax[1].set_xlabel("前半の回数"); ax[1].set_ylabel("後半の回数"); ax[1].set_title("個々の世帯（前半に買った世帯）")
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    print("fig1.1 households", len(hh), "buyers y1", int(b.sum()), "share zero y1/y2", d1[0], d2[0], "mean", y1.mean(), y2.mean(), "corr", np.corrcoef(y1, y2)[0, 1], "maxdiff", np.abs(d1 - d2).max())
    save(fig, "fig01_1")

# ---------------- 図 8.2 ----------------
def fig08_2(tx, occ, labels):
    """前回と同じブランドを買った割合を、全世帯が同じ好みの場合・世帯内で順序を並べ替えた記録・実際の記録で比べる横棒。
    以前のヒストグラムは、並べ替えた記録の分布が狭すぎて見えなかったので作り直した（2026-11-23）。"""
    o = occ.groupby("household_key").filter(lambda d: len(d) >= 4)
    seqs = [d.MANUFACTURER.values for _, d in o.groupby("household_key")]
    def rep(ss):
        num = sum((s[1:] == s[:-1]).sum() for s in ss); den = sum(len(s) - 1 for s in ss); return num / den
    actual = rep(seqs)
    sh = np.array([rep([rng.permutation(s) for s in seqs]) for _ in range(300)])
    share = o.MANUFACTURER.value_counts(normalize=True).values
    homo = (share ** 2).sum(); m = sh.mean()
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    ys = [2, 1, 0]
    labs = ["全世帯が同じ好みの場合", "世帯の中で順序を\n並べ替えた記録（300 回の平均）", "実際の記録"]
    vals = [homo, m, actual]
    ax.barh(ys, vals, 0.55, color=[C["gray"], C["blue"], C["red"]])
    for y, v in zip(ys, vals): ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(ys); ax.set_yticklabels(labs, fontsize=9)
    def bracket(x0, x1, y, txt):
        ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", color="black", lw=0.8))
        ax.text((x0 + x1) / 2, y + 0.12, txt, ha="center", va="bottom", fontsize=8.5)
    bracket(homo, m, 1.5, f"好みの違いによる連続  +{m - homo:.2f}")
    bracket(m, actual, 0.5, f"順序による連続  +{actual - m:.2f}")
    ax.set_xlim(0, 0.8); ax.set_xlabel("前回と同じブランドを買った割合")
    ax.grid(axis="y", visible=False)
    print("fig8.2 hh", len(seqs), "actual", actual, "shuffle mean", m, "min", sh.min(), "max", sh.max(), "homo", homo)
    save(fig, "fig08_2")

# ---------------- NBD の推定 ----------------
def nbd_fit(y):
    y = np.asarray(y)
    def nll(p):
        k, a = np.exp(p)
        return -np.sum(special.gammaln(k + y) - special.gammaln(k) - special.gammaln(y + 1)
                       - k * np.log1p(a) + y * (np.log(a) - np.log1p(a)))
    r = optimize.minimize(nll, [0, 0], method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 4000})
    return np.exp(r.x)

def nbd_pmf(n, k, a):
    n = np.asarray(n)
    return np.exp(special.gammaln(k + n) - special.gammaln(k) - special.gammaln(n + 1) - k * np.log1p(a) + n * (np.log(a) - np.log1p(a)))

def year1_counts(occ):
    """世帯の記録が安定した後の 52 週（DJ_WEEKS、図 10.2 と同じ期間）の購買回数。観測の初めの 16 週ほどは記録のある世帯が増えていくので使わない。"""
    w0, w1 = DJ_WEEKS; v = visits(); v = v.assign(w=(v.DAY - 1 + WSHIFT) // 7 + 1)
    hh = np.sort(v[(v.w >= w0) & (v.w <= w1)].household_key.unique())
    c = occ[(occ.WEEK_NO >= w0) & (occ.WEEK_NO <= w1)].groupby("household_key").size()
    return c.reindex(hh, fill_value=0)

def fig10_1(tx, occ, labels):
    y = year1_counts(occ).values; k, a = nbd_fit(y)
    K = 16; obs = np.array([(np.minimum(y, K) == i).mean() for i in range(K + 1)])
    th = nbd_pmf(np.arange(K), k, a); th = np.append(th, 1 - th.sum())
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    xs = np.arange(K + 1)
    ax.bar(xs, obs * 100, color=C["light"], label="実際の世帯の割合")
    ax.plot(xs, th * 100, color=C["blue"], marker="o", ms=4, label=f"NBD の当てはめ（k = {k:.3f}, a = {a:.2f}）")
    ax.set_xticks(xs); ax.set_xticklabels([str(i) for i in range(K)] + [f"{K}+"])
    ax.set_xlabel("52 週間にビールを買った回数"); ax.set_ylabel("世帯の割合（%）")
    ax.set_yscale("log"); ax.set_ylim(0.05, 100)
    ax.legend(frameon=False)
    print("fig10.1 n", len(y), "k", k, "a", a, "mean", y.mean(), "pen", (y > 0).mean())
    save(fig, "fig10_1")

def fig27_4(tx, occ, labels):
    y = year1_counts(occ).values; k, a = nbd_fit(y); lam = y.mean(); n = len(y)
    K = 16; xs = np.arange(K + 1)
    def dist(z): z = np.minimum(z, K); return np.array([(z == i).mean() for i in range(K + 1)])
    obs = dist(y)
    sims_p = np.array([dist(rng.poisson(lam, n)) for _ in range(200)])
    sims_n = np.array([dist(rng.poisson(rng.gamma(k, a, n))) for _ in range(200)])
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for s, col, lab in [(sims_p, C["orange"], "ポアソン分布（全世帯が同じ購買率）"), (sims_n, C["blue"], "NBD（購買率が世帯ごとに異なる）")]:
        lo, hi = np.percentile(s, 5, 0), np.percentile(s, 95, 0)
        ax.fill_between(xs, np.maximum(lo, 1e-5) * 100, np.maximum(hi, 1e-5) * 100, color=col, alpha=0.25, lw=0)
        ax.plot(xs, s.mean(0) * 100, color=col, label=lab + " から生成したデータ")
    ax.scatter(xs, obs * 100, color="black", s=14, zorder=3, label="実際のデータ")
    ax.set_yscale("log"); ax.set_ylim(0.01, 100)
    ax.set_xticks(xs); ax.set_xticklabels([str(i) for i in range(K)] + [f"{K}+"])
    ax.set_xlabel("52 週間にビールを買った回数"); ax.set_ylabel("世帯の割合（%）")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.99, 0.02, "帯は 200 回生成したデータの 5〜95% の範囲", transform=ax.transAxes, ha="right", fontsize=8, color=C["gray"])
    save(fig, "fig27_4")

# ---------------- 図 10.2 ダブル・ジョパディ ----------------
def dirichlet_theory(share, k, a, S, nmax=400):
    n = np.arange(nmax + 1); pn = nbd_pmf(n, k, a); M = k * a
    b, w = [], []
    for s in share:
        al = S * s
        p0 = np.exp(special.gammaln(S) + special.gammaln(S - al + n) - special.gammaln(S - al) - special.gammaln(S + n))
        bj = 1 - np.sum(pn * p0); b.append(bj); w.append(M * s / bj)
    return np.array(b), np.array(w)

def dj_stats(X1, X2):
    """X1, X2: 世帯 × ブランド（最後の列はその他）の前半・後半の購買回数。ブランドごとの 4 指標を返す。"""
    X = X1 + X2; cat = X.sum(1); B = X.shape[1] - 1
    buy = X[:, :B] > 0; nb = np.maximum(buy.sum(0), 1)
    pen = buy.mean(0)
    freq = X[:, :B].sum(0) / nb
    scr = np.array([X[buy[:, b], b].sum() / max(cat[buy[:, b]].sum(), 1) for b in range(B)])
    b1 = X1[:, :B] > 0
    rep = np.array([(X2[b1[:, b], b] > 0).mean() if b1[:, b].any() else np.nan for b in range(B)])
    return np.vstack([pen, freq, scr, rep])

DJ_WEEKS = tuple(int(x) for x in os.environ.get("DJ_WEEKS", "21,72").split(","))   # 世帯の記録が安定した後の 52 週（観測の初めの左切断を避ける）。84.51° 版は 1,52

def dirichlet_measures(share, K, a, S, T=1.0, nmax=600):
    """GEC (1984) の公式による理論値。T は基準の期間に対する長さ（M が M T になる）。
    浸透率 b、購入頻度 w、購入者のカテゴリー購買に占める割合（SCR）を返す。"""
    n = np.arange(nmax + 1); pn = nbd_pmf(n, K, a * T); M = K * a * T
    b, w, scr = [], [], []
    for s in share:
        al = S * s
        p0 = np.exp(special.gammaln(S) + special.gammaln(S - al + n) - special.gammaln(S - al) - special.gammaln(S + n))
        bj = 1 - np.sum(pn * p0); wj = M * s / bj
        catb = np.sum(n * pn * (1 - p0)) / bj          # ブランドの購入者 1 人あたりのカテゴリー購買回数
        b.append(bj); w.append(wj); scr.append(wj / catb)
    return np.array(b), np.array(w), np.array(scr)

def fit_K_mean_zeros(M, B):
    """「平均とゼロ」：1 - B = (1 + M / K)^(-K) を K について解く（GEC 1984、2.4 節）。"""
    f = lambda lK: (1 + M / np.exp(lK)) ** (-np.exp(lK)) - (1 - B)
    K = np.exp(optimize.brentq(f, -10, 10)); return K, M / K

def fit_S_brand(share, K, a, b_obs):
    """ブランドごとに、理論の浸透率が観測値に一致する S_j を求める。"""
    out = []
    for s, b in zip(share, b_obs):
        g = lambda lS: dirichlet_measures([s], K, a, np.exp(lS))[0][0] - b
        try: out.append(np.exp(optimize.brentq(g, -8, 8)))
        except ValueError: out.append(np.nan)
    return np.array(out)

def dj_compute(tx, occ, labels, weeks=DJ_WEEKS, nsim=200):
    """GEC (1984) と DIRICHLET（Bound 2009）の手順で当てはめる。
    購買はブランドごとの購買機会（1 回の買い物で 2 ブランド買えば両方に 1 回ずつ）で数え、カテゴリーの購買はその合計。
    K は「平均とゼロ」、S はブランドごとの S_j をシェアで重みづけた平均。期間は weeks（52 週）。
    帯は、当てはめたモデルから同じ世帯数のデータを nsim 回生成したときの 5〜95% の範囲（本書で加えたもの）。"""
    w0, w1 = weeks; half = (w0 + w1) // 2                 # 前半 w0..half、後半 half+1..w1（各 26 週）
    v = visits(); v = v.assign(w=(v.DAY - 1 + WSHIFT) // 7 + 1)
    hh = np.sort(v[(v.w >= w0) & (v.w <= w1)].household_key.unique()); N = len(hh)
    t = tx[(tx.WEEK_NO >= w0) & (tx.WEEK_NO <= w1)]
    bo = t.drop_duplicates(["household_key", "BASKET_ID", "MANUFACTURER"])[["household_key", "BASKET_ID", "MANUFACTURER", "WEEK_NO"]]
    inv = {v_: k_ for k_, v_ in labels.items()}
    bo = bo.assign(brand=bo.MANUFACTURER.map(labels).fillna("その他"))
    nb = bo.brand.value_counts()
    top = [l for l in sorted(set(labels.values())) if nb.get(l, 0) >= 50][:10]
    br = bo.brand.where(bo.brand.isin(top), "その他"); cols = top + ["その他"]
    def mat(m):
        x = pd.crosstab(bo.household_key[m], br[m]).reindex(index=hh, columns=cols, fill_value=0)
        return x.values.astype(float)
    X1 = mat(bo.WEEK_NO <= half); X2 = mat(bo.WEEK_NO > half); X = X1 + X2
    cat = X.sum(1); M = cat.mean(); B = (cat > 0).mean()
    K, a = fit_K_mean_zeros(M, B)
    share = X[:, :len(top)].sum(0) / X.sum()
    obs = dj_stats(X1, X2)
    nb1 = X1[:, :len(top)] == 0                               # 前半にそのブランドを買わなかった世帯
    newb = np.array([(X2[nb1[:, j], j] > 0).mean() for j in range(len(top))])   # そのうち後半に買った割合（新規購入率）
    S_j = fit_S_brand(share, K, a, obs[0]); ok = np.isfinite(S_j)
    S = np.sum(share[ok] * S_j[ok]) / share[ok].sum()       # シェアで重みづけた平均（DIRICHLET の従来の方法）
    f = lambda lS: np.sum((dirichlet_measures(share, K, a, np.exp(lS))[0] - obs[0]) ** 2)
    S_ls = np.exp(optimize.minimize_scalar(f, bounds=(-4, 5), method="bounded").x)   # 浸透率の二乗誤差を最小にする方法
    boot = np.array([dj_stats(X1[ix], X2[ix]) for ix in (rng.integers(0, N, N) for _ in range(200))])
    olo, ohi = np.nanpercentile(boot, 5, 0), np.nanpercentile(boot, 95, 0)
    grid = np.exp(np.linspace(np.log(share.min() * 0.85), np.log(share.max() * 1.1), 28))
    def theory(sh):
        b1, w1_, scr = dirichlet_measures(sh, K, a, S)
        bh = dirichlet_measures(sh, K, a, S, T=0.5)[0]
        rep = (2 * bh - b1) / bh                               # 前半の購入者のうち後半にも買う割合（GEC の 2b_T - b_2T）
        return np.vstack([b1, w1_, scr, rep])
    th_grid, th_brand = theory(grid), theory(share)
    _b1 = dirichlet_measures(share, K, a, S)[0]; _bh = dirichlet_measures(share, K, a, S, T=0.5)[0]
    newb_th = (_b1 - _bh) / (1 - _bh)                         # 新規購入率の理論値 P(前半 0、後半 1 以上) / P(前半 0)
    sims = np.empty((len(grid), nsim, 4))
    for g, s_ in enumerate(grid):
        for m in range(nsim):
            lam = rng.gamma(K, a, N); p_ = rng.beta(S * s_, S * (1 - s_), N)
            n1 = rng.poisson(lam / 2); n2 = rng.poisson(lam / 2)
            x1 = rng.binomial(n1, p_); x2 = rng.binomial(n2, p_)
            sims[g, m] = dj_stats(np.c_[x1, n1 - x1].astype(float), np.c_[x2, n2 - x2].astype(float))[:, 0]
    slo, shi = np.nanpercentile(sims, 5, 1).T, np.nanpercentile(sims, 95, 1).T
    print(f"Dirichlet weeks {w0}-{w1} N {N} B {B:.3f} W {M / B:.2f} K {K:.3f} a {a:.3f} S(share-weighted) {S:.3f} S(least squares) {S_ls:.3f}")
    print(pd.DataFrame({"brand": top, "share": share, "S_j": S_j, "pen": obs[0], "pen_th": th_brand[0], "freq": obs[1], "freq_th": th_brand[1],
                        "scr": obs[2], "scr_th": th_brand[2], "rep": obs[3], "rep_th": th_brand[3]}).round(3).to_string())
    return dict(newb=newb, newb_th=newb_th, N=N, k=K, a=a, S=S, S_ls=S_ls, S_j=S_j, B=B, W=M / B, thb=th_brand, weeks=weeks, top=top, share=share, obs=obs, olo=olo, ohi=ohi,
                grid=grid, th=th_grid, slo=slo, shi=shi)

from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
DJ_NAMES = ["浸透率（%）", "購入頻度（購入者あたりの回数）", "カテゴリー購買に占める割合（%）", "再購買率（%）"]
DJ_SCALE = [100, 1, 100, 100]

def dj_panel_pf(ax, d, legend=True):
    """浸透率（横軸）と購入頻度（縦軸）。帯は理論の浸透率の位置に描く。"""
    obs, olo, ohi = d["obs"], d["olo"], d["ohi"]
    bg, wg = d["th"][0], d["th"][1]
    ax.fill_between(bg * 100, d["slo"][1], d["shi"][1], color=C["blue"], alpha=0.2, lw=0, label="モデルから生成したデータの 90% 範囲")
    ax.plot(bg * 100, wg, color=C["blue"], lw=1.2, label="Dirichlet モデルの理論値")
    ax.errorbar(obs[0] * 100, obs[1], yerr=[obs[1] - olo[1], ohi[1] - obs[1]], xerr=[(obs[0] - olo[0]) * 100, (ohi[0] - obs[0]) * 100],
                fmt="o", color=C["orange"], ms=4, elinewidth=0.8, capsize=0, zorder=3, label="実際の値（90% 区間）")
    for t, x_, y_ in zip(d["top"], obs[0] * 100, obs[1]):
        ax.annotate(t.replace("ブランド ", ""), (x_, y_), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set_xlabel("浸透率（%）"); ax.set_ylabel(DJ_NAMES[1])
    if legend: ax.legend(frameon=False, fontsize=7, loc="best")

def dj_panel_share(ax, d, i):
    """市場シェア（横軸、対数）と指標 i（0 浸透率、1 購入頻度、2 カテゴリー購買に占める割合、3 再購買率）。"""
    obs, olo, ohi, share = d["obs"], d["olo"], d["ohi"], d["share"]; sc = DJ_SCALE[i]
    order = np.argsort(share); xs = share[order] * 100; xg = d["grid"] * 100
    ax.fill_between(xg, d["slo"][i] * sc, d["shi"][i] * sc, color=C["blue"], alpha=0.2, lw=0)
    ax.plot(xg, d["th"][i] * sc, color=C["blue"], lw=1.2)
    ax.errorbar(xs, obs[i][order] * sc, yerr=[(obs[i] - olo[i])[order] * sc, (ohi[i] - obs[i])[order] * sc],
                fmt="o", color=C["orange"], ms=4, elinewidth=0.8, capsize=0, zorder=3)
    ax.set_xscale("log"); ax.set_xlabel("市場シェア（購買回数、%、対数目盛）"); ax.set_ylabel(DJ_NAMES[i])
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 10, 20, 30, 50])); ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    for t, x_, y_ in zip(d["top"], share * 100, obs[i] * sc):
        ax.annotate(t.replace("ブランド ", ""), (x_, y_), xytext=(3, 2), textcoords="offset points", fontsize=6.5)

DJ_NOTE = ("購買はブランドごとの購買機会で数えた。K は平均とゼロ、S はブランドごとの値のシェア加重平均（Goodhardt, Ehrenberg & Chatfield 1984）。\n"
           "帯はモデルから 200 回生成したデータの 5〜95% の範囲、実際の値の区間は世帯のブートストラップ（200 回）。")

def dj_four(tx, occ, labels, catname, out):
    """1 カテゴリーの 4 枚組（浸透率と購入頻度、浸透率、カテゴリー購買に占める割合、再購買率）。比較用。"""
    d = dj_compute(tx, occ, labels)
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.6)); axs = axs.ravel()
    dj_panel_pf(axs[0], d); axs[0].set_title("(a) 浸透率と購入頻度", fontsize=10)
    for ax, i, ttl in zip(axs[1:], [0, 2, 3], ["(b) 浸透率", "(c) 購入者のカテゴリー購買に占めるシェア", "(d) 前半の購入者が後半にも買った割合"]):
        dj_panel_share(ax, d, i); ax.set_title(ttl, fontsize=10)
    fig.text(0.99, 0.005, f"{SRC}・{catname}、{d['weeks'][0]}〜{d['weeks'][1]} 週の {d['N']:,} 世帯（S = {d['S']:.2f}）。" + DJ_NOTE, ha="right", fontsize=6.2, color=C["gray"])
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, out)

def fig10_2(tx, occ, labels):
    """図 10.2：マーガリン（カップ）とビール。各行が (a) 浸透率と購入頻度、(b) 浸透率とシェア の組。"""
    rows = [("マーガリン（カップ）", load("margarine")), ("ビール", (tx, occ, labels))]
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 6.6))
    for r, (nm, data) in enumerate(rows):
        print("fig10.2", nm); d = dj_compute(*data)
        dj_panel_pf(axs[r, 0], d, legend=(r == 0)); axs[r, 0].set_title(f"{nm}（S = {d['S']:.2f}）　(a) 浸透率と購入頻度", fontsize=10)
        dj_panel_share(axs[r, 1], d, 0); axs[r, 1].set_title(f"{nm}　(b) 浸透率とシェア", fontsize=10)
    note(fig, 0.99, 0.005, f"{SRC}、{DJ_WEEKS[0]}〜{DJ_WEEKS[1]} 週（52 週）。" + DJ_NOTE, ha="right", fontsize=6.2, color=C["gray"])
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, "fig10_2")

# ---------------- 図 18.1 ----------------
def fig18_1(tx, occ, labels):
    """オレンジジュースの週ごとのシェアを、中期の水準（26 週の移動平均）と、そこからのずれに分ける。
    ずれを、週ごとの購買機会の数から決まる標本のばらつき（±2 標準偏差）と比べ、値引き率を重ねる。
    観測の初めの 16 週は購買機会が少ないので除く。
    2026-11-23 作り直し：以前は 13 週移動平均を重ねただけ。ビールでは週ごとの上下がほぼ標本の揺れだったので、
    中期の水準がほぼ変わらず短期の上下が値引きと連動するオレンジジュースに替えた（9 カテゴリーを比較）。"""
    tx, occ, labels = load("oj")
    tx = tx.copy(); tx["brand"] = tx.MANUFACTURER.map(labels).fillna("その他")
    tx["regular"] = tx.SALES_VALUE - tx.RETAIL_DISC
    wk = occ.groupby(["WEEK_NO", "brand"]).size().unstack(fill_value=0)
    w0 = int(os.environ.get("FIRST_WEEK", "17"))   # dunnhumby は観測の初めの 16 週を除く。84.51° は 1
    w1 = int(os.environ.get("NWEEKS", "102"))
    wk = wk.loc[(wk.index >= w0) & (wk.index <= w1)]
    n = wk.sum(1); sh = wk.div(n, axis=0) * 100
    t = tx[(tx.WEEK_NO >= w0) & (tx.WEEK_NO <= w1)]
    fig, ax = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for b, col, ls in [("ブランド A", C["blue"], "-"), ("ブランド B", C["orange"], "--"), ("ブランド C", C["green"], "-.")]:
        s = sh[b]; tr = s.rolling(26, center=True, min_periods=13).mean()
        ax[0].plot(s.index, s.values, color=col, lw=0.6, alpha=0.45)
        ax[0].plot(s.index, tr, color=col, lw=2, ls=ls, label=b)
        de = s - tr; p = tr / 100; band = 2 * np.sqrt(p * (1 - p) / n) * 100
        g = t[t.brand == b].groupby("WEEK_NO"); disc = (-g.RETAIL_DISC.sum() / g.regular.sum()).reindex(s.index) * 100
        dd = disc - disc.rolling(26, center=True, min_periods=13).mean(); m = de.notna() & dd.notna()
        tt = tr.dropna()
        print("fig18.1 oj", b, "mean", round(s.mean(), 1), "mid first/last", round(tt.iloc[0], 1), round(tt.iloc[-1], 1), "range", round(np.ptp(tt), 1),
              "within 2sd", round((de.abs() <= band).mean(), 3), "corr", round(np.corrcoef(de[m], dd[m])[0, 1], 2), "occ/wk", int(n.median()))
        if b == "ブランド A":
            ax[1].fill_between(s.index, -band, band, color=C["light"], lw=0, label="標本のばらつき（±2 標準偏差）")
            ax[1].plot(s.index, de, color=col, lw=0.9, marker="o", ms=2, label="シェアの、中期の水準からのずれ")
            a2 = ax[1].twinx()
            a2.bar(disc.index, disc.values, width=0.8, color=C["gray"], alpha=0.35, label="値引き率（右の目盛り）")
            a2.set_ylabel("値引き率（%）"); a2.set_ylim(0, disc.max() * 2.2); a2.grid(False)
            ax[1].set_zorder(a2.get_zorder() + 1); ax[1].patch.set_visible(False)
            h1, l1 = ax[1].get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    ax[0].set_ylabel("シェア（%）"); ax[0].set_title("週ごとのシェア（細線）と中期の水準（26 週の移動平均、太線）", fontsize=9.5)
    ax[0].legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax[0].set_ylim(0, sh[["ブランド A", "ブランド B", "ブランド C"]].max().max() * 1.15)
    ax[1].axhline(0, color="black", lw=0.6)
    ax[1].set_ylabel("ずれ（ポイント）"); ax[1].set_xlabel("週")
    ax[1].set_title("ブランド A：シェアが跳ね上がる週は、値引きの週と重なる", fontsize=9.5)
    lo, hi = ax[1].get_ylim(); ax[1].set_ylim(lo - (hi - lo) * 0.35, hi)
    fig.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "fig18_1")

# ---------------- 図 19.1 ----------------
def fig19_1(tx, occ, labels):
    v = visits(); N = v[v.DAY <= YEAR1[1]].household_key.nunique()
    o = occ[occ.DAY <= YEAR1[1]]
    top = [f"ブランド {chr(65 + i)}" for i in range(8)]
    buyers = {t: set(o[o.brand == t].household_key) for t in top}
    b = np.array([len(buyers[t]) / N for t in top])
    Dm = np.full((8, 8), np.nan)
    for i, ti in enumerate(top):
        for j, tj in enumerate(top):
            if i != j: Dm[i, j] = len(buyers[ti] & buyers[tj]) / len(buyers[ti])
    mask = ~np.isnan(Dm); X = np.tile(b, (8, 1))[mask]; Y = Dm[mask]
    Dc = (X @ Y) / (X @ X)
    R = Dm / (Dc * np.tile(b, (8, 1)))
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    # モノクロでも値の大小がわかるように、明るさが一方向に変わる色の並びを使う（大きいほど濃い）
    im = ax.imshow(R, cmap="Blues", vmin=0, vmax=3.5)
    for i in range(8):
        for j in range(8):
            if i != j: ax.text(j, i, f"{R[i, j]:.1f}", ha="center", va="center", fontsize=8, color="white" if R[i, j] >= 2.0 else "black")
    lab = [t.replace("ブランド ", "") for t in top]
    ax.set_xticks(range(8)); ax.set_xticklabels(lab); ax.set_yticks(range(8)); ax.set_yticklabels(lab)
    ax.set_xlabel("相手のブランド j"); ax.set_ylabel("ブランド i の購入者")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("実際の重複 ÷ 浸透率から予想される重複")
    print("fig19.1 D", Dc)
    save(fig, "fig19_1")

# ---------------- 図 20.2 ----------------
def deal_repeat(tx, occ):
    """ブランドを初めて買った機会が値引きか定価かで、その後 26 週以内の再購買率を比べる。"""
    # 値引き：支払った単価が、その商品の通常の棚価格（値引き前の単価の最頻値）より 10% 以上低い。
    # 棚価格は SALES_VALUE - RETAIL_DISC から求める（RETAIL_DISC はカードの値引きを含む負の値）。
    t = tx.copy(); t["unit"] = t.SALES_VALUE / t.QUANTITY
    t["shelf"] = ((t.SALES_VALUE - t.RETAIL_DISC) / t.QUANTITY).round(2)
    regular = t.groupby("PRODUCT_ID").shelf.agg(lambda s: s.mode().iloc[0])
    t["deal"] = t.unit <= 0.9 * t.PRODUCT_ID.map(regular)
    deal_b = t.groupby("BASKET_ID").deal.max()
    o = occ.copy(); o["deal"] = o.BASKET_ID.map(deal_b).fillna(False)
    res = []
    for (h, m), d in o.groupby(["household_key", "MANUFACTURER"]):
        first = d.iloc[0]
        if first.WEEK_NO <= 26 or first.WEEK_NO > 76: continue      # 観測の最初の半年と最後の半年は除外
        later = d[(d.DAY > first.DAY) & (d.DAY <= first.DAY + 182)]
        res.append((bool(first.deal), len(later) > 0))
    r = pd.DataFrame(res, columns=["deal", "rep"])
    g = r.groupby("deal").rep.agg(["mean", "count"])
    g["se"] = np.sqrt(g["mean"] * (1 - g["mean"]) / g["count"])
    return g, o.deal.mean()

def fig20_2(tx, occ, labels):
    cats = [("ビール・エール", tx, occ)]
    tx2, occ2, _ = load("oj"); cats.append(("オレンジジュース（冷蔵・果汁 100%）", tx2, occ2))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for c, (nm, t_, o_) in enumerate(cats):
        g, dshare = deal_repeat(t_, o_)
        print("fig20.2", nm, "deal share of occasions", round(dshare, 3)); print(g)
        for d, col, dx in [(False, C["blue"], -0.18), (True, C["orange"], 0.18)]:
            v_, se_, n_ = g.loc[d, "mean"], g.loc[d, "se"], g.loc[d, "count"]
            ax.bar(c + dx, v_ * 100, 0.34, yerr=1.96 * se_ * 100, capsize=3, color=col,
                   label=(["定価で初めて買った", "値引きで初めて買った"][d] if c == 0 else None))
            ax.text(c + dx, v_ * 100 + 1.96 * se_ * 100 + 1.5, f"{v_ * 100:.1f}%\n（{n_:,} 件）", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats])
    ax.set_ylabel("その後 26 週以内に\n同じブランドを再購買した割合（%）"); ax.set_ylim(0, 70)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.text(0.0, -0.26, SRC + "。値引きは通常の棚価格より 10% 以上安い購買。誤差棒は 95% 信頼区間。\n観測の最初と最後の 26 週に初めて買った世帯とブランドの組は除外。", transform=ax.transAxes, fontsize=7, color=C["gray"])
    save(fig, "fig20_2")

# ---------------- 図 21.2 ----------------
MAILER_WEEKS = tuple(int(x) for x in os.environ.get("MAILER_WEEKS", "21,101").split(","))   # 84.51° 版は 1,52

def mailer_compare(name, occ, labels, w0=MAILER_WEEKS[0], w1=MAILER_WEEKS[1], nbrand=6):
    """ブランドごとに、チラシ掲載（店舗 × 商品の件数）の多い週と少ない週の購買機会を比べる。
    観測の初めは記録のある世帯が増えていく（左切断）ので、購買機会は買い物 1,000 回あたりにし、w0 週以降を使う。"""
    ca = pd.read_csv(os.path.join(DATADIR, f"{name}_causal.csv"), dtype=str)
    pr = pd.read_csv(os.path.join(DATADIR, f"{name}_products.csv"), dtype=str)
    ca = ca.merge(pr, on="PRODUCT_ID"); ca["WEEK_NO"] = ca.WEEK_NO.astype(int)
    ca = ca[ca.mailer != "0"]
    v = visits(); v = v.assign(w=(v.DAY - 1 + WSHIFT) // 7 + 1)
    wk = range(w0, w1 + 1); bsk = v.groupby("w").baskets.sum().reindex(wk)
    inv = {v_: k_ for k_, v_ in labels.items()}; rows = []
    for i in range(nbrand):
        b = f"ブランド {chr(65 + i)}"
        if b not in inv: continue
        inten = ca[ca.MANUFACTURER == inv[b]].groupby("WEEK_NO").size().reindex(wk, fill_value=0)
        occw = occ[occ.brand == b].groupby("WEEK_NO").size().reindex(wk, fill_value=0) / bsk * 1000
        hi = inten > inten.median()
        if hi.sum() < 5 or (~hi).sum() < 5: continue
        se = np.sqrt(occw[hi].var() / hi.sum() + occw[~hi].var() / (~hi).sum())
        rows.append((b, occw[hi].mean(), occw[~hi].mean(), se, int(hi.sum())))
    return pd.DataFrame(rows, columns=["brand", "hi", "lo", "se", "nhi"])

def fig21_3(tx, occ, labels):
    # 2026-12-14 旧図 21.2 を図 21.3 に繰り下げ
    cats = [("ビール", "beer", occ, labels)]
    k2, n2 = os.environ.get("MAILER_CAT2", "margarine:マーガリン（カップ）").split(":")   # 84.51° 版は frzpizza:冷凍ピザ（マーガリンはチラシの週が少ない）
    _, occ_m, lab_m = load(k2); cats.append((n2, k2, occ_m, lab_m))
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for ax, (nm, key, o_, l_) in zip(axs, cats):
        r = mailer_compare(key, o_, l_); print("fig21.3", nm); print(r.round(3).to_string())
        xs = np.arange(len(r))
        ax.bar(xs - 0.2, r.lo, 0.4, color=C["light"], label="チラシ掲載の少ない週")
        ax.bar(xs + 0.2, r.hi, 0.4, yerr=1.96 * r.se, capsize=2, color=C["blue"], label="チラシ掲載の多い週")
        top = (r.hi + 1.96 * r.se).max()
        for x_, a_, b_, e_ in zip(xs, r.lo, r.hi, r.se):
            ax.text(x_ + 0.2, b_ + 1.96 * e_ + top * 0.02, f"×{b_ / a_:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(xs); ax.set_xticklabels([b.replace("ブランド ", "") for b in r.brand], fontsize=8)
        ax.set_xlabel("ブランド"); ax.set_title(nm, fontsize=10); ax.set_ylim(0, top * 1.15)
    axs[0].set_ylabel("買い物 1,000 回あたりの\n週の購買機会の数（平均）"); axs[0].legend(frameon=False, fontsize=8, loc="upper right")
    note(fig, 0.99, 0.005, SRC + f"、{MAILER_WEEKS[0]}〜{MAILER_WEEKS[1]} 週。掲載の多少は各ブランドの週あたりの掲載件数（店舗 × 商品）の中央値で分けた。誤差棒は差の 95% 信頼区間。",
             ha="right", fontsize=6.5, color=C["gray"])
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "fig21_3")

# ---------------- 図 22.1 ----------------
def fig22_1(tx, occ, labels, minocc=20):
    """配荷率とシェアの関係。シェアの対数が配荷率に比例して増える（シェア = a × exp(k × 配荷率)）として当てはめる。
    配荷率が 10 ポイント上がるごとにシェアが exp(0.1 k) 倍になる、下に凸の関係。
    購買機会の少ないブランドはシェアと配荷率の推定が不安定なので、minocc 回以上のブランドで当てはめる。"""
    st = occ.groupby("STORE_ID").size(); st = st[st >= 20]
    o = occ[occ.STORE_ID.isin(st.index)]
    tot = st.sum(); res = []
    for m, d in o.groupby("MANUFACTURER"):
        stores = d.STORE_ID.unique()
        res.append((m, st[stores].sum() / tot, len(d) / len(o), len(d)))
    r = pd.DataFrame(res, columns=["m", "dist", "share", "n"]); r = r[r.share > 0]
    f = r[r.n >= minocc]
    k, la = np.polyfit(f.dist, np.log(f.share), 1)
    xs = np.linspace(0, 1, 300); fit = np.exp(la + k * xs)
    step = np.exp(0.1 * k)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for a in ax:
        a.scatter(f.dist * 100, f.share * 100, s=18, color=C["blue"], zorder=3, label=f"購買機会 {minocc} 回以上のブランド")
        sm = r[r.n < minocc]
        a.scatter(sm.dist * 100, sm.share * 100, s=12, facecolor="white", edgecolor=C["gray"], zorder=2, label=f"{minocc} 回未満のブランド")
        a.plot(xs * 100, fit * 100, color=C["orange"], lw=1.6, ls="--", label=f"当てはめた曲線（配荷率が 10 ポイント上がると {step:.2f} 倍）")
        a.set_xlabel("配荷率（%）"); a.set_xlim(0, 103)
    ax[0].set_ylabel("シェア（%）"); ax[0].set_title("(a) 普通の目盛"); ax[0].set_ylim(0, 47)
    ax[1].set_yscale("log"); ax[1].set_ylim(0.005, 80); ax[1].set_title("(b) シェアを対数目盛で表示")
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    note(fig, 0.99, -0.08, SRC + "・ビール・エール。配荷率は、そのブランドが売れた店舗の、カテゴリーの購買機会に占める割合。"
             "曲線は購買機会 %d 回以上のブランドで、シェアの対数を配荷率に回帰したもの。" % minocc, ha="right", fontsize=7, color=C["gray"])
    pred = np.exp(la + k * np.array([0.2, 0.5, 0.8, 1.0])) * 100
    print("fig22.1 stores", len(st), "brands", len(r), "fit brands", len(f), "k", k, "step per 10pt", step, "a", np.exp(la), "pred at 20/50/80/100%", pred)
    save(fig, "fig22_1")

# ---------------- 図 25.2 ----------------
def fig26_2(tx, occ, labels):
    """価格の係数を、世帯のあいだの違い（between）と世帯の中の変化（within）に分ける。
    Mundlak (1978) の方法：世帯ごとの平均を説明変数に加えると、価格の係数は within に一致する。
    (a) は 2026-11-19 からスープ（引数の tx は使わない。以前はビール）。"""
    tx = load("soup")[0]
    t = tx.copy(); t["unit"] = t.SALES_VALUE / t.QUANTITY
    modal = t.groupby("PRODUCT_ID").unit.agg(lambda s: s.round(2).mode().iloc[0])
    t["rp"] = np.log(t.unit / t.PRODUCT_ID.map(modal)); t["lq"] = np.log(t.QUANTITY)
    t = t[np.isfinite(t.rp) & (t.rp.abs() < 1)].copy()
    g = t.groupby("household_key")
    t["rp_m"] = g.rp.transform("mean"); t["lq_m"] = g.lq.transform("mean")
    hh = np.unique(t.household_key.values, return_inverse=True)[1]; G = hh.max() + 1
    def ols(X, y, cluster=None):
        X = np.column_stack([np.ones(len(y))] + list(X)); XtXi = np.linalg.inv(X.T @ X)
        b = XtXi @ X.T @ y; e = y - X @ b
        if cluster is None:
            V = XtXi * (e @ e / (len(y) - X.shape[1]))
        else:  # 世帯でクラスターした標準誤差
            S = np.zeros((cluster.max() + 1, X.shape[1])); np.add.at(S, cluster, X * e[:, None])
            V = XtXi @ (S.T @ S) @ XtXi
        return b, np.sqrt(np.diag(V))
    y = t.lq.values
    b_p, s_p = ols([t.rp.values], y, hh)                                   # 世帯の違いを考慮しない
    hm = t.groupby("household_key")[["rp", "lq"]].mean()
    b_b, s_b = ols([hm.rp.values], hm.lq.values)                           # 世帯の平均どうし（between）
    b_w, s_w = ols([(t.rp - t.rp_m).values], (t.lq - t.lq_m).values, hh)   # 世帯の中の変化（within）
    b_m, s_m = ols([t.rp.values, t.rp_m.values], y, hh)                    # Mundlak：平均を加える
    n_occ = g.size()
    print("fig25.2 n", len(t), "households", G, "median obs/hh", float(n_occ.median()))
    print("  pooled  %.3f (%.3f)" % (b_p[1], s_p[1]))
    print("  between %.3f (%.3f)" % (b_b[1], s_b[1]))
    print("  within  %.3f (%.3f)" % (b_w[1], s_w[1]))
    print("  mundlak beta %.3f (%.3f)  pi(mean) %.3f (%.3f)  t(pi) %.2f" % (b_m[1], s_m[1], b_m[2], s_m[2], b_m[2] / s_m[2]))
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"width_ratios": [1, 1]})
    ax = axs[0]
    vals = [b_p[1], b_b[1], b_w[1], b_m[1], b_m[2]]; ses = [s_p[1], s_b[1], s_w[1], s_m[1], s_m[2]]
    ax.errorbar([0, 1, 2, 3], vals[:4], yerr=[1.96 * v for v in ses[:4]], fmt="o", color=C["blue"], capsize=5, ms=6)
    ax.errorbar([4], vals[4:], yerr=[1.96 * ses[4]], fmt="s", color=C["orange"], mfc="white", capsize=5, ms=6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(["世帯の違いを\n考慮しない", "世帯の\nあいだの違い\n（平均同士\nの比較）", "世帯の中の\n変化（固定\n効果の方法）", "価格の係数\n（ムンドラク\nの方法）", "平均価格\nの係数\n（ムンドラク\nの方法）"], fontsize=7.5)
    ax.set_xlim(-0.6, 4.7); ax.set_ylabel("係数")
    ax.set_title("(a) スープ：1 回の購入個数", fontsize=9.5)
    for x_, b_ in zip([0, 1, 2, 3, 4], vals): ax.text(x_ + 0.12, b_, f"{b_:.2f}", va="center", fontsize=8.5)
    # (b) マーガリンのブランド選択（多項ロジット、mundlak_mnl.py）
    import mundlak_mnl as mm
    e = mm.estimates(); ax = axs[1]
    keys = ["price_nomean", "price_mean", "mean_price"]
    vals = [e[k][0] for k in keys]; ses = [e[k][1] for k in keys]
    ax.errorbar([0, 1], vals[:2], yerr=[1.96 * v for v in ses[:2]], fmt="o", color=C["blue"], capsize=5, ms=6)
    ax.errorbar([2], vals[2:], yerr=[1.96 * ses[2]], fmt="s", color=C["orange"], mfc="white", capsize=5, ms=6)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["価格の係数\n（平均価格なし）", "価格の係数\n（平均価格あり、\nムンドラクの方法）", "平均価格の係数"], fontsize=8)
    ax.set_xlim(-0.6, 2.7); ax.set_title("(b) マーガリン：ブランドの選択（多項ロジット）", fontsize=9.5)
    for x_, b_ in zip([0, 1, 2], vals): ax.text(x_ + 0.1, b_, f"{b_:.2f}", va="center", fontsize=9)
    print("  margarine", {k: (round(e[k][0], 3), round(e[k][1], 3)) for k in keys})
    note(fig, 0.99, -0.08, SRC + f"。(a) は対数の購入個数を対数の相対価格に回帰。(b) はマーガリン（カップ）の上位 5 ブランド、{mm.G:,} 世帯。\n(b) はロジットで固定効果の方法を使いにくいため、固定効果の点はない。縦の線は 95% の区間。",
             ha="right", fontsize=7, color=C["gray"])
    fig.tight_layout()
    save(fig, "fig26_2")

# ---------------- 図 26.3（縮小。2026-11-20 に 24.1 から変更） ----------------
def fig27_3(tx, occ, labels):
    g = occ.groupby("household_key").agg(n=("brand", "size"), x=("brand", lambda s: (s == "ブランド A").sum()))
    g = g[g.n >= 1]
    x, n = g.x.values, g.n.values
    def nll(p):
        al, be = np.exp(p)
        return -np.sum(special.betaln(x + al, n - x + be) - special.betaln(al, be))
    al, be = np.exp(optimize.minimize(nll, [0, 0], method="Nelder-Mead").x)
    raw = x / n; post = (x + al) / (n + al + be)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    jit = n * np.exp(rng.normal(0, 0.06, len(n)))
    ax.scatter(jit, raw, s=8, color=C["gray"], alpha=0.35, lw=0, label="その世帯の記録だけから計算した割合")
    ax.scatter(jit, post, s=8, color=C["blue"], alpha=0.6, lw=0, label="階層モデルによる推定値（縮小後）")
    ax.axhline(al / (al + be), color=C["orange"], lw=1.2, ls="--", label=f"全世帯の平均 {al / (al + be):.2f}")
    ax.set_xscale("log"); ax.set_xlabel("その世帯のビールの購買回数（対数目盛）")
    ax.set_ylabel("ブランド A を選ぶ確率の推定値"); ax.set_ylim(-0.03, 1.03)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    print("fig26.3 alpha beta", al, be, "households", len(g))
    save(fig, "fig27_3")

# ---------------- 図 17.2, 16.3（BG/NBD、来店） ----------------
WSHIFT = int(os.environ.get("WSHIFT", "0"))   # 日から週への換算のずれ。84.51° 版は 6（パッケージの week 1 は 1 月 1 日だけ）
NW = int(os.environ.get("NWEEKS", "102"))   # 週の数。84.51° 版は 52
BG_CAL = int(os.environ.get("BG_CAL", "364")); BG_HOLD = int(os.environ.get("BG_HOLD", "49"))   # 推定の期間（日）と予測の期間（週）。84.51° 版は 182 と 26

def bgnbd_data(cal_end=BG_CAL):
    v = visits(); v = v[v.DAY <= cal_end + 7 * BG_HOLD]
    rows = []
    for h, d in v.groupby("household_key"):
        days = np.sort(d.DAY.values); cal = days[days <= cal_end]
        if len(cal) == 0 or cal[0] > 56: continue   # 最初の 8 週に来店した世帯（コホート）に限る
        f = cal[0]; x = len(cal) - 1; tx_ = (cal[-1] - f) / 7; T = (cal_end - f) / 7
        hold = ((days > cal_end) & (days <= cal_end + 7 * BG_HOLD)).sum()
        rows.append((h, x, tx_, T, hold))
    return pd.DataFrame(rows, columns=["h", "x", "tx", "Tcal", "hold"])

def bgnbd_ll(p, x, tx_, T):
    r, al, a, b = np.exp(p)
    A1 = special.gammaln(r + x) - special.gammaln(r) + r * np.log(al)
    A2 = special.betaln(a, b + x) - special.betaln(a, b)
    A3 = -(r + x) * np.log(al + T)
    A4 = np.where(x > 0, special.betaln(a + 1, b + np.maximum(x, 1) - 1) - special.betaln(a, b) - (r + x) * np.log(al + tx_), -np.inf)
    return np.sum(A1 + np.logaddexp(A2 + A3, A4))

def bgnbd_palive(r, al, a, b, x, tx_, T):
    x = np.asarray(x, float)
    term = np.where(x > 0, (a / (b + np.maximum(x, 1) - 1)) * ((al + T) / (al + tx_)) ** (r + x), 0.0)
    return 1 / (1 + term)

def bgnbd_cexp(r, al, a, b, x, tx_, T, t):
    x = np.asarray(x, float)
    hyp = special.hyp2f1(r + x, b + x, a + b + x - 1, t / (al + T + t))
    num = (a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + t)) ** (r + x) * hyp)
    term = np.where(x > 0, (a / (b + np.maximum(x, 1) - 1)) * ((al + T) / (al + tx_)) ** (r + x), 0.0)
    return num / (1 + term)

BG = None
def bg_fit():
    global BG
    if BG is None:
        d = bgnbd_data()
        res = optimize.minimize(lambda p: -bgnbd_ll(p, d.x.values, d.tx.values, d.Tcal.values), np.log([1, 1, 1, 5]),
                                method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-7, "fatol": 1e-7})
        BG = (d, np.exp(res.x)); print("BG/NBD params r, alpha, a, b =", np.exp(res.x), "n", len(d))
    return BG

def fig17_2(tx, occ, labels):
    d, (r, al, a, b) = bg_fit()
    T = round(BG_CAL / 7); xs = np.arange(0, 101); ts = np.linspace(0, T, 105)
    Z = np.array([[bgnbd_palive(r, al, a, b, x, t_, T) if (x == 0 or t_ > 0) else np.nan for x in xs] for t_ in ts])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    im = ax.pcolormesh(xs, ts, Z, cmap="viridis", vmin=0, vmax=1, shading="auto")
    cs = ax.contour(xs, ts, np.ma.masked_invalid(Z), levels=[0.1, 0.5, 0.9], colors="white", linewidths=0.8)   # nan を 1 で埋めると t = 0 の行に等高線と数字が出るので、埋めずに隠す（2026-12-07）
    ax.clabel(cs, fmt="%.1f", fontsize=8)
    ax.set_xlabel(f"観測期間（{T} 週）の再来店の回数"); ax.set_ylabel("最後に来店した時点（週）")
    ax.grid(False); cb = fig.colorbar(im, ax=ax); cb.set_label("まだ離脱していない確率")
    save(fig, "fig17_2")

def fig17_3(tx, occ, labels):
    d, (r, al, a, b) = bg_fit()
    d = d.copy(); d["pred"] = bgnbd_cexp(r, al, a, b, d.x.values, d.tx.values, d.Tcal.values, BG_HOLD)
    if BG_CAL >= 300:
        d["bin"] = pd.cut(d.x, [-1, 4, 9, 19, 39, 59, 79, 99, 149, 1e9],
                          labels=["0–4", "5–9", "10–19", "20–39", "40–59", "60–79", "80–99", "100–149", "150+"])
    else:   # 推定の期間が短い（84.51° 版の 26 週）ときは、世帯が数件しかない 150 回以上の区分を 100 回以上にまとめる
        d["bin"] = pd.cut(d.x, [-1, 4, 9, 19, 39, 59, 79, 99, 1e9],
                          labels=["0–4", "5–9", "10–19", "20–39", "40–59", "60–79", "80–99", "100+"])
    g = d.groupby("bin", observed=True)[["hold", "pred"]].mean()
    d["naive"] = (d.x + 1) / (d.Tcal + 1) * BG_HOLD   # 前の期間の来店頻度がそのまま続くとした予測
    naive = d.groupby("bin", observed=True).naive.mean()
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    xs = np.arange(len(g))
    ax.plot(xs, g.hold, color="black", marker="o", ms=4, label=f"実際の来店回数（後の {BG_HOLD} 週）")
    ax.plot(xs, g.pred, color=C["blue"], marker="s", ms=4, label="BG/NBD モデルの予測")
    ax.plot(xs, naive.values, color=C["orange"], ls="--", label="前の期間と同じ頻度が続くとした予測")
    cnt = d.groupby("bin", observed=True).size()
    ax.set_xticks(xs); ax.set_xticklabels([f"{i}\n({n})" for i, n in zip(g.index, cnt)], fontsize=7.5)
    ax.set_xlabel(f"前の {round(BG_CAL / 7)} 週の再来店の回数（かっこ内は世帯数）"); ax.set_ylabel(f"後の {BG_HOLD} 週の来店回数（平均）")
    ax.legend(frameon=False, fontsize=8)
    print("fig17.3", g.round(1).to_string())
    save(fig, "fig17_3")

# ---------------- 図 20.1（全カテゴリの売上上位 400 商品） ----------------
def fig20_1(tx, occ, labels, first_week=int(os.environ.get("FIRST_WEEK", "21")), out="fig20_1"):
    """値引きの週の前後の販売。dunnhumby は世帯パネルの購買の記録で、観測の初めの十数週は記録のある世帯が
    少しずつ増えていく（左切断）。そこで (1) 各週の販売個数をその週の全買い物の数で割って世帯数の変化を除き、
    (2) 世帯数がほぼ一定になる first_week 週以降の値引きだけを使う。"""
    d = pd.read_csv(os.path.join(DATADIR, "prodweek.csv"), dtype={"PRODUCT_ID": str})
    v = visits(); v = v.assign(w=(v.DAY - 1 + WSHIFT) // 7 + 1)
    baskets = v.groupby("w").baskets.sum().reindex(range(1, NW + 1)).values
    top = d.groupby("PRODUCT_ID").qty.sum().sort_values(ascending=False).index[:400]
    d = d[d.PRODUCT_ID.isin(top)]
    Q = d.pivot(index="PRODUCT_ID", columns="WEEK_NO", values="qty").reindex(columns=range(1, NW + 1)).fillna(0)
    Dq = d.pivot(index="PRODUCT_ID", columns="WEEK_NO", values="qty_disc").reindex(columns=range(1, NW + 1)).fillna(0)
    deal = (Dq / Q.replace(0, np.nan)).fillna(0) >= 0.5   # 販売個数の半分以上が店頭値引きで売れた週
    R = Q.values / baskets * 1000                           # 買い物 1,000 回あたりの販売個数
    cur = []
    for r_, pid in enumerate(Q.index):
        q = R[r_]; qq = Q.values[r_]; dl = deal.loc[pid].values
        for j in range(first_week + 3, NW - 6):                    # j は 0 始まりの列（j = 週 - 1）。前 4 週も first_week 以降
            if dl[j] and not dl[j - 4:j].any() and not dl[j + 1:j + 7].any():
                if qq[j - 4:j].mean() >= 5: cur.append(q[j - 4:j + 7] / q[j - 4:j].mean())
    c = np.array(cur); rel = np.arange(-4, 7)
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.plot(rel, c.mean(0), color=C["blue"], marker="o", ms=4, label="平均")
    ax.plot(rel, np.median(c, 0), color=C["orange"], marker="s", ms=3, ls="--", label="中央値")
    ax.axhline(1, color="black", lw=0.6); ax.axvspan(-0.4, 0.4, color=C["red"], alpha=0.12)
    ax.set_xlabel("値引きの週（0）からの週数"); ax.set_ylabel("買い物 1,000 回あたりの販売数\n（値引き前 4 週の平均 = 1）")
    ax.legend(frameon=False, fontsize=8)
    lo_ = min(c.mean(0).min(), np.median(c, 0).min()); ax.set_ylim(min(0.8, lo_ - 0.17), None)   # 注記が線と重ならないように下に余白を取る（2026-12-07）
    ax.text(0.99, 0.03, f"売上上位 400 商品で、前後に値引きのない 1 週だけの値引き {len(c)} 件" + (f"（{first_week} 週目以降）" if first_week > 1 else ""),
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=C["gray"])
    print("fig20.1 events", len(c), "mean", np.round(c.mean(0), 2), "median", np.round(np.median(c, 0), 2))
    save(fig, out)

DJ_CATS = [("マーガリン", "margarine"), ("ビール", "beer"), ("オレンジジュース", "oj"), ("ミネラルウォーター", "water"), ("炭酸飲料 2 L", "sd2l")]

def fig11_1(tx, occ, labels):
    """図 11.1：5 カテゴリーで、購入頻度と反復購買率の実際の値を Dirichlet の理論値と比べる。"""
    fig, ax = plt.subplots(1, 3, figsize=(11.0, 3.8)); rows = []
    for (nm, key), col, mk in zip(DJ_CATS, SEQ, ["o", "s", "^", "D", "v"]):
        print("fig11.1", nm); d = dj_compute(*load(key), nsim=2)
        sh, o, t = d["share"] * 100, d["obs"], d["thb"]
        ax[0].scatter(sh, o[1] / t[1], s=22, color=col, marker=mk, label=nm, alpha=0.85)
        ax[1].scatter(t[3] * 100, o[3] * 100, s=22, color=col, marker=mk, alpha=0.85)
        ax[2].scatter(d["newb_th"] * 100, d["newb"] * 100, s=22, color=col, marker=mk, alpha=0.85)
        print("fig11.1", nm, "new-buyer ratio", np.round(np.mean(d["newb"] / d["newb_th"]), 2), "repeat ratio", np.round(np.nanmean(o[3] / t[3]), 2))
        small = d["share"] < 0.1
        rows.append((nm, len(sh), d["B"], d["W"], d["S"], d["S_ls"], np.nanmin(d["S_j"]), np.nanmax(d["S_j"]),
                     np.mean(o[1][small] / t[1][small]) if small.any() else np.nan, np.mean(o[1][~small] / t[1][~small]),
                     np.nanmean(o[3] / t[3]), np.mean(np.abs(o[0] - t[0]) / t[0])))
    ax[0].axhline(1, color="black", lw=0.7); ax[0].set_xscale("log")
    ax[0].xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); ax[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].set_xlabel("市場シェア（%、対数目盛）"); ax[0].set_ylabel("購入頻度：実際の値 ÷ モデルの理論値")
    ax[0].set_title("(a) 購入頻度のずれ", fontsize=10); ax[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    ax[0].set_ylim(0.4, 2.2)
    ax[1].plot([0, 80], [0, 80], color="black", lw=0.7); ax[1].set_xlim(30, 75); ax[1].set_ylim(0, 75)
    ax[1].set_xlabel("反復購買率：モデルの理論値（%）"); ax[1].set_ylabel("反復購買率：実際の値（%）")
    ax[1].set_title("(b) 前半の購入者が後半にも買った割合", fontsize=10)
    ax[2].plot([0, 30], [0, 30], color="black", lw=0.7); ax[2].set_xlim(0, 22); ax[2].set_ylim(0, 22); ax[2].set_xticks([0, 5, 10, 15, 20]); ax[2].set_yticks([0, 5, 10, 15, 20])
    ax[2].set_xlabel("新規購入率：モデルの理論値（%）"); ax[2].set_ylabel("新規購入率：実際の値（%）")
    ax[2].set_title("(c) 前半の非購入者が後半に買った割合", fontsize=10)
    note(fig, 0.99, 0.005, f"{SRC}、{DJ_WEEKS[0]}〜{DJ_WEEKS[1]} 週。点は {DJ_WEEKS[1] - DJ_WEEKS[0] + 1} 週の購買機会が 50 回以上のブランド。モデルは Goodhardt, Ehrenberg & Chatfield (1984) の方法で当てはめた。",
             ha="right", fontsize=6.5, color=C["gray"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    r = pd.DataFrame(rows, columns=["cat", "nbrand", "B", "W", "S_w", "S_ls", "Sj_min", "Sj_max", "freq_ratio_small", "freq_ratio_large", "rep_ratio", "pen_abs_err"])
    print(r.round(2).to_string()); r.round(3).to_csv(os.path.join(DATADIR, "dj_summary.csv"), index=False)
    save(fig, "fig11_1")

# ---------------- 図 19.2（買い物かごの中の商品分類のリフト） ----------------
LIFT_CATS = [("SOFT DRINKS", "清涼飲料"), ("FLUID MILK PRODUCTS", "牛乳"), ("BAKED BREAD/BUNS/ROLLS", "パン"), ("CHEESE", "チーズ"),
             ("BAG SNACKS", "袋入りスナック"), ("BEEF", "牛肉"), ("TROPICAL FRUIT", "熱帯果物（バナナなど）"), ("EGGS", "卵"),
             ("REFRGRATD JUICES/DRNKS", "冷蔵ジュース"), ("COLD CEREAL", "シリアル"), ("LUNCHMEAT", "ランチミート"), ("SOUP", "スープ"),
             ("DRY NOODLES/PASTA", "乾麺・パスタ"), ("VEGETABLES - SHELF STABLE", "野菜の缶詰・瓶詰"),
             ("SALAD MIX", "サラダ用野菜"), ("SALD DRSNG/SNDWCH SPRD", "ドレッシング"), ("BEERS/ALES", "ビール・エール")]

def lift_table():
    cnt = pd.read_csv(os.path.join(DATADIR, "basket_counts.csv")).set_index("commodity").baskets
    pr = pd.read_csv(os.path.join(DATADIR, "basket_pairs.csv"))
    N = cnt["__ALL__"]; pr["lift"] = pr.baskets * N / (pr.a.map(cnt) * pr.b.map(cnt))
    return N, cnt, pr

def fig19_2(tx=None, occ=None, labels=None):
    N, cnt, pr = lift_table()
    keys = [k for k, _ in LIFT_CATS]; names = [n for _, n in LIFT_CATS]; m = len(keys)
    L = np.full((m, m), np.nan)
    d = {(a, b): l for a, b, l in zip(pr.a, pr.b, pr.lift)}
    for i in range(m):
        for j in range(m):
            if i != j: L[i, j] = d[tuple(sorted((keys[i], keys[j])))]
    fig, ax = plt.subplots(figsize=(7.0, 5.8))
    # 2026-12-13 図 19.1（青）と区別できる色相で、モノクロでも大小がわかるよう明るさが一方向に変わる色（黄→橙→茶、大きいほど濃い）
    off0 = L[~np.isnan(L)]; mean_lift = off0.mean()
    im = ax.imshow(np.log2(L), cmap="YlOrBr", vmin=0, vmax=np.log2(5))
    for i in range(m):
        for j in range(m):
            if i != j: ax.text(j, i, f"{L[i, j]:.1f}", ha="center", va="center", fontsize=6, color="white" if L[i, j] >= 3.0 else "black")
    ax.set_xticks(range(m)); ax.set_xticklabels(names, rotation=70, ha="right", fontsize=7.5)
    ax.set_yticks(range(m)); ax.set_yticklabels(names, fontsize=7.5); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8); cb.set_label("リフト（対数目盛、1 = 偶然と同じ）")
    tk = [1, 1.5, 2, 3, 4, 5]; cb.set_ticks(np.log2(tk)); cb.set_ticklabels([str(t) for t in tk])
    print("fig19.2 mean lift", mean_lift)
    off = L[~np.isnan(L)]
    print("fig19.2 baskets", N, "median lift", np.median(off), "min", off.min(), "max", off.max(), "share >1", (off > 1).mean())
    for (a, b) in [("SALAD MIX", "SALD DRSNG/SNDWCH SPRD"), ("DRY NOODLES/PASTA", "VEGETABLES - SHELF STABLE"), ("BEERS/ALES", "FLUID MILK PRODUCTS"), ("BEERS/ALES", "BAG SNACKS"), ("FLUID MILK PRODUCTS", "COLD CEREAL")]:
        print("  ", a, b, round(d[tuple(sorted((a, b)))], 2))
    save(fig, "fig19_2")

# ---------------- 図 16.3（途中で登場した品目のトライアルと反復） ----------------
def bass_cum(t, m, p, q):
    e = np.exp(-(p + q) * t); return m * (1 - e) / (1 + q / p * e)

def fig16_3(tx=None, occ=None, labels=None, item=None, out="fig16_3"):
    item = item or os.environ.get("NEW_ITEM", "13511722")
    t = pd.read_csv(os.path.join(DATADIR, "newitem_tx.csv"), dtype={"PRODUCT_ID": str})
    t = t[t.PRODUCT_ID == item].sort_values(["household_key", "DAY"])
    t["k"] = t.groupby("household_key").cumcount()          # その世帯の何回目の購入か（0 = 初めて）
    w0 = t.WEEK_NO.min(); wk = np.arange(w0, int(os.environ.get("NWEEKS", "102")) + 1); x = wk - w0 + 1   # 84.51° 版は 52 週まで
    trial = t[t.k == 0].groupby("WEEK_NO").size().reindex(wk, fill_value=0).values
    rep = t[t.k >= 1].groupby("WEEK_NO").size().reindex(wk, fill_value=0).values
    second = t[t.k == 1].groupby("WEEK_NO").size().reindex(wk, fill_value=0).values
    cum = np.cumsum(trial); cum2 = np.cumsum(second)
    def loss(z):
        m, p, q = np.exp(z); return np.sum((bass_cum(x, m, p, q) - cum) ** 2)
    rs = [optimize.minimize(loss, [np.log(cum[-1] * 1.2), np.log(p0), np.log(q0)], method="Nelder-Mead", options={"maxiter": 8000, "xatol": 1e-8, "fatol": 1e-8})
          for p0 in (0.005, 0.03) for q0 in (0.02, 0.2)]
    m, p, q = np.exp(min(rs, key=lambda r: r.fun).x)
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].bar(x, trial, color=C["blue"], width=1.0, label="初めての購入")
    ax[0].bar(x, rep, bottom=trial, color=C["orange"], width=1.0, label="2 回目以降の購入")
    ax[0].set_xlabel("最初の販売の記録からの週"); ax[0].set_ylabel("週ごとの購入の回数"); ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(x, cum, color="black", lw=1.3, label="一度でも買った世帯（累積）")
    ax[1].plot(x, bass_cum(x, m, p, q), color=C["blue"], ls="--", label=f"Bass モデル（p = {p:.3f}, q = {q:.3f}）")
    ax[1].plot(x, cum2, color=C["orange"], lw=1.3, label="2 回以上買った世帯（累積）")
    ax[1].set_xlabel("最初の販売の記録からの週"); ax[1].set_ylabel("世帯の数"); ax[1].legend(frameon=False, fontsize=8)
    print("fig16.3 item", item, "first week", w0, "weeks", len(x), "triers", cum[-1], "repeaters", cum2[-1], "repeat rate", cum2[-1] / cum[-1],
          "purchases", len(t), "m p q", m, p, q)
    save(fig, out)

# ---------------- 図 18.2（シェアの変化を浸透率と購入頻度に分ける） ----------------
CAT_JA = {"beer": "ビール・エール", "oj": "オレンジジュース", "sd2l": "炭酸飲料 2 リットル", "water": "ミネラルウォーター", "margarine": "マーガリン"}

_h = [int(x) for x in os.environ.get("HALVES", "110,410,411,711").split(",")]; HALF1, HALF2 = tuple(_h[:2]), tuple(_h[2:])   # 84.51° 版は 1,182,183,364。 世帯の記録が出そろう 16 週目より後を、同じ長さ（301 日）の前半と後半に分ける

def growth_decomp(minbuyers=40):
    """シェア（カテゴリーの購買機会に占める割合）の変化を、相対的な浸透率の変化と相対的な購入頻度の変化に分ける。
    シェア = (ブランドの購入世帯 / カテゴリーの購入世帯) × (ブランドの購入頻度 / カテゴリーの購入頻度) なので、対数の変化は 2 つの和になる。"""
    hh = panel_households(); rows = []
    for name in CAT_JA:
        _, o, _ = load(name)
        cat = []
        for lo, hi in (HALF1, HALF2):
            c = counts_in(o, lo, hi, hh); cat.append(((c > 0).sum(), c.sum()))
        for b, d in o[o.brand != "その他"].groupby("brand"):
            r = []
            for lo, hi in (HALF1, HALF2):
                c = counts_in(d, lo, hi, hh); r.append(((c > 0).sum(), c.sum()))
            if min(r[0][0], r[1][0]) >= minbuyers:
                ds = np.log(r[1][1] / cat[1][1]) - np.log(r[0][1] / cat[0][1])
                db = np.log(r[1][0] / cat[1][0]) - np.log(r[0][0] / cat[0][0])
                rows.append((name, b, r[0][0], r[1][0], ds, db, ds - db))
    return pd.DataFrame(rows, columns=["cat", "brand", "n1", "n2", "ds", "db", "dw"]), len(hh)

def fig18_2(tx=None, occ=None, labels=None):
    g, nh = growth_decomp()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pct = lambda v: (np.exp(v) - 1) * 100
    lim = np.abs(g.ds).max() * 1.08; xs = np.linspace(-lim, lim, 50)
    # モノクロでも区別できるように、浸透率は塗りつぶした丸と実線、購入頻度は白抜きの四角と一点鎖線にする
    ax.plot(pct(xs), pct(xs), color=C["gray"], lw=0.8, ls=":"); ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
    sl = np.sum(g.ds * g.db) / np.sum(g.ds ** 2)
    ax.scatter(pct(g.ds), pct(g.db), s=28, marker="o", facecolor=C["blue"], edgecolor=C["blue"], label="浸透率の変化", zorder=3)
    ax.scatter(pct(g.ds), pct(g.dw), s=28, marker="s", facecolor="white", edgecolor=C["orange"], linewidth=1.2, label="購入頻度の変化", zorder=3)
    ax.plot(pct(xs), pct(sl * xs), color=C["blue"], lw=1.4, ls="-", label=f"浸透率の傾き（{sl:.2f}）")
    ax.plot(pct(xs), pct((1 - sl) * xs), color=C["orange"], lw=1.4, ls="-.", label=f"購入頻度の傾き（{1 - sl:.2f}）")
    ax.set_xlabel("シェアの変化（前半から後半、%）"); ax.set_ylabel("浸透率と購入頻度の変化（%）")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    note(ax, 0.99, 0.02, f"5 つのカテゴリーの {len(g)} ブランド。変化はカテゴリー全体との比。\n点線は、シェアの変化のすべてが一方で起きた場合", transform=ax.transAxes, ha="right", fontsize=7.5, color=C["gray"])
    print("fig18.2 brands", len(g), "households", nh, "slope pen", sl, "slope freq", 1 - sl, "corr", np.corrcoef(g.ds, g.db)[0, 1], np.corrcoef(g.ds, g.dw)[0, 1])
    g80 = g[(g.n1 >= 80) & (g.n2 >= 80)]; print("  buyers >= 80:", len(g80), "slope pen", np.sum(g80.ds * g80.db) / np.sum(g80.ds ** 2))
    print(" ", g.groupby("cat").size().to_dict(), "sign agree pen", (np.sign(g.ds) == np.sign(g.db)).mean(), "freq", (np.sign(g.ds) == np.sign(g.dw)).mean())
    save(fig, "fig18_2")

def table11_2(tx, occ, labels):
    """表 11.2：各カテゴリーで 52 週のシェアが大きい 3 ブランドの、浸透率と購入頻度の実測と Dirichlet の理論値（2026-11-24）。
    ブランドの記号は load() の記号（期間全体、1 回の買い物で金額が最大のブランドを数えた順）のまま。"""
    names = {"マーガリン": "マーガリン（カップ）", "炭酸飲料 2 L": "炭酸飲料（2 リットル）"}
    out = ["| カテゴリー | ブランド | 52 週のシェア | 浸透率（実測／理論値） | 購入頻度（実測／理論値） |", "|---|---|---|---|---|"]
    for nm, key in DJ_CATS:
        d = dj_compute(*load(key), nsim=2)
        sh, o, t = d["share"], d["obs"], d["thb"]
        for k, i in enumerate(np.argsort(-sh)[:3]):
            out.append(f"| {names.get(nm, nm) if k == 0 else ''} | {d['top'][i].replace('ブランド ', '')} | {sh[i] * 100:.0f}% | "
                       f"{o[0][i] * 100:.0f}%／{t[0][i] * 100:.0f}% | {o[1][i]:.1f} 回／{t[1][i]:.1f} 回 |")
    txt = "\n".join(out); print(txt)
    _bd = os.path.join(DATADIR, "..", "..", "build"); os.makedirs(_bd, exist_ok=True)
    open(os.path.join(_bd, "table11_2.md"), "w", encoding="utf-8").write(txt + "\n")

ALL = {"20.1": fig20_1, "1.1": fig01_1, "8.2": fig08_2, "10.1": fig10_1, "10.2": fig10_2, "18.1": fig18_1, "19.1": fig19_1,
       "20.2old": fig20_2,   # 2026-11-19 から図 20.2 は promo_repeat.py で作る
       "16.3": fig16_3, "18.2": fig18_2, "19.2": fig19_2, "21.3": fig21_3, "22.1": fig22_1, "26.2": fig26_2, "27.3": fig27_3, "27.4": fig27_4,
       "17.2": fig17_2, "17.3": fig17_3, "t11.2": table11_2,
       "10.2oj": lambda *_: dj_four(*load("oj"), catname="オレンジジュース（冷蔵・果汁 100%）", out="fig10_2_oj"),
       "10.2sd2l": lambda *_: dj_four(*load("sd2l"), catname="炭酸飲料 2 リットル", out="fig10_2_sd2l"),
       "10.2water": lambda *_: dj_four(*load("water"), catname="ミネラルウォーター", out="fig10_2_water")}

ALL["11.1"] = fig11_1
ALL["10.2margarine"] = lambda *_: dj_four(*load("margarine"), catname="マーガリン（カップ）", out="fig10_2_margarine")

if __name__ == "__main__":
    keys = sys.argv[1:] or list(ALL)
    tx, occ, labels = load()
    for k in keys: ALL[k](tx, occ, labels)
