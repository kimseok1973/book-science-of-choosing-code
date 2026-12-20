"""シミュレーションの図（データ不要）。
使い方: python sim_figures.py [図番号 ...]   例: python sim_figures.py 9.1 9.2
引数なしなら全部作る。乱数の種は固定。"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from figstyle import C, SEQ, save, note

rng = np.random.default_rng(20261117)

# モノクロでも区別できるように、色ごとに線の種類を決めておく
LS = {C["blue"]: "-", C["orange"]: "--", C["gray"]: "-.", C["green"]: ":"}

def fig02_2():
    # 予測誤差による学習（Rescorla-Wagner）
    T, a = 60, 0.2
    R = np.ones(T); R[30:] = 1.0
    cases = {"体験が期待どおり（報酬 1.0 のまま）": 1.0,
             "体験が期待を上回る（31 回目から 1.5）": 1.5,
             "体験が期待を下回る（31 回目から 0.5）": 0.5}
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for (lab, r2), col in zip(cases.items(), [C["gray"], C["blue"], C["orange"]]):
        R = np.ones(T); R[30:] = r2
        V = np.zeros(T + 1); d = np.zeros(T)
        for t in range(T):
            d[t] = R[t] - V[t]; V[t + 1] = V[t] + a * d[t]
        ax[0].plot(np.arange(1, T + 1), V[1:], color=col, ls=LS[col], label=lab)
        ax[1].plot(np.arange(1, T + 1), d, color=col, ls=LS[col])
    ax[0].set_xlabel("経験の回数"); ax[0].set_ylabel("期待 V")
    ax[1].set_xlabel("経験の回数"); ax[1].set_ylabel("予測誤差 δ = R − V")
    ax[1].axhline(0, color="black", lw=0.6)
    ax[0].legend(loc="lower right", frameon=False, fontsize=8)
    ax[0].set_title("期待の学習"); ax[1].set_title("予測誤差")
    save(fig, "fig02_3")

def fig04_1():
    # 減衰する記憶と出稿パターン
    W, lam = 52, 0.8
    conc = np.zeros(W); conc[0:4] = 5            # 4 週に集中して 20 回
    spread = np.zeros(W); spread[0:40:2] = 1     # 2 週おきに 1 回ずつ 20 回
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for x, lab, col in [(conc, "集中出稿（最初の 4 週に 20 回）", C["orange"]),
                        (spread, "分散出稿（2 週おきに 1 回、計 20 回）", C["blue"])]:
        A = np.zeros(W); prev = 0
        for t in range(W):
            prev = lam * prev + x[t]; A[t] = prev
        ax.plot(np.arange(1, W + 1), A, color=col, ls=LS[col], label=lab)
        ax.bar(np.arange(1, W + 1), x * 0.25, color=col, alpha=0.25, width=0.8)
    ax.set_xlabel("週"); ax.set_ylabel("記憶の水準 A（λ = 0.8）")
    ax.legend(frameon=False)
    ax.text(0.99, 0.95, "棒は出稿回数（縮尺 1/4）", transform=ax.transAxes, ha="right", va="top", fontsize=8, color=C["gray"])
    save(fig, "fig04_1")

def bass_F(t, p, q):
    e = np.exp(-(p + q) * t)
    return (1 - e) / (1 + (q / p) * e)

def fig06_1():
    t = np.linspace(0, 30, 301)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(t, bass_F(t, 0.08, 1e-9), color=C["gray"], label="独立な採用のみ（p = 0.08, q = 0）")
    ax.plot(t, bass_F(t, 0.01, 0.5), color=C["blue"], label="模倣による採用が中心（p = 0.01, q = 0.5）")
    ax.set_xlabel("時間"); ax.set_ylabel("採用した人の割合（累積）")
    ax.set_ylim(0, 1.02); ax.legend(frameon=False, loc="lower right")
    save(fig, "fig06_1")

def fig08_1():
    # 好みのばらつきと「同じブランドが続く」割合（状態依存なし）
    sds = []; analytic = []; simv = []
    for k in [200, 50, 20, 10, 5, 2, 1, 0.5, 0.3, 0.15, 0.08]:
        p = rng.beta(k, k, size=20000)  # 平均 0.5 の Beta(k,k)
        sds.append(np.sqrt(0.25 / (2 * k + 1)))
        analytic.append(np.mean(p**2 + (1 - p)**2))
        # 各世帯 10 回購買し、連続一致の割合を数える
        ch = rng.random((20000, 10)) < p[:, None]
        simv.append(np.mean(ch[:, 1:] == ch[:, :-1]))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(sds, analytic, color=C["blue"], label="理論値 E[p² + (1 − p)²]")
    ax.scatter(sds, simv, color=C["orange"], s=18, zorder=3, label="シミュレーション（各世帯 10 回購買）")
    ax.axhline(0.5, color=C["gray"], lw=0.8, ls="--")
    ax.text(0.30, 0.51, "シェアから計算した値（0.5）", color=C["gray"], fontsize=8)
    ax.scatter([0.4], [0.82], marker="*", s=90, color=C["red"], zorder=4)
    ax.annotate("第 8 章の例（p = 0.9 と 0.1 が半数ずつ）: 0.82", (0.4, 0.82), xytext=(0.17, 0.74),
                fontsize=8, arrowprops=dict(arrowstyle="-", color=C["red"], lw=0.6))
    ax.set_xlabel("世帯のあいだの好み p のばらつき（標準偏差）")
    ax.set_ylabel("前回と同じブランドを買う割合")
    ax.set_xlim(0, 0.45); ax.set_ylim(0.45, 1.0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.92))
    save(fig, "fig08_1")

def fig09_1():
    n, paths = 500, 20
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for i in range(paths):
        r, b = 1, 1; share = []
        for t in range(n):
            if rng.random() < r / (r + b): r += 1
            else: b += 1
            share.append(r / (r + b))
        ax.plot(np.arange(1, n + 1), share, color=SEQ[i % 5], lw=0.9, alpha=0.85)
    ax.set_xlabel("取り出した回数（購買の回数）"); ax.set_ylabel("壺の中の赤い玉の割合")
    ax.set_ylim(0, 1)
    save(fig, "fig09_1")

def fig09_2():
    n = 300; reps = 400
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for th, col in zip([0.5, 2, 8], [C["gray"], C["blue"], C["orange"]]):
        K = np.zeros((reps, n))
        for r in range(reps):
            k = 0
            for t in range(n):
                if rng.random() < th / (t + th): k += 1
                K[r, t] = k
        x = np.arange(1, n + 1)
        ax.plot(x, K.mean(0), color=col, ls=LS[col], label=f"θ = {th}")
        ax.fill_between(x, np.percentile(K, 10, 0), np.percentile(K, 90, 0), color=col, alpha=0.12, lw=0)
    ax.set_xlabel("購買の回数"); ax.set_ylabel("試したブランドの数")
    ax.legend(frameon=False, title="新しいブランドを試す傾向")
    ax.text(0.99, 0.02, "線は平均、帯は 10〜90% の範囲（400 回の試行）", transform=ax.transAxes, ha="right", fontsize=8, color=C["gray"])
    save(fig, "fig09_2")

def fig16_1():
    t = np.linspace(0, 25, 501)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for (p, q), col in zip([(0.03, 0.38), (0.01, 0.6), (0.15, 0.05)], [C["blue"], C["orange"], C["gray"]]):
        F = bass_F(t, p, q); f = np.gradient(F, t)
        ax[0].plot(t, f, color=col, ls=LS[col], label=f"p = {p}, q = {q}")
        ax[1].plot(t, F, color=col, ls=LS[col])
        if q > p:
            ts = np.log(q / p) / (p + q); ax[0].axvline(ts, color=col, lw=0.6, ls=(0, (1, 3)))
    ax[0].set_xlabel("発売からの時間（年）"); ax[0].set_ylabel("新たに採用する人の割合")
    ax[1].set_xlabel("発売からの時間（年）"); ax[1].set_ylabel("採用した人の割合（累積）")
    ax[0].legend(frameon=False); ax[0].set_title("採用の速さ"); ax[1].set_title("累積の普及")
    save(fig, "fig16_1")

def fig17_1():
    T = 24
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    a, b = 1.0, 3.0   # 解約確率 ~ Beta(1,3)、平均 0.25
    t = np.arange(1, T + 1)
    r = (b + t - 1) / (a + b + t - 1)
    ax.plot(t, r, color=C["blue"], marker="o", ms=3, label="顧客ごとに解約しやすさが違う（Beta(1, 3)、平均の解約率 0.25）")
    ax.plot(t, np.full(T, 0.75), color=C["gray"], ls="--", label="全員の解約率が 0.25 で同じ")
    ax.set_xlabel("契約からの期間"); ax.set_ylabel("その期の継続率")
    ax.set_ylim(0.6, 1.0); ax.legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, "fig17_1")

def fig21_2():
    # 2026-12-14 旧図 21.1（アドストック）を図 21.2 に繰り下げ
    W = 30; x = np.zeros(W); x[2:6] = 1
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.bar(np.arange(1, W + 1), x, color=C["light"], width=0.8, label="出稿")
    for lam, col in zip([0.3, 0.6, 0.9], [C["gray"], C["blue"], C["orange"]]):
        A = np.zeros(W); prev = 0
        for t in range(W):
            prev = x[t] + lam * prev; A[t] = prev
        ax.plot(np.arange(1, W + 1), A, color=col, ls=LS[col], label=f"アドストック（λ = {lam}）")
    ax.set_xlabel("週"); ax.set_ylabel("広告の効果の量")
    ax.legend(frameon=False)
    save(fig, "fig21_2")

def fig21_1(name="fig21_1"):
    # 2026-12-14 広告の反応曲線の逓減：(a) ベータ二項分布（BBD）による到達率、(b) Hill 関数
    from scipy.special import betaln, gammaln
    P1, P2 = 0.10, 0.03                      # 各回の平均接触率と、2 回の平均重複接触率（仮の値）
    l = P1 * (P1 - P2) / (P2 - P1 ** 2); m = (1 - P1) * (P1 - P2) / (P2 - P1 ** 2)
    N = np.arange(1, 31)
    def f(k, n):                              # n 回出稿したときに k 回接触する人の割合
        return np.exp(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + betaln(l + k, m + n - k) - betaln(l, m))
    reach = np.array([1 - f(0, n) for n in N])
    reach3 = np.array([1 - f(0, n) - f(1, n) - f(2, n) if n >= 3 else 0.0 for n in N])
    homo = 1 - (1 - P1) ** N
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].plot(N, homo * 100, color=C["gray"], ls=LS[C["gray"]], label="全員の接触率が同じ場合の到達率")
    ax[0].plot(N, reach * 100, color=C["blue"], ls=LS[C["blue"]], label="接触率に個人差がある場合の到達率")
    ax[0].plot(N, reach3 * 100, color=C["orange"], ls=LS[C["orange"]], label="同、3 回以上の到達率")
    ax[0].set_xlabel("出稿回数"); ax[0].set_ylabel("対象者に占める割合（%）"); ax[0].set_ylim(0, 100)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[0].set_title("(a) 到達率の頭打ち（平均接触率 10%）", loc="left", fontsize=9)
    x = np.linspace(0, 4, 401)
    for S, col in zip([0.5, 1.0, 2.0], [C["gray"], C["blue"], C["orange"]]):
        y = np.where(x > 0, 1 / (1 + (np.maximum(x, 1e-9) / 1.0) ** (-S)), 0.0)
        lab = {0.5: "S = 0.5（最初から逓減）", 1.0: "S = 1", 2.0: "S = 2（S 字）"}[S]
        ax[1].plot(x, y, color=col, ls=LS[col], label=lab)
    ax[1].axvline(1.0, color=C["light"], lw=0.8); ax[1].text(1.05, 0.93, "K（効果が半分になる量）", fontsize=7.5, color=C["gray"])
    ax[1].set_xlabel("広告の量（K を 1 とした相対値）"); ax[1].set_ylabel("効果（最大を 1 とする）"); ax[1].set_ylim(0, 1)
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    ax[1].set_title("(b) Hill 関数の形", loc="left", fontsize=9)
    print("fig21 resp l, m", round(l, 3), round(m, 3), "reach N=1,5,10,20,30", [round(reach[i] * 100, 1) for i in [0, 4, 9, 19, 29]],
          "3+", [round(reach3[i] * 100, 1) for i in [4, 9, 19, 29]], "homo", [round(homo[i] * 100, 1) for i in [4, 9, 19, 29]])
    save(fig, name)

def ring_lattice(N, k):
    nb = [set() for _ in range(N)]
    for i in range(N):
        for j in range(1, k // 2 + 1):
            nb[i].add((i + j) % N); nb[(i + j) % N].add(i)
    return nb

def rewire(nb, p):
    N = len(nb); edges = [(i, j) for i in range(N) for j in nb[i] if i < j]
    new = [set() for _ in range(N)]
    for i, j in edges:
        if rng.random() < p:
            j = rng.integers(N)
            while j == i or j in new[i]: j = rng.integers(N)
        new[i].add(j); new[j].add(i)
    return new

def diffuse(nb, beta, seeds=5, T=60):
    N = len(nb); ad = np.zeros(N, bool); ad[rng.choice(N, seeds, replace=False)] = True
    out = [ad.mean()]
    for _ in range(T):
        cnt = np.array([sum(ad[j] for j in nb[i]) for i in range(N)])
        prob = 1 - (1 - beta) ** cnt
        ad = ad | (rng.random(N) < prob)
        out.append(ad.mean())
    return np.array(out)

def complex_diffuse(nb, q=0.5, T=150):
    # 複雑な伝染：採用した知人が 2 人以上いる人が、1 期ごとに確率 q で採用する（毎期引き直す）
    N = len(nb); ad = np.zeros(N, bool)
    s = rng.integers(N); ad[s] = True; ad[list(nb[s])] = True    # 1 人とその知人を最初の採用者にする
    out = [ad.mean()]
    for _ in range(T):
        cnt = np.array([sum(ad[j] for j in nb[i]) for i in range(N)])
        ad = ad | ((cnt >= 2) & (rng.random(N) < q))
        out.append(ad.mean())
    return np.array(out)

def fig23_1():
    # 左：単純な伝染のシミュレーション（採用した知人 1 人につき 1 期ごとに確率 beta）。
    # 右：Centola (2010, Science 329, 1194-1197) の実験の結果（本文に記載の数値のみ使用）。2026-12-15 に右を差し替え
    global rng
    saved = rng; rng = np.random.default_rng(2026112312)   # ほかの図の乱数の並びを変えないよう、この図だけの乱数を使う
    N, k, beta, reps, T = 600, 6, 0.08, 15, 150
    nets = {"まとまりの強いつながり（近所どうしだけ）": 0.0,
            "まとまり＋少数の遠いつながり（p = 0.05）": 0.05,
            "ランダムなつながり": 1.0}
    fig = plt.figure(figsize=(8.6, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.2, 1, 1], wspace=0.55)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1]); a2 = fig.add_subplot(gs[2])
    for (lab, p), col in zip(nets.items(), [C["gray"], C["blue"], C["orange"]]):
        runs = np.array([diffuse(rewire(ring_lattice(N, k), p), beta, T=T) for _ in range(reps)])
        a0.plot(runs.mean(0), color=col, ls=LS[col], label=lab)
        a0.fill_between(np.arange(runs.shape[1]), runs.min(0), runs.max(0), color=col, alpha=0.12, lw=0)
        print(lab, "t=20", runs.mean(0)[20].round(3), "最後", runs.mean(0)[-1].round(3))
    a0.set_title("(a) 知人 1 人からでも伝わる場合（シミュレーション）", fontsize=9, loc="left")
    a0.set_xlabel("時間"); a0.set_ylabel("採用した人の割合"); a0.set_ylim(0, 1.02)
    a0.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, fontsize=7, loc="lower right", handlelength=2.2, labelspacing=0.35)
    note(a0, 0.0, -0.24, f"(a) {N} 人、1 人あたり {k} 人とつながる。帯は {reps} 回の試行の範囲", transform=a0.transAxes, fontsize=7, color=C["gray"])
    labs = ["まとまり\nの強い", "ランダム"]; cols = [C["gray"], C["orange"]]
    reach = [53.77, 38.26]                       # 平均到達率（%）
    rate = [0.2820, 0.0643]                      # 平均の広がる速さ（×10^-3 人/秒）
    for a, v, fmt, ttl, yl in [(a1, reach, "{:.0f}%", "(b) 登録が広がった割合", "参加者に占める割合（%）"),
                                (a2, [r / rate[1] for r in rate], "{:.1f} 倍", "(c) 広がる速さ", "ランダムを 1 とした比")]:
        bars = a.bar([0, 1], v, color=cols, width=0.6, edgecolor="none")
        bars[1].set_hatch("///"); bars[1].set_facecolor("white"); bars[1].set_edgecolor(C["orange"])
        for x, y in zip([0, 1], v): a.text(x, y * 1.02, fmt.format(y), ha="center", va="bottom", fontsize=8.5)
        a.set_xticks([0, 1]); a.set_xticklabels(labs, fontsize=8); a.set_ylabel(yl, fontsize=8)
        a.set_ylim(0, max(v) * 1.25); a.set_title(ttl, fontsize=9, loc="left"); a.set_xlim(-0.6, 1.6); a.set_axisbelow(True); a.grid(axis="x", visible=False)
    note(a1, 0.0, -0.24, "(b)(c) Centola (2010) の実験、6 回の試行の平均", transform=a1.transAxes, fontsize=7, color=C["gray"])
    fig.subplots_adjust(left=0.07, right=0.985, top=0.9, bottom=0.2)
    rng = saved
    save(fig, "fig23_2")

def fig26_1():
    n = 104
    season = np.sin(np.arange(n) * 2 * np.pi / 52) + rng.normal(0, 0.3, n)
    ad = 50 + 30 * season + rng.normal(0, 8, n)           # 売れる時期に多く出稿
    true_b = 0.2
    sales = 200 + 40 * season + true_b * ad + rng.normal(0, 6, n)
    b_naive = np.polyfit(ad, sales, 1)
    X = np.column_stack([np.ones(n), ad, season]); b_adj = np.linalg.lstsq(X, sales, rcond=None)[0]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    sc = ax.scatter(ad, sales, c=season, cmap="cividis", s=16)   # 明るさが一方向に変わる色の並び（モノクロでも順序がわかる）
    xs = np.linspace(ad.min(), ad.max(), 50)
    ax.plot(xs, np.polyval(b_naive, xs), color="black", label=f"広告と売上の単純な関係（傾き {b_naive[0]:.2f}）")
    ax.plot(xs, sales.mean() + true_b * (xs - ad.mean()), color=C["green"], ls="--", label=f"広告の本当の効果（傾き {true_b:.2f}）")
    ax.set_xlabel("週の広告出稿量"); ax.set_ylabel("週の売上")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("季節の強さ（交絡因子）")
    print("naive slope", b_naive[0], "adjusted", b_adj[1])
    save(fig, "fig26_1")

def fig22_2():
    # 欠品の後のシェアの回復。好みが決まっている世帯と、買うたびに強化が起きる世帯（ポリアの壺）の比較
    # 2 つの集団は、欠品が起きるまでは同じ購買の系列の分布にしたがう（9.3 節）。ブランド A の平均シェアは 30%
    rng = np.random.default_rng(2026111821)   # ほかの図の乱数の並びを変えないよう、この図だけの乱数を使う
    N, T, t0, L = 20000, 60, 20, 8          # 世帯の数、購買の回数、欠品が始まるまでの回数、欠品が続く回数
    aA, aB = 0.6, 1.4                        # 壺の初期の内容（ブランド A とその他）。合計 S = 2
    out = t0 + np.arange(L)                  # 欠品の期間（ブランド A は買えない）
    p = rng.beta(aA, aB, size=N)             # 好みの世帯：ブランド A を選ぶ確率は世帯ごとに一定
    pref = rng.random((N, T)) < p[:, None]; pref[:, out] = False
    nA = np.full(N, aA); nB = np.full(N, aB); urn = np.zeros((N, T), bool)
    for t in range(T):
        buy = (rng.random(N) < nA / (nA + nB)) if t not in out else np.zeros(N, bool)
        urn[:, t] = buy; nA += buy; nB += ~buy
    x = np.arange(1, T + 1)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.axvspan(t0 + 0.5, t0 + L + 0.5, color=C["red"], alpha=0.12, lw=0)
    ax.text(t0 + L / 2 + 0.5, 37, "欠品", ha="center", fontsize=9, color=C["red"])
    ax.plot(x, pref.mean(0) * 100, color=C["blue"], label="好みが決まっている世帯")
    ax.plot(x, urn.mean(0) * 100, color=C["orange"], label="買うたびに強化が起きる世帯")
    theory = aA / (aA + aB) * (aA + aB + t0) / (aA + aB + t0 + L) * 100
    ax.axhline(theory, xmin=(t0 + L) / T, color=C["orange"], lw=0.8, ls="--")
    ax.text(T, theory - 2.6, f"理論値 {theory:.1f}%", ha="right", fontsize=8, color=C["orange"])
    ax.set_xlabel("購買の回数"); ax.set_ylabel("ブランド A のシェア（%）"); ax.set_ylim(0, 40); ax.set_xlim(1, T)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.text(0.99, 0.02, f"シミュレーション（各 {N:,} 世帯）", transform=ax.transAxes, ha="right", fontsize=8, color=C["gray"])
    a = slice(t0 + L, T)
    print("fig22.2 before pref/urn", pref[:, :t0].mean(), urn[:, :t0].mean(), "after", pref[:, a].mean(), urn[:, a].mean(), "theory", theory)
    save(fig, "fig22_2")

ALL = {"2.3": fig02_2, "4.2": fig04_1, "6.1": fig06_1, "8.1": fig08_1, "9.1": fig09_1,
       "9.2": fig09_2, "16.1": fig16_1, "17.1": fig17_1, "21.1": fig21_1, "21.2": fig21_2, "22.2": fig22_2, "23.2": fig23_1, "26.1": fig26_1}

if __name__ == "__main__":
    keys = sys.argv[1:] or list(ALL)
    for k in keys: ALL[k]()
