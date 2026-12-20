"""内閣府「消費動向調査」の主要耐久消費財の普及率による図（図 16.2、図 16.4）

データ: data/cao_durables.csv
  出典: 内閣府「消費動向調査」長期時系列表「主要耐久消費財の普及率の推移（二人以上の世帯）」
        （e-Stat、令和 8（2026）年 3 月調査、statInfId=000040443741）
  列: year, month, washlet（温水洗浄便座）, dishwasher（食器洗い機、図には使わない）, aircon（ルームエアコン）。単位は %。
  各年 3 月末の値（1976 年度までは 2 月末）。
"""
import os, csv
import numpy as np
from scipy.optimize import least_squares
from figstyle import plt, C, DATADIR, save


def series(key):
    rows = list(csv.DictReader(open(os.path.join(DATADIR, "cao_durables.csv"), encoding="utf8")))
    x = [(int(r["year"]), float(r[key])) for r in rows if r[key] != ""]
    return np.array([a for a, _ in x]), np.array([b for _, b in x])


def bass_F(t, p, q, m, t0):
    """Bass モデルの累積の普及率（%）。t0 は普及の始まりの年。"""
    s = np.clip(t - t0, 0, None)
    e = np.exp(-(p + q) * s)
    return m * (1 - e) / (1 + (q / p) * e)


def fit_bass(y, v, t0, m_upper=100.0):
    """最小二乗で p, q, m を推定する。初期値を格子で変え、もっとも誤差の小さいものを返す。"""
    best = None
    for p0 in (0.002, 0.01, 0.03):
        for q0 in (0.05, 0.15, 0.3):
            for m0 in (min(m_upper * 0.99, v.max() * 1.02), min(m_upper * 0.995, v.max() * 1.3)):
                r = least_squares(lambda th: bass_F(y, th[0], th[1], th[2], t0) - v,
                                  [p0, q0, m0], bounds=([1e-5, 0, v.max() * 0.9], [0.5, 2, m_upper]))
                if best is None or r.cost < best.cost:
                    best = r
    p, q, m = best.x
    return p, q, m, float(np.sqrt(2 * best.cost / len(v)))


WASHLET_T0 = 1980   # TOTO「ウォシュレット」の発売（1980 年 6 月）を普及の始まりとする
AIRCON_T0 = 1960    # 調査の最初の値（1961 年 2 月、0.4%）の直前


def fig16_2():
    """温水洗浄便座の普及率と Bass モデルの当てはめ"""
    y, v = series("washlet")
    p, q, m, rmse = fit_bass(y, v, WASHLET_T0)
    print("fig16.2 washlet: p=%.4f q=%.3f m=%.1f rmse=%.2f n=%d (%d-%d)" % (p, q, m, rmse, len(v), y[0], y[-1]))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    tt = np.linspace(WASHLET_T0, 2026, 400)
    ax.plot(tt, bass_F(tt, p, q, m, WASHLET_T0), color=C["blue"], lw=1.6, label="Bass モデルの当てはめ")
    ax.plot(y, v, "o", ms=4, color=C["blue"], mfc="white", label="普及率（内閣府「消費動向調査」）")
    ax.axhline(m, color=C["gray"], lw=0.8, ls=":")
    ax.text(1981, m + 2, "推定された市場の大きさ %.0f%%" % m, color=C["gray"], fontsize=9)
    ax.set_xlim(1979, 2027); ax.set_ylim(0, 100)
    ax.set_xlabel("年（各年 3 月末）"); ax.set_ylabel("温水洗浄便座の世帯普及率（%）")
    ax.legend(loc="center right", frameon=False)
    save(fig, "fig16_2")


def fig16_4():
    """ルームエアコン：当てはめに使う期間を変えたときの市場の大きさの推定"""
    y, v = series("aircon")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for cut, col in ((1980, C["orange"]), (1990, C["green"]), (2000, C["blue"])):
        k = y <= cut
        p, q, m, rmse = fit_bass(y[k], v[k], AIRCON_T0)
        print("fig16.4 aircon to %d: level=%.1f p=%.4f q=%.3f m=%.1f rmse=%.2f" % (cut, v[k][-1], p, q, m, rmse))
        t1 = np.linspace(AIRCON_T0, cut, 200); t2 = np.linspace(cut, 2026, 200)
        lab = "%d 年までで推定（市場の大きさ %s）" % (cut, "100% 以上" if m >= 99.9 else "%.0f%%" % m)
        ax.plot(t1, bass_F(t1, p, q, m, AIRCON_T0), color=col, lw=1.5, label=lab)
        ax.plot(t2, bass_F(t2, p, q, m, AIRCON_T0), color=col, lw=1.3, ls="--")
        ax.plot([cut], [bass_F(np.array([cut]), p, q, m, AIRCON_T0)[0]], "|", color=col, ms=10, mew=1.5)
        # モノクロでも区別できるように、破線の右端に推定に使った期間を書く
        ax.text(2026.5, min(m, 100), "%d 年まで" % cut, color=col, fontsize=8.5, va="center", ha="left")
    ax.plot(y, v, "o", ms=3.5, color="#555555", mfc="white", label="普及率（内閣府「消費動向調査」）")
    ax.set_xlim(1959, 2034); ax.set_ylim(0, 105)
    ax.set_xticks([1960, 1970, 1980, 1990, 2000, 2010, 2020])
    ax.set_xlabel("年"); ax.set_ylabel("ルームエアコンの世帯普及率（%）")
    ax.legend(loc="lower right", frameon=False)
    save(fig, "fig16_4")


if __name__ == "__main__":
    fig16_2()
    fig16_4()
