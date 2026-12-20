"""値引きで初めて買った世帯と、定価で初めて買った世帯のその後（第 20 章、値引きの多い 3 カテゴリー）。
値引きの定義は dunnhumby_figures.deal_repeat と同じ（その商品の通常の棚価格より 10% 以上安い購買）。
(a) 単純な比較、(b) 同じブランドの中で比べた差（ブランドごとの差を件数で重み付け平均。世帯の再標本化で 95% 区間）、
(c) その後の購買のうち値引きで買った割合。図は figures/fig20_2.png（図 20.2）。"""
import os, numpy as np, pandas as pd
import dunnhumby_figures as d
from figstyle import plt, C, FIGDIR, note

LEFT = int(os.environ.get("PR_LEFT", "26")); LAST = int(os.environ.get("PR_LAST", "76")); FOLLOW = int(os.environ.get("PR_FOLLOW", "26"))   # 84.51°（52 週）は 13, 39, 13
CATS = [("frzveg", "冷凍野菜"), ("cheese", "チーズ"), ("softdrinks", "清涼飲料")]

def table(name):
    tx, occ, _ = d.load(name)
    t = tx.copy(); t["unit"] = t.SALES_VALUE / t.QUANTITY
    t["shelf"] = ((t.SALES_VALUE - t.RETAIL_DISC) / t.QUANTITY).round(2)
    regular = t.groupby("PRODUCT_ID").shelf.agg(lambda s: s.mode().iloc[0])
    t["deal"] = t.unit <= 0.9 * t.PRODUCT_ID.map(regular)
    o = occ.copy(); o["deal"] = o.BASKET_ID.map(t.groupby("BASKET_ID").deal.max()).fillna(False)
    res = []
    for (h, m), dd in o.groupby(["household_key", "MANUFACTURER"]):
        first = dd.iloc[0]
        if first.WEEK_NO <= LEFT or first.WEEK_NO > LAST: continue
        later = dd[(dd.DAY > first.DAY) & (dd.DAY <= first.DAY + 7 * FOLLOW)]
        res.append((h, m, bool(first.deal), len(later) > 0, later.deal.sum(), len(later)))
    return pd.DataFrame(res, columns=["hh", "m", "deal", "rep", "later_deal", "later_n"]), o.deal.mean()

def within(r):
    num = den = 0.0
    for m, g in r.groupby("m"):
        if g.deal.nunique() < 2: continue
        n = len(g); num += n * (g[g.deal].rep.mean() - g[~g.deal].rep.mean()); den += n
    return num / den

def boot(r, B=300, seed=2026111919):
    rng = np.random.default_rng(seed); hh = r.hh.unique(); idx = {h: r.index[r.hh == h].values for h in hh}; out = []
    for _ in range(B):
        s = rng.choice(hh, len(hh)); out.append(within(r.loc[np.concatenate([idx[h] for h in s])]))
    return np.percentile(out, [2.5, 97.5])

def main():
    res = []
    for key, nm in CATS:
        r, ds = table(key)
        a = r.groupby("deal").rep.agg(["mean", "count"]); a["se"] = np.sqrt(a["mean"] * (1 - a["mean"]) / a["count"])
        w = within(r); lo, hi = boot(r)
        ld = r[r.later_n > 0].groupby("deal").apply(lambda g: g.later_deal.sum() / g.later_n.sum())
        print(nm, "deal share of occasions %.2f" % ds); print(a.round(3).to_string())
        print("  within-brand diff %.3f [%.3f, %.3f]" % (w, lo, hi), " later deal share", ld.round(3).to_dict(), "brands", r.m.nunique())
        res.append((nm, a, w, lo, hi, ld))
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 3.5))
    x = np.arange(len(res))
    for i, (nm, a, w, lo, hi, ld) in enumerate(res):
        for dflag, dx, sty in [(False, -0.18, dict(color=C["blue"])), (True, 0.18, dict(color="white", edgecolor=C["orange"], hatch="///"))]:
            v, se = a.loc[dflag, "mean"] * 100, a.loc[dflag, "se"] * 100
            ax[0].bar(i + dx, v, 0.34, yerr=1.96 * se, capsize=3, **sty, label=(["定価で初めて買った", "値引きで初めて買った"][dflag] if i == 0 else None))
            ax[0].text(i + dx, v + 1.96 * se + 1.5, f"{v:.0f}", ha="center", fontsize=7.5)
            v2 = ld[dflag] * 100
            ax[2].bar(i + dx, v2, 0.34, **sty)
            ax[2].text(i + dx, v2 + 1.5, f"{v2:.0f}", ha="center", fontsize=7.5)
        ax[1].errorbar([i], [w * 100], yerr=[[w * 100 - lo * 100], [hi * 100 - w * 100]], fmt="o", color=C["blue"], capsize=5, ms=6)
        ax[1].text(i + 0.1, w * 100, f"{w * 100:+.1f}", va="center", fontsize=8)
    for k in range(3): ax[k].set_xticks(x); ax[k].set_xticklabels([r_[0] for r_ in res])
    ax[0].set_ylim(0, 70); ax[0].set_ylabel(f"{FOLLOW} 週以内に同じブランドを再購買した割合（%）", fontsize=8.5)
    ax[0].set_title("(a) 単純に比べた再購買率", fontsize=9.5); ax[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    ax[1].axhline(0, color="black", lw=0.6); ax[1].set_xlim(-0.6, 2.6); ax[1].set_ylim(-12, 12)
    ax[1].set_ylabel("値引き − 定価（ポイント）", fontsize=8.5); ax[1].set_title("(b) 同じブランドの中で比べた差", fontsize=9.5)
    ax[2].set_ylim(0, 100); ax[2].set_ylabel("その後の購買のうち値引きの割合（%）", fontsize=8.5)
    ax[2].set_title("(c) その後も値引きで買っているか", fontsize=9.5)
    note(fig, 0.99, -0.04, f"{d.SRC}。値引きは通常の棚価格より 10% 以上安い購買。観測の最初の {LEFT} 週と最後の {FOLLOW} 週に初めて買った世帯とブランドの組は除外。"
             "(a) の誤差棒と (b) の区間は 95%（(b) は世帯の再標本化）。", ha="right", fontsize=7, color=C["gray"])
    fig.tight_layout()
    p = os.path.join(FIGDIR, "fig20_2.png"); fig.savefig(p); plt.close(fig); print("saved", p)

if __name__ == "__main__":
    main()
