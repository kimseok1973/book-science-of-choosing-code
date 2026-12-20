"""マーガリン（カップ）のブランド選択データを作る（図 12.2、13.1、27.5 用）。
購買機会ごとに、選んだブランド、上位 5 ブランドの価格、前回選んだブランドを並べる。
価格は 1 個あたりの支払額。選んだブランドは実際の支払単価、選ばなかったブランドは同じ店・同じ週の平均単価
（なければ同じ週の全店の中央値、それもなければそのブランドの全期間の中央値）。
使い方: python choice_data.py  → data/margarine_choice.csv"""
import os, numpy as np, pandas as pd
import dunnhumby_figures as D

NB = 5
tx, occ, labels = D.load("margarine")
brands = [f"ブランド {chr(65 + i)}" for i in range(NB)]
inv = {v: k for k, v in labels.items()}; mans = [inv[b] for b in brands]
t = tx[tx.MANUFACTURER.isin(mans)].copy(); t["unit"] = t.SALES_VALUE / t.QUANTITY
t["b"] = t.MANUFACTURER.map({m: i for i, m in enumerate(mans)})
sw = t.groupby(["STORE_ID", "WEEK_NO", "b"]).unit.mean()
w = t.groupby(["WEEK_NO", "b"]).unit.median()
a = t.groupby("b").unit.median()
paid = t.groupby(["BASKET_ID", "b"]).apply(lambda d: d.SALES_VALUE.sum() / d.QUANTITY.sum())
o = occ[occ.brand.isin(brands)].copy(); o["y"] = o.brand.map({b: i for i, b in enumerate(brands)})
o = o.sort_values(["household_key", "DAY", "BASKET_ID"])
o["lag"] = o.groupby("household_key").y.shift(1)
o = o[o.lag.notna()].copy(); o["lag"] = o.lag.astype(int)
o = o[o.groupby("household_key").y.transform("size") >= 2]          # 前回のある購買機会が 2 回以上の世帯
P = np.empty((len(o), NB))
for j in range(NB):
    v = pd.Series([sw.get((s, wk, j), np.nan) for s, wk in zip(o.STORE_ID, o.WEEK_NO)], index=o.index)
    v = v.fillna(pd.Series([w.get((wk, j), np.nan) for wk in o.WEEK_NO], index=o.index)).fillna(a[j])
    P[:, j] = v.values
P[np.arange(len(o)), o.y.values] = [paid[(bk, y)] for bk, y in zip(o.BASKET_ID, o.y)]
out = pd.DataFrame({"hh": o.household_key.values, "day": o.DAY.values, "week": o.WEEK_NO.values, "y": o.y.values, "lag": o.lag.values})
for j in range(NB): out[f"p{j}"] = P[:, j]
out.to_csv(os.path.join(D.DATADIR, "margarine_choice.csv"), index=False)
print("occasions", len(out), "households", out.hh.nunique(), "share", np.bincount(out.y, minlength=NB) / len(out))
print("mean price", P.mean(0).round(2), "same as lag", (out.y == out.lag).mean().round(3))
