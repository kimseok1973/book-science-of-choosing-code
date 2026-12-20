"""世帯 × ブランドの購買回数の表を作る（付録 B の B.2、付録 C、第 27 章の入力）。
先に cj8451/extract_cj8451.R の cats と visits で CSV を作り、source cj8451/env_cj8451.sh を読み込んでおく。
使い方: code/ で  python3 make_count_tables.py [カテゴリー ...]      既定は beer margarine
出力（DATA_DIR）:
  <カテゴリー>_hh_brand.csv   列は household, A, B, ..., other。付録 C の nbd_dirichlet_turing.jl の入力。
      期間は DJ_WEEKS（84.51° 版は 1〜52 週）。世帯は、その期間に来店記録のある世帯（買わなかった世帯も 0 回として残す）。
      購買は、ブランド（メーカー）ごとの購買機会。1 回の買い物（BASKET_ID）で 2 ブランド買えば、両方に 1 回ずつ。
      ブランドは、購買機会が 50 回以上のものを、ブランド A, B, ... の順に上位 10 まで。残りは other にまとめる。
      （dunnhumby_figures.dj_compute と同じ手順）
  turing_beer_brandA.csv      beer のとき。列は household_key, x, n。第 27 章の turing_diagnostics.jl の入力。
      ビールを 1 回以上買った世帯だけ。n はビールの購買機会（1 回の買い物につき、金額が最大のブランドを 1 つ選ぶ）、
      x はそのうちブランド A を選んだ回数。期間は全期間（2017 年の 365 日）。
注意: 1 回の買い物で金額が同じブランドが並んだとき（ビールでは 77 回）は、dunnhumby_figures.load の並べ替えで決まる。
      並べ替えの結果は numpy と pandas の版で変わることがあり、そのときは x が数回分、ずれる。
"""
import os, sys
import numpy as np, pandas as pd
import dunnhumby_figures as d

def count_table(key):
    tx, occ, labels = d.load(key)
    w0, w1 = d.DJ_WEEKS
    v = d.visits(); v = v.assign(w=(v.DAY - 1 + d.WSHIFT) // 7 + 1)
    hh = np.sort(v[(v.w >= w0) & (v.w <= w1)].household_key.unique())
    t = tx[(tx.WEEK_NO >= w0) & (tx.WEEK_NO <= w1)]
    bo = t.drop_duplicates(["household_key", "BASKET_ID", "MANUFACTURER"])[["household_key", "BASKET_ID", "MANUFACTURER", "WEEK_NO"]]
    bo = bo.assign(brand=bo.MANUFACTURER.map(labels).fillna("その他"))
    nb = bo.brand.value_counts()
    top = [l for l in sorted(set(labels.values())) if nb.get(l, 0) >= 50][:10]
    br = bo.brand.where(bo.brand.isin(top), "その他"); cols = top + ["その他"]
    X = pd.crosstab(bo.household_key, br).reindex(index=hh, columns=cols, fill_value=0).astype(int)
    X.index.name = "household"
    X.columns = [c.replace("ブランド ", "") if c != "その他" else "other" for c in cols]
    return X, occ

if __name__ == "__main__":
    for key in (sys.argv[1:] or ["beer", "margarine"]):
        X, occ = count_table(key)
        X.to_csv(os.path.join(d.DATADIR, f"{key}_hh_brand.csv"), lineterminator="\n")
        print(key, "世帯", len(X), "ブランド", list(X.columns))
        if key == "beer":
            n = occ.groupby("household_key").size()
            x = occ[occ.brand == "ブランド A"].groupby("household_key").size().reindex(n.index, fill_value=0)
            y = pd.DataFrame({"household_key": n.index, "x": x.values, "n": n.values})
            y.to_csv(os.path.join(d.DATADIR, "turing_beer_brandA.csv"), index=False, lineterminator="\n")
            print("turing_beer_brandA.csv 世帯", len(y), "n 合計", int(y.n.sum()), "x 合計", int(y.x.sum()))