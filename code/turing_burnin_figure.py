"""図 27.1：バーンイン（turing_burnin.jl の出力から作る）。
ばらばらの出発点から始めた 4 本の連鎖（ランダムウォークの MH）が、同じ範囲に集まっていく様子。灰色の範囲が、除くべき始めの部分。"""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from figstyle import C, save, DATADIR, note
D = os.path.join(DATADIR, "turing")
import pandas as _pd
HH = len(_pd.read_csv(os.path.join(DATADIR, "turing_beer_brandA.csv")))   # 世帯の数（注記用）
STY = [dict(color="#1F3F60", ls="-"), dict(color="#5B87B5", ls="--"), dict(color="#8C8C8C", ls="-."), dict(color="#000000", ls=":")]
BURN = 1000

def main():
    df = pd.read_csv(os.path.join(D, "chains_hier_rwmh.csv")); js = json.load(open(os.path.join(D, "turing_burnin.json"), encoding="utf-8"))
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.4))
    for a, par, lab, log in [(ax[0], "μ", "(a) μ（ブランド A を選ぶ確率の平均）", False), (ax[1], "κ", "(b) κ（世帯のあいだの違いの小ささ、対数目盛）", True)]:
        d = df[df.param == par]
        a.axvspan(0, BURN, color="#E3E3E3", lw=0)
        for c, s in zip(sorted(d.chain.unique()), STY):
            dc = d[d.chain == c]; a.plot(dc.draw.values, dc.value.values, lw=0.9, label=f"連鎖 {c}", **s)
        if log: a.set_yscale("log")
        a.set_title(lab, fontsize=9.5); a.set_xlabel("サンプルの番号"); a.set_xlim(0, 4000)
        a.text(BURN / 2, 0.04, "バーンイン\n（除く）", transform=a.get_xaxis_transform(), ha="center", va="bottom", fontsize=8)
        a.text(0.98, 0.96, f"すべて使うと R̂ = {js['all'][par]['rhat']:.2f}\n始めの {BURN} 個を除くと R̂ = {js['after1000'][par]['rhat']:.2f}",
               transform=a.transAxes, ha="right", va="top", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.85))
    ax[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="center right")
    note(fig, 0.99, -0.04, f"{os.environ.get('DATA_LABEL', 'dunnhumby')} のビール、{HH:,} 世帯。世帯ごとに違うモデルを、ランダムウォークのメトロポリス・ヘイスティングス法で推定。4 本の連鎖、各 4,000 個のサンプル。",
             ha="right", fontsize=7, color=C["gray"])
    fig.tight_layout(); save(fig, "fig27_1")
if __name__ == "__main__": main()
