"""図 27.2：MCMC の連鎖の様子（turing_diagnostics.jl の出力から作る）。
上段はトレースプロット、下段はランクプロット。左はうまくいった NUTS、右はうまくいかなかった MH（事前分布からの提案、ばらばらの出発点）。
4 本の連鎖は線の種類と濃さで区別する（モノクロでも読める）。"""
import os, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from figstyle import C, save, DATADIR, note

D = os.path.join(DATADIR, "turing")
import pandas as _pd
HH = len(_pd.read_csv(os.path.join(DATADIR, "turing_beer_brandA.csv")))   # 世帯の数（注記用）
STY = [dict(color="#1F3F60", ls="-"), dict(color="#5B87B5", ls="--"), dict(color="#8C8C8C", ls="-."), dict(color="#000000", ls=":")]

def panel(df, param, ax_tr, ax_rk, title, diag):
    d = df[df.param == param]
    chains = sorted(d.chain.unique())
    v = d.value.values; r = rankdata(v); d = d.assign(rank=r)
    nb = 20; edges = np.linspace(0.5, len(v) + 0.5, nb + 1)
    for c, s in zip(chains, STY):
        dc = d[d.chain == c]
        ax_tr.plot(dc.draw.values, dc.value.values, lw=0.6, label=f"連鎖 {c}", **s)
        h, _ = np.histogram(dc["rank"].values, bins=edges)
        ax_rk.step(np.arange(nb), h, where="mid", lw=1.2, **s)
    ax_rk.axhline(len(v) / len(chains) / nb, color=C["orange"], lw=0.8)
    ax_tr.set_title(title, fontsize=9.5)
    ax_tr.set_xlabel("サンプルの番号"); ax_tr.set_ylabel("μ の値")
    ax_rk.set_xlabel("全連鎖を通した順位（20 区分、左ほど小さい値）"); ax_rk.set_ylabel("サンプルの数")
    ax_rk.set_xticks([])
    ax_tr.text(0.02, 0.97, f"R̂ = {diag['rhat']:.2f}、ESS（bulk）= {diag['ess_bulk']:.0f}", transform=ax_tr.transAxes,
               va="top", fontsize=8.5, bbox=dict(fc="white", ec="none", alpha=0.8))

def main():
    js = json.load(open(os.path.join(D, "turing_diagnostics.json"), encoding="utf-8"))
    nuts = pd.read_csv(os.path.join(D, "chains_hier_nuts.csv")); mh = pd.read_csv(os.path.join(D, "chains_hier_mh.csv"))
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 5.8))
    panel(nuts, "μ", ax[0, 0], ax[1, 0], "(a) NUTS：うまくいった計算", js["hier_nuts"]["μ"])
    panel(mh, "μ", ax[0, 1], ax[1, 1], "(b) 提案の効率が悪い MH：うまくいかなかった計算", js["hier_mh"]["μ"])
    lo = min(ax[0, 0].get_ylim()[0], ax[0, 1].get_ylim()[0]); hi = max(ax[0, 0].get_ylim()[1], ax[0, 1].get_ylim()[1])
    for a in ax[0]: a.set_ylim(lo, hi)
    ax[0, 0].legend(frameon=False, fontsize=7.5, ncol=4, loc="lower left")
    note(fig, 0.99, -0.02, f"{os.environ.get('DATA_LABEL', 'dunnhumby')} のビール、{HH:,} 世帯。世帯ごとに違うモデル（ベータ二項）を Turing で推定。4 本の連鎖、各 1,000 個のサンプル。"
             "下段の横線は、連鎖がよく混ざっているときの高さ。", ha="right", fontsize=7, color=C["gray"])
    fig.tight_layout()
    save(fig, "fig27_2")

if __name__ == "__main__":
    main()
