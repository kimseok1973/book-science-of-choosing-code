"""付録 D の照合：下限を下回るブランドほど配荷率が低いか（84.51°、DJ の 5 カテゴリー、52 週）。2026-12-18"""
import sys, numpy as np, pandas as pd
from scipy.special import digamma
import dunnhumby_figures as d
out=[]
for nm,key in d.DJ_CATS:
    tx,occ,labels=d.load(key); r=d.dj_compute(tx,occ,labels,nsim=2)
    S=r["S"]; w0,w1=d.DJ_WEEKS
    t=tx[(tx.WEEK_NO>=w0)&(tx.WEEK_NO<=w1)]
    n=t.drop_duplicates(["household_key","BASKET_ID","MANUFACTURER"]).groupby("household_key").size().values.astype(float)
    floor=n.mean()/(S*np.mean(digamma(n+S)-digamma(S)))
    st=occ.groupby("STORE_ID").size(); st=st[st>=20]; o=occ[occ.STORE_ID.isin(st.index)]; tot=st.sum()
    inv={v:k for k,v in labels.items()}
    for b,sh,f,ft in zip(r["top"],r["share"],r["obs"][1],r["thb"][1]):
        m=inv[b]; dist=st[o[o.MANUFACTURER==m].STORE_ID.unique()].sum()/tot
        out.append((nm,b,sh,f,ft,floor,dist))
df=pd.DataFrame(out,columns=["cat","brand","share","freq","freq_th","floor","dist"])
df["below"]=df.freq<df.floor
print(df.round(3).to_string())
df.to_csv(d.DATADIR+"/floor_vs_dist.csv",index=False)
for c,g in df.groupby("cat"):
    print(c,"below",g.below.sum(),"/",len(g),"dist below",g[g.below].dist.median().round(3) if g.below.any() else None,"dist above",g[~g.below].dist.median().round(3))
print("ALL below",df.below.sum(),"/",len(df),"median dist below",df[df.below].dist.median().round(3),"above",df[~df.below].dist.median().round(3))
small=df[df.share<0.1]; print("share<10%: below",small.below.sum(),"/",len(small),"median dist below",small[small.below].dist.median().round(3),"above",small[~small.below].dist.median().round(3))
from scipy.stats import spearmanr; print("spearman dist vs freq/floor",spearmanr(df.dist,df.freq/df.floor))
print("spearman within share<10%",spearmanr(small.dist,small.freq/small.floor))
