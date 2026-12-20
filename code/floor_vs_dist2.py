"""付録 D の照合（2）：購入者から見た入手しやすさ＝そのブランドの購入者のカテゴリー購買機会のうち、そのブランドを売った店舗で起きた割合。下限は第 11 章の表の値。2026-12-18"""
import numpy as np, pandas as pd
import dunnhumby_figures as d
FLOOR={"マーガリン":2.10,"ビール":2.52,"オレンジジュース":3.01,"ミネラルウォーター":2.19,"炭酸飲料 2 L":2.32}
df=pd.read_csv(d.DATADIR+"/floor_vs_dist.csv"); rows=[]
for nm,key in d.DJ_CATS:
    tx,occ,labels=d.load(key); inv={v:k for k,v in labels.items()}
    w0,w1=d.DJ_WEEKS; o=occ[(occ.WEEK_NO>=w0)&(occ.WEEK_NO<=w1)]
    t=tx[(tx.WEEK_NO>=w0)&(tx.WEEK_NO<=w1)]
    for _,r in df[df.cat==nm].iterrows():
        m=inv[r.brand]; stores=set(t[t.MANUFACTURER==m].STORE_ID.unique())
        buyers=t[t.MANUFACTURER==m].household_key.unique()
        ob=o[o.household_key.isin(buyers)]
        rows.append(ob.STORE_ID.isin(stores).mean())
df["acc"]=rows
df["floor_book"]=df.cat.map(FLOOR); df["below"]=df.freq<df.floor_book-0.005
print(df[["cat","brand","share","freq","floor_book","below","dist","acc"]].round(3).to_string())
for lab,g in [("all",df),("share<10%",df[df.share<0.1])]:
    print(lab,"n",len(g),"below",g.below.sum(),"median dist below/above",g[g.below].dist.median().round(3),g[~g.below].dist.median().round(3),
          "median acc below/above",g[g.below].acc.median().round(3),g[~g.below].acc.median().round(3))
from scipy.stats import spearmanr
s=df[df.share<0.1]; print("small spearman acc vs freq/floor",spearmanr(s.acc,s.freq/s.floor_book)); print("small spearman dist vs freq/floor",spearmanr(s.dist,s.freq/s.floor_book))
df.to_csv(d.DATADIR+"/floor_vs_dist.csv",index=False)
