"""WAIC（Watanabe 2010）と PSIS-LOO（Vehtari, Gelman & Gabry 2017）を、購買機会ごとの対数尤度の事後サンプルから計算する。"""
import numpy as np
from scipy.special import logsumexp

def waic(ll):
    """ll: サンプル × 購買機会。elpd_waic、標準誤差、有効パラメータ数を返す。"""
    S = ll.shape[0]
    lppd = logsumexp(ll, axis=0) - np.log(S); p = ll.var(0, ddof=1); e = lppd - p
    return e.sum(), np.sqrt(len(e) * e.var()), p.sum(), e

def psis_loo(ll):
    """パレート平滑化重要度サンプリングによる LOO（Vehtari et al. 2017 の手順を簡略に実装）。"""
    from scipy.stats import genpareto
    S, n = ll.shape; M = int(min(0.2 * S, 3 * np.sqrt(S)))
    elpd = np.empty(n); kh = np.empty(n)
    for i in range(n):
        lr = -ll[:, i]; lr = lr - lr.max(); order = np.argsort(lr); w = np.exp(lr)
        tail = order[-M:]; cutoff = w[order[-M - 1]]
        x = w[tail] - cutoff
        if np.all(x <= 0) or M < 5:
            k = 0.0
        else:
            k, _, sig = genpareto.fit(x, floc=0)
            q = (np.arange(1, M + 1) - 0.5) / M
            w[tail] = np.minimum(cutoff + genpareto.ppf(q, k, loc=0, scale=sig), w.max())
        kh[i] = k
        w = np.minimum(w, w.mean() * S ** 0.75)   # 重みの上限
        w = w / w.sum()
        elpd[i] = logsumexp(ll[:, i], b=w)
    return elpd.sum(), np.sqrt(n * elpd.var()), kh, elpd
