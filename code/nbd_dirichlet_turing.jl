# 付録 C：NBD-Dirichlet モデルを Turing で推定する
# データ: 世帯 × ブランドの購買回数の表（CSV。1 列目が世帯の番号、残りの列がブランド。最後の列は「その他」でよい）
# 使い方: julia -t 4 --project=turing nbd_dirichlet_turing.jl data/cj8451/margarine_hh_brand.csv
using Turing, Distributions, SpecialFunctions, DataFrames, CSV, Random, MCMCChains, Statistics

# ---- データ ----
file = length(ARGS) >= 1 ? ARGS[1] : "margarine_hh_brand.csv"
d = CSV.read(file, DataFrame)
R = Matrix{Int}(d[:, 2:end])            # 世帯 × ブランドの購買回数
brands = names(d)[2:end]
n = vec(sum(R; dims=2))                 # 世帯ごとのカテゴリーの購買回数
H, g = size(R)

# 1 階：NBD の尤度は、購買回数ごとの世帯数にまとめて計算する（同じ回数の世帯は同じ値になるため）
nvals = sort(unique(n))
nfreq = [count(==(v), n) for v in nvals]

# 2 階：買った世帯だけが Dirichlet-多項分布の尤度に寄与する
buy = findall(>(0), n)
Rb, nb = R[buy, :], n[buy]
# 多項係数の部分はパラメータを含まないので、先に計算しておく
const_mult = sum(logfactorial(nb[i]) - sum(logfactorial.(Rb[i, :])) for i in eachindex(nb))

# Dirichlet-多項分布の対数尤度（買った世帯の合計）
function dm_loglik(α)
    S = sum(α)
    ll = const_mult + length(nb) * loggamma(S) - sum(loggamma.(nb .+ S))
    for j in 1:g
        ll += sum(loggamma.(Rb[:, j] .+ α[j])) - length(nb) * loggamma(α[j])
    end
    return ll
end

@model function nbd_dirichlet()
    # 1 階：カテゴリーの購買回数（NBD）
    k ~ LogNormal(0, 1)                 # ガンマ分布の形状
    a ~ LogNormal(1, 1.5)               # ガンマ分布の尺度
    # 2 階：ブランドの選択（Dirichlet）
    S ~ LogNormal(0, 1)                 # 好みのばらつき（α の合計）
    s ~ Dirichlet(ones(g))              # シェアのベクトル s（g 個の成分、合計 1）
    # NBD は Distributions の NegativeBinomial(r, p) で、r = k、p = 1 / (1 + a) とすると平均が k a になる
    Turing.@addlogprob! sum(nfreq .* logpdf.(NegativeBinomial(k, 1 / (1 + a)), nvals))
    Turing.@addlogprob! dm_loglik(S .* s)   # α = S s（ベクトル）
end

# ---- ① 解析的な方法：平均とゼロ（NBD）と、ブランドごとの浸透率に合わせた S（GEC 1984）----
function bisect(f, lo, hi; tol=1e-10)           # f(lo) と f(hi) の符号が違う区間で、f = 0 の点を探す
    flo = f(lo)
    for _ in 1:200
        mid = (lo + hi) / 2; fm = f(mid)
        (sign(fm) == sign(flo)) ? ((lo, flo) = (mid, fm)) : (hi = mid)
        hi - lo < tol && break
    end
    (lo + hi) / 2
end
# 理論の浸透率（10.4 節の式）：世帯の購買回数 x の分布 pn と、ブランドの α = S s から
function penetration(s, k, a, S; xmax=600)
    pn = pdf.(NegativeBinomial(k, 1 / (1 + a)), 0:xmax)
    α = S * s
    p0 = [exp(loggamma(S) + loggamma(S - α + x) - loggamma(S - α) - loggamma(S + x)) for x in 0:xmax]
    1 - sum(pn .* p0)
end
M = mean(n); B = mean(n .> 0)                          # 1 世帯あたりの平均の購買回数と、買った世帯の割合
k_an = exp(bisect(lk -> (1 + M / exp(lk))^(-exp(lk)) - (1 - B), -10, 10))   # 1 - B = (1 + M/k)^(-k) を解く
a_an = M / k_an
share = vec(sum(R; dims=1)) ./ sum(R)                 # 購買回数で数えたシェア
bobs = vec(mean(R .> 0; dims=1))                      # ブランドの浸透率
function fit_Sj(j)                                    # 理論の浸透率が実際に一致する S。解がなければ NaN
    f = lS -> penetration(share[j], k_an, a_an, exp(lS)) - bobs[j]
    sign(f(-8)) == sign(f(8)) ? NaN : exp(bisect(f, -8, 8))
end
named = [j for j in 1:g if brands[j] != "other"]      # 「その他」は S の計算に使わない
S_j = [fit_Sj(j) for j in named]
ok = .!isnan.(S_j)
S_an = sum(share[named][ok] .* S_j[ok]) / sum(share[named][ok])   # シェアで重みづけた平均
println("① 解析的な方法：k = ", round(k_an, digits=3), "、a = ", round(a_an, digits=2), "、S = ", round(S_an, digits=2),
        "（ブランドごとの S は ", round(minimum(S_j[ok]), digits=2), "〜", round(maximum(S_j[ok]), digits=2),
        "、解のないブランド ", count(.!ok), "）")

# ---- 参考：尤度関数を自分で書かずに、分布をそのまま並べて書いたモデル ----
# 結果は上の nbd_dirichlet() と同じになるが、世帯ごとに分布を評価するので約 2 倍の時間がかかる
# （マーガリン、2 スレッドで 180 秒。上のモデルは 85 秒）。使うときは、下のコメントを外し、
# sample の nbd_dirichlet() を nbd_dirichlet_naive(n, R) に替える。
#
# @model function nbd_dirichlet_naive(n, R)
#     k ~ LogNormal(0, 1)
#     a ~ LogNormal(1, 1.5)
#     S ~ LogNormal(0, 1)
#     s ~ Dirichlet(ones(size(R, 2)))                           # シェアのベクトル s
#     for h in eachindex(n)
#         n[h] ~ NegativeBinomial(k, 1 / (1 + a))               # 1 階：世帯 h のカテゴリーの購買回数
#         if n[h] > 0
#             R[h, :] ~ DirichletMultinomial(n[h], S .* s)      # 2 階：世帯 h のブランドごとの購買回数
#         end
#     end
# end

# ---- ② MCMC ----
println("世帯 ", H, "、ブランド ", g, "、購買 ", sum(n), "、買った世帯 ", length(buy))
t0 = time()
ch = sample(Xoshiro(20261208), nbd_dirichlet(), NUTS(1000, 0.8), MCMCThreads(), 1000, 4;
           chain_type=MCMCChains.Chains, progress=false)
println("計算時間 ", round(time() - t0, digits=1), " 秒")
display(summarystats(ch))
display(quantile(ch; q=[0.025, 0.5, 0.975]))

# ---- 推定値から理論の浸透率と購入頻度を計算する（10.4 節の式）----
k̂, â, Ŝ = mean(ch[:k]), mean(ch[:a]), mean(ch[:S])
ŝ = [mean(ch[Symbol("s[$j]")]) for j in 1:g]
m = k̂ * â
pn = pdf.(NegativeBinomial(k̂, 1 / (1 + â)), 0:600)
for j in 1:g
    α = Ŝ * ŝ[j]
    p0 = [exp(loggamma(Ŝ) + loggamma(Ŝ - α + x) - loggamma(Ŝ - α) - loggamma(Ŝ + x)) for x in 0:600]
    b = 1 - sum(pn .* p0); w = m * ŝ[j] / b
    bobs = mean(R[:, j] .> 0); wobs = sum(R[:, j]) / count(>(0), R[:, j])
    println(rpad(brands[j], 6), " シェア ", round(ŝ[j], digits=3), "  浸透率 ", round(bobs, digits=3), "／", round(b, digits=3),
            "  購入頻度 ", round(wobs, digits=2), "／", round(w, digits=2))
end
