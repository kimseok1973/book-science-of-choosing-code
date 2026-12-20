# 第 27 章の計算事例：Turing による推定と、計算の診断・モデル比較の指標
# データ: data/turing_beer_brandA.csv（84.51° のビール、世帯ごとのブランド A の購買回数 x と、ビールの購買回数 n）
# モデル 0（共通）: x_h ~ Binomial(n_h, p)
# モデル 1（世帯ごとに違う）: p_h ~ Beta(μκ, (1-μ)κ) を周辺化して x_h ~ BetaBinomial(n_h, μκ, (1-μ)κ)
# 使い方: julia -t 4 --project=. turing_diagnostics.jl [data.csv] [outdir]
using Turing, MCMCChains, Distributions, CSV, DataFrames, Random, StatsFuns, Optim, JSON3, ParetoSmooth, Statistics

const DATA = length(ARGS) >= 1 ? ARGS[1] : "turing_beer_brandA.csv"
const OUT = length(ARGS) >= 2 ? ARGS[2] : "out"
mkpath(OUT)
d = CSV.read(DATA, DataFrame); x = Vector{Int}(d.x); n = Vector{Int}(d.n); H = length(x)
println("households ", H, "  purchases ", sum(n), "  brand A ", sum(x))

@model function m_common(x, n)
    p ~ Beta(1, 1)
    Turing.@addlogprob! sum(logpdf.(Binomial.(n, p), x))
end
@model function m_hier(x, n)
    μ ~ Beta(1, 1)
    κ ~ LogNormal(1, 1.5)
    loglik = logpdf.(BetaBinomial.(n, μ * κ, (1 - μ) * κ), x)
    Turing.@addlogprob! sum(loglik)
end

pointwise_common(p) = logpdf.(Binomial.(n, p), x)
pointwise_hier(μ, κ) = logpdf.(BetaBinomial.(n, μ * κ, (1 - μ) * κ), x)

const NCH, NDRAW, NWARM = 4, 1000, 1000
const SEED = parse(Int, get(ENV, "TURING_SEED", "2026111920"))   # 84.51° 版では NUTS の調整中に μ が 1 に達して止まったので、別の種を使う
function run(model, sampler; init=nothing, seed=SEED)
    kw = (; chain_type=MCMCChains.Chains, progress=false)
    if init === nothing
        sample(Xoshiro(seed), model, sampler, MCMCThreads(), NDRAW, NCH; kw...)
    else
        sample(Xoshiro(seed), model, sampler, MCMCThreads(), NDRAW, NCH; initial_params=init, kw...)
    end
end

function diag(ch, pars)
    ss = DataFrame(summarystats(ch[pars]))
    q = DataFrame(quantile(ch[pars]; q=[0.025, 0.975]))
    res = Dict{String,Any}()
    for (i, p) in enumerate(pars)
        r = ss[ss.parameters .== p, :]
        qq = q[q.parameters .== p, :]
        res[string(p)] = Dict("mean" => r.mean[1], "sd" => r.std[1], "mcse" => r.mcse[1],
            "ess_bulk" => r.ess_bulk[1], "ess_tail" => r.ess_tail[1], "rhat" => r.rhat[1],
            "q025" => qq[1, 2], "q975" => qq[1, 3])
    end
    if :numerical_error in names(ch)
        res["divergences"] = Int(sum(ch[:numerical_error]))
    end
    res
end

function ic(L)   # L: S × H の各点の対数尤度
    S = size(L, 1)
    lppd = sum(logsumexp(L[:, h]) - log(S) for h in 1:H)
    pw = sum(var(L[:, h]) for h in 1:H)
    waic = -2 * (lppd - pw)
    Lr = reshape(permutedims(L), H, S, 1)  # ParetoSmooth: (データ, 標本, 連鎖)
    loo = psis_loo(Lr)
    k = loo.pointwise(:pareto_k)
    Dict("lppd" => lppd, "p_waic" => pw, "waic" => waic,
         "elpd_loo" => loo.estimates(:cv_elpd, :total), "looic" => -2 * loo.estimates(:cv_elpd, :total),
         "p_loo" => loo.estimates(:naive_lpd, :total) - loo.estimates(:cv_elpd, :total),
         "k_gt_07" => count(>(0.7), k), "k_max" => maximum(k))
end

out = Dict{String,Any}()

# --- うまくいく例：NUTS、4 連鎖 ---
t0 = time()
ch0 = run(m_common(x, n), NUTS(NWARM, 0.8))
ch1 = run(m_hier(x, n), NUTS(NWARM, 0.8))
println("NUTS time ", round(time() - t0, digits=1), " s")
out["common_nuts"] = diag(ch0, [:p])
out["hier_nuts"] = diag(ch1, [:μ, :κ])

# --- うまくいかない例：事前分布からの提案だけを使う MH、短い計算、ばらばらの出発点 ---
init_bad = [(μ=0.05, κ=0.3), (μ=0.95, κ=50.0), (μ=0.2, κ=200.0), (μ=0.7, κ=0.5)]
chb = run(m_hier(x, n), MH(); init=init_bad)
out["hier_mh"] = diag(chb, [:μ, :κ])

# --- 情報量規準 ---
pd_ = vec(Array(ch0[:p])); L0 = reduce(vcat, permutedims(pointwise_common(p)) for p in pd_)
μd = vec(Array(ch1[:μ])); κd = vec(Array(ch1[:κ]))
L1 = reduce(vcat, permutedims(pointwise_hier(μd[s], κd[s])) for s in eachindex(μd))
out["ic_common"] = ic(L0); out["ic_hier"] = ic(L1)

# BIC: 最尤推定（ロジットと対数の空間で最適化）
nll0(θ) = -sum(pointwise_common(logistic(θ[1])))
nll1(θ) = -sum(pointwise_hier(logistic(θ[1]), exp(θ[2])))
r0 = optimize(nll0, [0.0], NelderMead()); r1 = optimize(nll1, [0.0, 0.0], NelderMead())
ll0, ll1 = -Optim.minimum(r0), -Optim.minimum(r1)
out["mle"] = Dict("common" => Dict("p" => logistic(r0.minimizer[1]), "loglik" => ll0, "k" => 1, "bic" => -2ll0 + 1 * log(H), "aic" => -2ll0 + 2),
                  "hier" => Dict("mu" => logistic(r1.minimizer[1]), "kappa" => exp(r1.minimizer[2]), "loglik" => ll1, "k" => 2,
                                 "bic" => -2ll1 + 2 * log(H), "aic" => -2ll1 + 4), "H" => H)

open(joinpath(OUT, "turing_diagnostics.json"), "w") do io; JSON3.pretty(io, out); end
# 図のために連鎖を保存（draw, chain, 値）
function dump(ch, pars, file)
    rows = DataFrame(chain=Int[], draw=Int[], param=String[], value=Float64[])
    for p in pars, c in 1:size(ch, 3), s in 1:size(ch, 1)
        push!(rows, (c, s, string(p), ch[s, p, c]))
    end
    CSV.write(joinpath(OUT, file), rows)
end
dump(ch1, [:μ, :κ], "chains_hier_nuts.csv"); dump(chb, [:μ, :κ], "chains_hier_mh.csv")
JSON3.pretty(stdout, out); println()
