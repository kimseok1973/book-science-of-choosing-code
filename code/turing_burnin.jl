# 第 27 章：バーンインの例（図 27.1）と、NUTS の出力の表示
# ランダムウォークのメトロポリス・ヘイスティングス法（MH）を、ばらばらの出発点から 4 連鎖、各 4,000 回。始めのサンプルも残す。
# 使い方: julia -t 4 --project=turing turing_burnin.jl [data.csv] [outdir]
using Turing, MCMCChains, Distributions, CSV, DataFrames, Random, JSON3, LinearAlgebra
const DATA = length(ARGS) >= 1 ? ARGS[1] : "turing_beer_brandA.csv"
const OUT = length(ARGS) >= 2 ? ARGS[2] : "out"
d = CSV.read(DATA, DataFrame); x = Vector{Int}(d.x); n = Vector{Int}(d.n)

@model function m_hier(x, n)
    μ ~ Beta(1, 1)
    κ ~ LogNormal(1, 1.5)
    loglik = logpdf.(BetaBinomial.(n, μ * κ, (1 - μ) * κ), x)
    Turing.@addlogprob! sum(loglik)
end

init = [(μ=0.05, κ=0.3), (μ=0.95, κ=50.0), (μ=0.2, κ=200.0), (μ=0.7, κ=0.5)]
ch = sample(Xoshiro(2026111922), m_hier(x, n), MH(Matrix(0.03^2 * I(2))), MCMCThreads(), 4000, 4;
            initial_params=init, chain_type=MCMCChains.Chains, progress=false)
function stats(c)
    ss = DataFrame(summarystats(c[[:μ, :κ]]))
    Dict(string(r.parameters) => Dict("mean" => r.mean, "sd" => r.std, "rhat" => r.rhat, "ess_bulk" => r.ess_bulk, "ess_tail" => r.ess_tail) for r in eachrow(ss))
end
out = Dict("all" => stats(ch), "after1000" => stats(ch[1001:4000, :, :]), "after2000" => stats(ch[2001:4000, :, :]))
open(joinpath(OUT, "turing_burnin.json"), "w") do io; JSON3.pretty(io, out); end
rows = DataFrame(chain=Int[], draw=Int[], param=String[], value=Float64[])
for p in [:μ, :κ], c in 1:4, s in 1:4000; push!(rows, (c, s, string(p), ch[s, p, c])); end
CSV.write(joinpath(OUT, "chains_hier_rwmh.csv"), rows)
JSON3.pretty(stdout, out); println()

# NUTS の出力をそのまま表示（本文に載せる）
const SEED = parse(Int, get(ENV, "TURING_SEED", "2026111920"))   # turing_diagnostics.jl と同じ種（84.51° 版は 2026121601）
chn = sample(Xoshiro(SEED), m_hier(x, n), NUTS(1000, 0.8), MCMCThreads(), 1000, 4; chain_type=MCMCChains.Chains, progress=false)
open(joinpath(OUT, "nuts_summary.txt"), "w") do io
    show(io, MIME("text/plain"), summarystats(chn[[:μ, :κ]])); println(io); show(io, MIME("text/plain"), quantile(chn[[:μ, :κ]]))
end
println(read(joinpath(OUT, "nuts_summary.txt"), String))
