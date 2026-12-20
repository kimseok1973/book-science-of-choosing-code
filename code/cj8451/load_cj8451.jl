# 84.51° Complete Journey 2.0（R パッケージ completejourney, CC0）を RCall で読み込み、
# code/data/cj8451/ に Arrow 形式で保存する。データ本体は公開リポジトリに置かない。
# promotions（約 2,094 万行）はメモリに収まらないので、必要なカテゴリーに絞って別に読み込む。
# RCall の中から GitHub への取得が失敗する環境では、先に Rscript で
#   saveRDS(completejourney::get_transactions(), "trans.rds") を作り、CJ_TRANS_RDS にそのパスを渡す。
# 実行: R_HOME を設定したうえで julia --project=<環境> load_cj8451.jl
using RCall, DataFrames, Arrow
const OUT = joinpath(@__DIR__, "..", "data", "cj8451")
mkpath(OUT)
R"""
suppressMessages(library(completejourney))
options(timeout = 600)
cj_ver <- as.character(packageVersion("completejourney"))
rds <- Sys.getenv("CJ_TRANS_RDS")
trans <- if (nzchar(rds) && file.exists(rds)) readRDS(rds) else get_transactions(verbose = FALSE)
"""
println("completejourney ", rcopy(R"cj_ver"))
rcopy(R"nrow(trans)") > 0 || error("transactions を取得できなかった")
tables = Dict(
    "transactions" => R"trans",
    "products"     => R"products",
    "demographics" => R"demographics",
    "campaigns"    => R"campaigns",
    "campaign_descriptions" => R"campaign_descriptions",
    "coupons"      => R"coupons",
    "coupon_redemptions" => R"coupon_redemptions",
)
for (name, robj) in tables
    df = rcopy(DataFrame, R"as.data.frame($robj)")
    df === nothing && error("rcopy が nothing を返した: " * name)
    Arrow.write(joinpath(OUT, name * ".arrow"), df)
    println(rpad(name, 22), size(df))
end
