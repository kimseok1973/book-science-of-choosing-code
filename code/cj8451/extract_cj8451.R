# 84.51° The Complete Journey（R パッケージ completejourney）から、本書の図に使う CSV を
# 図の作成スクリプトが読む列名と形式で、code/data/cj8451/ に作る。
# DAY は 2017-01-01 を 1 とする通し日、WEEK_NO はパッケージの week（1〜53）。
# 使い方: Rscript extract_cj8451.R [cats|visits|prodweek|basket|causal [カテゴリー,...]]
# 取引は CJ_TRANS_RDS（get_transactions() を saveRDS したもの）、チラシと陳列は CJ_PROMO_RDS（promotions.rds）があればそれを使う。
suppressMessages({library(completejourney); library(dplyr)})
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(normalizePath(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))))
OUT <- file.path(here, "..", "data", "cj8451"); dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
rds <- Sys.getenv("CJ_TRANS_RDS")
load_tx <- function() {
  t <- if (nzchar(rds) && file.exists(rds)) readRDS(rds) else get_transactions(verbose = FALSE)
  t %>% transmute(household_key = household_id, BASKET_ID = basket_id,
                  DAY = as.integer(as.Date(transaction_timestamp, tz = "America/New_York") - as.Date("2017-01-01")) + 1L,
                  WEEK_NO = as.integer(week), STORE_ID = store_id, PRODUCT_ID = product_id,
                  QUANTITY = quantity, SALES_VALUE = sales_value, RETAIL_DISC = -abs(retail_disc))
}
CATS <- list(  # 本書で使うカテゴリーの定義（product_category と product_type で絞る）
  beer = c("BEERS/ALES", "BEERALEMALT LIQUORS"),
  margarine = c("MARGARINES", "MARGARINE: TUBS AND BOWLS"),
  oj = c("REFRGRATD JUICES/DRNKS", "DAIRY CASE 100% PURE JUICE - O"),
  water = c("WATER - CARBONATED/FLVRD DRINK", "SPRING WATER"),
  sd2l = c("SOFT DRINKS", "SFT DRNK 2 LITER BTL CARB INCL"),
  frzveg = c("FRZN VEGETABLE/VEG DSH", NA), cheese = c("CHEESE", NA),
  softdrinks = c("SOFT DRINKS", NA), soup = c("SOUP", NA),
  cereal = c("COLD CEREAL", NA), frzpizza = c("FROZEN PIZZA", NA), lunchmeat = c("LUNCHMEAT", NA))   # 図 21.2 の候補（2026-12-08）
cat_products <- function(k) {
  d <- CATS[[k]]; p <- products %>% filter(product_category == d[1])
  if (!is.na(d[2])) p <- p %>% filter(product_type == d[2])
  p %>% transmute(PRODUCT_ID = product_id, MANUFACTURER = manufacturer_id)
}
w <- function(df, f) { write.csv(df, file.path(OUT, f), row.names = FALSE); cat(f, nrow(df), "\n") }
a <- if (length(args)) args[1] else "cats"
if (a == "cats") {
  tx <- load_tx()
  for (k in names(CATS)) { p <- cat_products(k); w(p, paste0(k, "_products.csv"))
    w(tx %>% filter(PRODUCT_ID %in% p$PRODUCT_ID), paste0(k, "_tx.csv")) }
} else if (a == "visits") {
  w(load_tx() %>% group_by(household_key, DAY) %>% summarise(baskets = n_distinct(BASKET_ID), .groups = "drop"), "visits.csv")
} else if (a == "prodweek") {
  w(load_tx() %>% group_by(PRODUCT_ID, WEEK_NO) %>%
      summarise(qty = sum(QUANTITY), qty_disc = sum(QUANTITY[RETAIL_DISC < 0]), .groups = "drop"), "prodweek.csv")
} else if (a == "basket") {
  # 買い物かごに含まれる商品分類（product_category）の、分類ごとの件数と上位 60 分類の組み合わせの件数（集計値だけ）
  pc <- products %>% transmute(PRODUCT_ID = product_id, commodity = product_category) %>% filter(!is.na(commodity))
  bk <- load_tx() %>% filter(QUANTITY > 0, SALES_VALUE > 0) %>% select(BASKET_ID, PRODUCT_ID) %>%
    inner_join(pc, by = "PRODUCT_ID") %>% distinct(BASKET_ID, commodity)
  nb <- n_distinct(bk$BASKET_ID)
  cnt <- bk %>% count(commodity, name = "baskets") %>% arrange(desc(baskets)) %>% head(60)
  w(bind_rows(tibble(commodity = "__ALL__", baskets = nb), cnt), "basket_counts.csv")
  b2 <- bk %>% filter(commodity %in% cnt$commodity)
  pr <- b2 %>% inner_join(b2, by = "BASKET_ID", suffix = c(".a", ".b"), relationship = "many-to-many") %>%
    filter(commodity.a < commodity.b) %>% count(a = commodity.a, b = commodity.b, name = "baskets") %>% arrange(a, b)
  w(pr, "basket_pairs.csv")
} else if (a == "causal") {
  # 使い方: Rscript extract_cj8451.R causal [カテゴリーをカンマで区切って。既定は beer,margarine]
  ks <- if (length(args) >= 2) strsplit(args[2], ",")[[1]] else c("beer", "margarine")
  prds <- Sys.getenv("CJ_PROMO_RDS")   # get_promotions() の代わりに、保存した promotions.rds を読む（任意）
  pr0 <- if (nzchar(prds) && file.exists(prds)) readRDS(prds) else get_promotions(verbose = FALSE)
  for (k in ks) {
    ids <- cat_products(k)$PRODUCT_ID
    w(pr0 %>% filter(product_id %in% ids) %>%
        transmute(PRODUCT_ID = product_id, STORE_ID = store_id, WEEK_NO = week, display = display_location, mailer = mailer_location),
      paste0(k, "_causal.csv"))
  }
}
