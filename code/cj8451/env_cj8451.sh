# 84.51° 版の作図の環境変数（source cj8451/env_cj8451.sh を code/ で実行してから python3 dunnhumby_figures.py <図番号>）
export DATA_DIR=$PWD/data/cj8451 FIG_DIR=$PWD/../figures DATA_LABEL="84.51° Complete Journey"
export DJ_WEEKS=1,52 YEAR1=1,364 FIG1_P=1,182,183,364 HALVES=1,182,183,364
export BG_CAL=182 BG_HOLD=26 FIRST_WEEK=1 NWEEKS=52 WSHIFT=6 MAILER_WEEKS=1,52 MAILER_CAT2=frzpizza:冷凍ピザ
# 2026-12-16 追加：図 20.2（promo_repeat.py）、図 12.2・13.1・27.5（hier_figures.py）、第 27 章の Turing（TURING_SEED）
export PR_LEFT=13 PR_LAST=39 PR_FOLLOW=13 PERIOD_LABEL="1 年間" TURING_SEED=2026121601
