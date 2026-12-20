# 『「選ぶ」を科学する』のコード

『「選ぶ」を科学する：心の仕組みと確率モデルで読み解く購買行動』（Matsuyama Tetsu）の、図と計算を再現するためのコードです。本書の付録 B（Julia と本書のコード）で説明している内容に対応します。

## データについて

このリポジトリには、購買記録のデータは含まれていません。図に使ったのは、84.51° の The Complete Journey（R のパッケージ completejourney）です。入手方法と仕様は、本書の付録 A にあります。各自がパッケージから入手し、下の手順で CSV に書き出してください。パッケージの表示では、ライセンスは CC0 です。ただし、これはパッケージの作者による表示です。本書は 84.51° とその関係会社（dunnhumby を含む）の公式の出版物ではなく、これらの会社の監修や承認も受けていません。

含まれているデータは、`code/data/cao_durables.csv` だけです。内閣府「消費動向調査」の長期時系列表「主要耐久消費財の普及率の推移（二人以上の世帯）」（e-Stat、令和 8（2026）年 3 月調査）から抜き出した表で、図 16.2 と図 16.4 に使います。

## 構成

| ファイル | 内容 |
| --- | --- |
| `code/cj8451/extract_cj8451.R` | completejourney から、図に使うカテゴリーの取引、来店、品目と週ごとの販売、買い物かごの集計、チラシと陳列を CSV に書き出す |
| `code/cj8451/load_cj8451.jl` | Julia から RCall で表を読み込み、Arrow 形式で保存する |
| `code/cj8451/env_cj8451.sh` | 図をつくるときの設定（データの場所、期間など）をまとめたもの |
| `code/make_count_tables.py` | 世帯 × ブランドの購買回数の CSV（`beer_hh_brand.csv`、`margarine_hh_brand.csv`、`turing_beer_brandA.csv`）を作る（付録 C、第 27 章の入力） |
| `code/dunnhumby_figures.py` | 購買記録による図の大部分（第 1・8・10・11・17〜20・22 章など） |
| `code/promo_repeat.py` | 値引きで初めて買った世帯の再購買（第 20 章） |
| `code/choice_data.py`、`hier_mnl.py`、`hier_figures.py`、`ic.py` | ブランド選択モデルの推定と図（第 12・13・27 章）。`ic.py` は WAIC と PSIS-LOO |
| `code/mundlak_mnl.py` | 多項ロジットに世帯ごとの平均価格を加えた推定（第 26 章） |
| `code/turing_diagnostics.jl`、`turing_burnin.jl` | Turing による推定と計算の診断（第 27 章） |
| `code/turing_figures.py`、`turing_burnin_figure.py` | 第 27 章の図 |
| `code/nbd_dirichlet_turing.jl` | NBD-Dirichlet モデルの解析的な推定と、Turing による MCMC（付録 C） |
| `code/floor_vs_dist.py`、`floor_vs_dist2.py` | ブランドごとの下限と配荷率の照合（付録 D） |
| `code/sim_figures.py` | シミュレーションの図（データ不要） |
| `code/schematic_figures.py` | 模式図（データ不要） |
| `code/cao_figures.py` | 内閣府「消費動向調査」の図（第 16 章） |
| `code/figstyle.py` | 図の書式（フォント、色、大きさ）の共通の設定 |
| `code/turing/` | Julia のパッケージの一覧（`Project.toml`）と、版を固定した一覧（`Manifest.toml`） |

## 本書で確認した版

| 言語 | 役割 | 版 |
| --- | --- | --- |
| Julia | 確率モデルの推定（Turing による MCMC） | Julia 1.11.7、Turing 0.40.5、MCMCChains 7.8.1、ParetoSmooth 0.7.17 |
| Python | データの集計と図 | Python 3.10、numpy 2.2、scipy 1.15、pandas 2.3、matplotlib 3.10 |
| R | completejourney のデータの取得 | R 4.4.3、completejourney 1.1.1 |

図の日本語には、フォント Noto Sans CJK JP を使います。入っていない場合は、IPAexGothic、Yu Gothic、Meiryo の順に探します。

## 図を再現する手順

1. R と completejourney を入れる（付録 A）。
2. 取引とチラシ・陳列の全件を、R で一度だけ取得してファイルに保存する。

```r
library(completejourney)
saveRDS(get_transactions(), "trans.rds")
saveRDS(get_promotions(), "promotions.rds")
```

3. `code` フォルダーで、保存したファイルの場所を環境変数 `CJ_TRANS_RDS` と `CJ_PROMO_RDS` に設定し、データを書き出す。設定しなければ、そのたびにインターネットから取得します。

```sh
cd code
export CJ_TRANS_RDS=/path/to/trans.rds CJ_PROMO_RDS=/path/to/promotions.rds
Rscript cj8451/extract_cj8451.R cats       # カテゴリーごとの取引と品目
Rscript cj8451/extract_cj8451.R visits     # 世帯の来店
Rscript cj8451/extract_cj8451.R prodweek   # 品目と週ごとの販売
Rscript cj8451/extract_cj8451.R basket     # 買い物かごの商品分類の集計
Rscript cj8451/extract_cj8451.R causal beer,margarine,frzpizza   # チラシと陳列
```

Windows のコマンドプロンプトでは、`export` の代わりに `set` を使います。

4. 設定を読み込んで、図の番号を指定して作る。図は `figures` フォルダーに保存されます。

```sh
source cj8451/env_cj8451.sh
python3 dunnhumby_figures.py 10.1 10.2 11.1
```

設定を読み込まずに `dunnhumby_figures.py` を実行すると、旧版のデータ（dunnhumby）用の既定の期間と注記になります。必ず `env_cj8451.sh` を読み込んでから実行してください。

そのほかの図は、次のように作ります。

- 図 12.2、13.1、27.5：`choice_data.py`、`hier_mnl.py`、`hier_figures.py` の順に実行します。推定は 1 モデルあたり数分かかります。
- 図 20.2：`promo_repeat.py` で作ります。
- 図 16.2、16.4：`python3 cao_figures.py` で作ります。`code/data/cao_durables.csv` を読むので、`env_cj8451.sh` を読み込んでいない状態で実行してください。
- 第 27 章の Turing の計算：次のように実行します。乱数の種は、環境変数 `TURING_SEED` で指定します（`env_cj8451.sh` にあります）。

```sh
cd code
julia --project=turing -e 'using Pkg; Pkg.instantiate()'
julia -t 4 --project=turing turing_diagnostics.jl data/cj8451/turing_beer_brandA.csv data/cj8451/turing
python3 turing_figures.py
```

  入力の CSV は、世帯ごとに 1 行で、列は `household_key`、`x`（ブランド A の購買回数）、`n`（ビールの購買回数）です。`python3 make_count_tables.py` で作れます（下の手順 4 の設定を読み込んでから実行します）。ビールの同じ買い物で金額が同じブランドが並ぶ場合（77 回）の選び方は、並べ替えの実装に依存するため、版によって `x` の合計が数回分ずれることがあります（本書の第 27 章は、このコードで作った CSV を使っていて、`x` の合計は 3,561 です）。
- 付録 C の `nbd_dirichlet_turing.jl`：入力は、世帯 × ブランドの購買回数の CSV です。1 列目が世帯の番号、残りの列がブランドで、最後の列は「その他」でかまいません。`python3 make_count_tables.py beer margarine` で、`data/cj8451/beer_hh_brand.csv` と `margarine_hh_brand.csv` を作れます。ブランドの記号 A、B、… は購買機会の多い順で、マーガリンの G と H のように購買機会が近いブランドは、データの版によって入れ替わることがあります。

シミュレーションの図（`sim_figures.py`）と模式図（`schematic_figures.py`）は、データがなくても作れます。乱数の種は固定してあるので、同じ版のソフトウェアなら同じ図ができるはずです。

## 注意

本書のコードは、図を再現するためのもので、汎用の道具として作ったものではありません。カテゴリーの定義や期間の区切りは、本書の分析に合わせて決めています。別のデータや別のカテゴリーに使うときは、付録 A の加工の約束を確かめてから、必要なところを書き換えてください。

## ライセンス

コードは MIT ライセンスです（`LICENSE`）。データは含まれていません。84.51° のデータの扱いは、上の「データについて」を参照してください。
