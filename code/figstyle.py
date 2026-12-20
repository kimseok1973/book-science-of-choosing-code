"""図の共通設定（『「選ぶ」を科学する』）"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.environ.get("FIG_DIR") or os.path.join(HERE, "..", "figures")   # 出力先は環境変数で変更できる
DATADIR = os.environ.get("DATA_DIR") or os.path.join(HERE, "data")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(DATADIR, exist_ok=True)

C = {"blue": "#2E5C8A", "orange": "#D9822B", "green": "#4A8C5C",
     "red": "#B5473A", "gray": "#8C8C8C", "light": "#C8D3DE", "purple": "#6B5B95"}
SEQ = [C["blue"], C["orange"], C["green"], C["red"], C["purple"], C["gray"]]

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
    "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E5E5E5", "grid.linewidth": 0.6,
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.unicode_minus": False,
})

def save(fig, name):
    path = os.path.join(FIGDIR, name + ".png")
    fig.savefig(path)
    plt.close(fig)
    print("saved", path)

def note(obj, x, y, s, **kw):
    """図の注記。小さい文字は読めず印刷でも再現できないので、既定では描かずに表示だけする（本文の図の説明に書く）。
    FIG_NOTES=1 のときだけ図に描く。2026-12-17 Tetsu の指示。"""
    print("NOTE:", " ".join(s.split("\n")))
    if os.environ.get("FIG_NOTES") == "1": obj.text(x, y, s, **kw)
