"""模式図（データを使わない図）。使い方: python schematic_figures.py [図番号 ...]"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
from figstyle import C, save, note

def bump(t, c, h, w=0.12):
    return h * np.exp(-0.5 * ((t - c) / w) ** 2)

def fig02_1():
    # Schultz et al. (1997) の報告にもとづく模式図（実測値ではない）
    t = np.linspace(-0.5, 2.5, 600); cue, rew = 0.0, 1.5
    rows = [("学習の前", bump(t, rew, 1.0)),
            ("学習の後（合図のとおり報酬が来た）", bump(t, cue, 1.0)),
            ("学習の後（合図の後に報酬が来なかった）", bump(t, cue, 1.0) - bump(t, rew, 0.6, 0.18))]
    fig, ax = plt.subplots(3, 1, figsize=(6.6, 4.6), sharex=True)
    for a, (lab, y) in zip(ax, rows):
        a.plot(t, y, color=C["blue"], lw=1.6); a.axhline(0, color="black", lw=0.5)
        a.set_ylim(-0.8, 1.2); a.set_yticks([]); a.set_title(lab, loc="left", fontsize=9)
        a.axvline(cue, color=C["orange"], lw=0.8, ls="--"); a.axvline(rew, color=C["green"], lw=0.8, ls="--")
        a.grid(False)
    ax[0].text(cue, 1.05, "合図", color=C["orange"], ha="center", fontsize=8)
    ax[0].text(rew, 1.05, "報酬", color=C["green"], ha="center", fontsize=8)
    ax[-1].set_xlabel("時間"); ax[-1].set_xticks([])
    fig.text(0.02, 0.5, "ドーパミン神経の活動（平常時からの変化）", rotation=90, va="center", fontsize=9)
    fig.subplots_adjust(left=0.08, hspace=0.45)
    save(fig, "fig02_2")

def fig03_1():
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.set_xlim(0, 8); ax.set_ylim(0, 3.6); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 8, 3.6, color="#9A9A9A", zorder=0))
    # 丸は、縦方向の濃淡の画像を円で切り抜いて描く（細い線を重ねる方法では縁に段差が出る）
    r = 0.6; grad = np.linspace(0.35, 0.95, 256).reshape(-1, 1)      # 下が暗く、上が明るい
    for i in range(4):
        for j in range(2):
            x, y = 1 + i * 2, 0.9 + j * 1.8
            top_light = (i + j) % 2 == 0
            g = grad if top_light else grad[::-1]
            im = ax.imshow(g, extent=(x - r, x + r, y - r, y + r), origin="lower", cmap="gray", vmin=0, vmax=1,
                           interpolation="bicubic", zorder=2)
            im.set_clip_path(Circle((x, y), r, transform=ax.transData))
    ax.set_xlim(0, 8); ax.set_ylim(0, 3.6)
    # 2026-12-18 図の下の説明文は削除（本文の図の説明にある）
    save(fig, "fig03_1")

def fig07_1():
    x = np.linspace(-100, 100, 401)
    v = np.where(x >= 0, np.abs(x) ** 0.88, -2.25 * np.abs(x) ** 0.88)
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.plot(x, v, color=C["blue"], lw=2)
    ax.axhline(0, color="black", lw=0.7); ax.axvline(0, color="black", lw=0.7)
    ax.set_xlabel("参照点からの変化（損失 ← → 利得）"); ax.set_ylabel("主観的な価値")
    ax.annotate("参照点", (0, 0), xytext=(18, -60), fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("損失の側は傾きが急\n（損失回避）", (-50, -2.25 * 50 ** 0.88), xytext=(-95, -60), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    ax.annotate("離れるほど傾きがゆるやか\n（感応度の逓減）", (70, 70 ** 0.88), xytext=(20, 75), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", lw=0.7))
    note(ax, 0.02, 0.02, "Tversky & Kahneman (1992) の推定値（指数 0.88、損失回避 2.25）をもとに作図", transform=ax.transAxes, fontsize=7.5, color=C["gray"])
    save(fig, "fig07_1")

def box(ax, x, y, w, h, text, fc, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#555", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.5)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1, color="#333"))

def fig14_1():
    """IAT の手順と推定の考え方。座標は px（横 1408、縦 884、左上が原点）で、キャンバスのデザイン案と同じ配置。"""
    import os
    from figstyle import FIGDIR
    W, H = 1408, 884; ink = "#1F2933"; line = "#52606D"; accent = C["blue"]
    fig = plt.figure(figsize=(W / 200, H / 200)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    pt = lambda px: px * 72 / 200          # px を pt に（200 dpi）
    def card(x, y, w, h, title, lines, align="left", ls="-", ec=line, lw=1.4, tc=ink, first_bold=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", fc="white", ec=ec, lw=lw, ls=ls, zorder=2))
        rows = ([title] if title else []) + lines; lh = 44; y0 = y + h / 2 - lh * (len(rows) - 1) / 2
        tx = x + 24 if align == "left" else x + w / 2
        for i, r in enumerate(rows):
            bold = first_bold and i == 0 and title is not None
            ax.text(tx, y0 + i * lh, r, ha=align if align == "left" else "center", va="center", fontsize=pt(30),
                    fontweight="bold" if bold else "normal", color=tc if bold else ink, zorder=3)
    def seg(x1, y1, x2, y2): ax.plot([x1, x2], [y1, y2], color=line, lw=1.4, solid_capstyle="round", zorder=1)
    def arr(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.22", color=line, lw=1.4, shrinkA=0, shrinkB=0))
    # 線と矢印
    seg(400, 236, 448, 236); seg(400, 428, 448, 428); seg(448, 236, 448, 428); arr(448, 332, 495, 332)
    arr(768, 332, 863, 332)
    seg(1104, 400, 1104, 564); seg(416, 564, 1104, 564); arr(416, 564, 416, 611); arr(1104, 564, 1104, 611)
    # 段階の見出し
    for x, n, t in [(64, "1", "課題（IAT）"), (496, "2", "観測されるもの"), (864, "3", "確率モデル")]:
        ax.text(x, 82, n, fontsize=pt(28), fontweight="bold", color=accent, va="center")
        ax.text(x + 44, 82, t, fontsize=pt(28), fontweight="bold", color=ink, va="center")
    ax.text(64, 122, "A、B はブランド。良い、悪いは語", fontsize=pt(20), color=line, va="center")
    # 箱
    card(64, 152, 336, 168, "組み合わせ 1", ["左キー：A ＋ 良い", "右キー：B ＋ 悪い"])
    card(64, 344, 336, 168, "組み合わせ 2", ["左キー：A ＋ 悪い", "右キー：B ＋ 良い"])
    card(496, 268, 272, 128, None, ["各試行の", "正誤と反応時間"], align="center")
    card(864, 264, 480, 136, "反応の生じ方を表すモデル", ["拡散モデル、多項処理樹モデル"], align="center")
    card(64, 612, 704, 208, "反応に混ざる別の要因", ["全般的な反応の速さ", "課題の切り替えの得手不得手", "速さと正確さのどちらを重視するか"], ls=(0, (4, 3)))
    card(864, 612, 480, 208, "潜在的な連合の強さ", ["観測できない量"], align="center", ec=accent, lw=2.8, tc=accent)
    ax.text(760, 540, "分けて推定する", fontsize=pt(22), color=line, ha="center", va="center")
    fig.savefig(os.path.join(FIGDIR, "fig14_1.png"), dpi=200); plt.close(fig); print("saved fig14_1", W, H)

def fig12_1():
    """図 12.1：選ばれる確率とオッズ、対数オッズ（ロジット）。データを使わない図。2026-12-11 Tetsu の指示"""
    p = np.linspace(0.005, 0.995, 400)
    odds = p / (1 - p); lo = np.log(odds)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.3))
    ax[0].plot(p, odds, color=C["blue"], lw=1.8)
    ax[0].set_ylim(0, 20); ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("選ばれる確率 p"); ax[0].set_ylabel("オッズ  p / (1 − p)")
    ax[0].set_title("(a) オッズ", loc="left")
    ax[1].plot(p, lo, color=C["blue"], lw=1.8)
    ax[1].set_ylim(-5, 5); ax[1].set_xlim(0, 1); ax[1].axhline(0, color="black", lw=0.5)
    ax[1].set_xlabel("選ばれる確率 p"); ax[1].set_ylabel("対数オッズ  log{p / (1 − p)}")
    ax[1].set_title("(b) 対数オッズ（ロジット）", loc="left")
    for a, f in ((ax[0], lambda q: q / (1 - q)), (ax[1], lambda q: np.log(q / (1 - q)))):
        for q in (0.2, 0.5, 0.8):
            y = f(q); a.plot([q], [y], "o", color=C["orange"], ms=4.5, zorder=3)
            a.vlines(q, a.get_ylim()[0], y, color=C["gray"], lw=0.6, ls="--")
    ax[0].annotate("p = 0.5 で 1", (0.5, 1), xytext=(0.12, 6), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=C["gray"], lw=0.6))
    ax[0].annotate("p = 0.8 で 4", (0.8, 4), xytext=(0.45, 11), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=C["gray"], lw=0.6))
    ax[1].annotate("p = 0.2 で −1.39", (0.2, np.log(0.25)), xytext=(0.27, -3.4), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=C["gray"], lw=0.6))
    ax[1].annotate("p = 0.8 で +1.39", (0.8, np.log(4)), xytext=(0.42, 3.6), fontsize=8.5, arrowprops=dict(arrowstyle="-", color=C["gray"], lw=0.6))
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig12_1")

def _net(ax, pos, edges, weak=(), hl=None, ns=230):
    for u, v in edges:
        (x1, y1), (x2, y2) = pos[u], pos[v]
        w = (u, v) in weak or (v, u) in weak
        ax.plot([x1, x2], [y1, y2], color=C["gray"] if w else "#555555", lw=1.0 if w else 1.6,
                ls=(0, (4, 3)) if w else "-", zorder=1)
    hl = hl or {}
    for k, (x, y) in pos.items():
        fc, ec = hl.get(k, ("white", "#333333"))
        ax.scatter([x], [y], s=ns, facecolor=fc, edgecolor=ec, lw=1.3, zorder=3)

def fig23_net():
    # 社会ネットワークの模式図（グラフ、ハブ、橋渡し、まとまり、弱いつながり）と、クラスター係数の説明。2026-12-15 新設
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [2.1, 1]})
    a = ax[0]; a.set_aspect("equal"); a.axis("off"); a.grid(False)
    pos = {"H": (1.9, 2.6)}
    for i in range(6):
        t = np.pi / 2 + i * 2 * np.pi / 6
        pos[f"a{i}"] = (1.9 + 1.15 * np.cos(t), 2.6 + 1.15 * np.sin(t))
    pos["p0"] = (1.9 + 2.0 * np.cos(2 * np.pi / 3), 2.6 + 2.0 * np.sin(2 * np.pi / 3)); pos["p1"] = (1.9 + 2.0 * np.cos(4 * np.pi / 3), 2.6 + 2.0 * np.sin(4 * np.pi / 3))
    for i in range(5):
        t = np.pi + i * 2 * np.pi / 5
        pos[f"b{i}"] = (7.6 + 1.0 * np.cos(t), 2.6 + 1.0 * np.sin(t))
    pos["K"] = (4.75, 2.6)
    E = [("H", f"a{i}") for i in range(6)] + [(f"a{i}", f"a{(i + 1) % 6}") for i in range(6)]
    E += [("H", "p0"), ("H", "p1")]
    E += [(f"b{i}", f"b{j}") for i in range(5) for j in range(i + 1, 5)]
    E += [("a4", "K"), ("K", "b0")]          # a4 は右下、b0 は左端
    weak = {("a4", "K"), ("K", "b0")}
    _net(a, pos, E, weak, {"H": (C["orange"], "#333333"), "K": (C["blue"], "#333333")})
    deg = sum(1 for e in E if "H" in e)
    a.annotate(f"ハブ\n（次数 {deg}）", pos["H"], xytext=(-0.55, 2.6), ha="right", va="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color="#333333", lw=0.7, shrinkB=8))
    a.annotate("橋渡し\n（媒介中心性が高い）", pos["K"], xytext=(4.75, 4.2), ha="center", fontsize=8.5,
               arrowprops=dict(arrowstyle="-", color="#333333", lw=0.7, shrinkB=8))
    a.text(4.75, 1.75, "弱いつながり（破線）", ha="center", fontsize=8, color=C["gray"])
    a.text(7.6, 1.15, "まとまりの強い集団\n（クラスター係数が高い）", ha="center", va="top", fontsize=8.5)
    a.text(3.2, 1.0, "強いつながり（実線）", ha="center", va="top", fontsize=8, color="#555555")
    a.scatter([-1.2], [0.25], s=150, facecolor="white", edgecolor="#333333", lw=1.2)
    a.text(-0.95, 0.25, "点（ノード）＝人", va="center", fontsize=8)
    a.plot([2.2, 2.7], [0.25, 0.25], color="#555555", lw=1.6)
    a.text(2.85, 0.25, "線（エッジ）＝人と人のつながり", va="center", fontsize=8)
    a.set_xlim(-1.9, 8.9); a.set_ylim(0.0, 4.9)
    a.set_title("(a) 人のつながりをグラフで表す", loc="left", fontsize=9)
    b = ax[1]; b.set_aspect("equal"); b.axis("off"); b.grid(False)
    for cx, pairs, lab in [(1.0, [(0, 1), (1, 2), (2, 3), (3, 0)], "知人どうしも知人\n6 組のうち 4 組がつながる\nクラスター係数 0.67"),
                           (3.6, [], "知人どうしは知らない\n\nクラスター係数 0")]:
        P = {"e": (cx, 2.4)}
        for i in range(4):
            t = np.pi / 4 + i * np.pi / 2
            P[i] = (cx + 0.75 * np.cos(t), 2.4 + 0.75 * np.sin(t))
        _net(b, P, [("e", i) for i in range(4)] + pairs, hl={"e": ("#333333", "#333333")}, ns=150)
        b.text(cx, 1.35, lab, ha="center", va="top", fontsize=8)
    b.set_xlim(-0.2, 4.8); b.set_ylim(0.0, 4.9)
    b.set_title("(b) クラスター係数（黒い点から見た値）", loc="left", fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.05)
    save(fig, "fig23_1")


ALL = {"2.2": fig02_1, "12.1": fig12_1, "3.1": fig03_1, "7.1": fig07_1, "14.1": fig14_1, "23.1": fig23_net}
if __name__ == "__main__":
    for k in (sys.argv[1:] or list(ALL)): ALL[k]()
