"""説明図：境界点の式 X(x_I, y_R) = x1 + x_I + (w2 − x_I)(x1 + y_R)/(x1 − w3 − C) の各記号（上空図、左折の向き）.

例として X_rs（基地局 → 右下ビルの壁 → 左上ビルの壁 → 端末、x_I = −2w1、y_R = 2w4）を描く。
座標：原点は交差点の中心。横位置は RX 街路の向き（図では左）が正、縦位置は上が正。
基地局の鏡像 (x_I, −x1) から左下ビルの隅切りの頂点 (w2, −w3 − C) をかすめる直線が、
端末の鏡像の高さ y_R に届く横位置が X_h。道に沿った距離は x = x1 + X_h。
出力: figs_archive/説明_境界点の式の記号_左折.png
"""
import numpy as np
import _paths
_paths.use_figs_dir(archive=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.patches as patches     # noqa: E402
from model_utils import setup_jp_font     # noqa: E402
from model2d import W1_DEFAULT as w1, W2_DEFAULT as w2, W3_DEFAULT as w3, W4_DEFAULT as w4, X1_DEFAULT as x1, C_SITE  # noqa: E402

C = C_SITE["C2-"]
a = C_SITE["C1+"]
xI, yR = -2 * w1, 2 * w4
Xh = xI + (w2 - xI) * (x1 + yR) / (x1 - w3 - C)
P = lambda x, y: (-x, y)                    # 計算の座標 → 図の座標（左右反転：RX 街路が左）
ORANGE, GRAY, DIM = "#E67E22", "#d0d0d0", "#1F5FA0"


def dim(ax, p, q, text, off=(0, 0), color=DIM, fs=17, ha="center", va="center", rot=0):
    ax.annotate("", P(*q), P(*p), arrowprops=dict(arrowstyle="<->", color=color, lw=1.6, shrinkA=0, shrinkB=0))
    mx, my = P((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    ax.text(mx + off[0], my + off[1], text, color=color, fontsize=fs, ha=ha, va=va, rotation=rot,
            bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5))


def main():
    setup_jp_font()
    fig, ax = plt.subplots(figsize=(12, 13.5))
    L, T, TOP = -30, 48, 44
    g = dict(fc=GRAY, ec="#666", lw=1.5)
    c = C_SITE
    poly = lambda pts: ax.add_patch(patches.Polygon([P(*q) for q in pts], **g))
    poly([(T, -x1 - 6), (w2, -x1 - 6), (w2, -w3 - C), (w2 + C, -w3), (T, -w3)])                    # 左下ビル
    poly([(L, -x1 - 6), (-w1, -x1 - 6), (-w1, -w3 - c["C1-"]), (-w1 - c["C1-"], -w3), (L, -w3)])    # 右下ビル
    cc = np.array([-w1 - a, w4 + a])
    arc = [tuple(cc + a * np.array([np.cos(t), np.sin(t)])) for t in np.linspace(-np.pi / 2, 0, 30)]
    poly([(L, w4)] + arc + [(-w1, TOP), (L, TOP)])                                                  # 右上ビル（曲面の角）
    poly([(w2, w4), (T, w4), (T, TOP), (w2, TOP)])                                                  # 左上ビル
    for txt, (x, y), ha in [("左下ビル", (T - 1, -w3 - 8), "left"), ("右下ビル", (L + 1, -w3 - 8), "right"),
                            ("右上ビル", (L + 1, TOP - 3), "right"), ("左上ビル", (T - 1, TOP - 3), "left")]:
        ax.text(*P(x, y), txt, fontsize=18, ha=ha, va="top")

    # 中心線と原点
    ax.plot(*zip(P(0, -x1 - 6), P(0, w4)), ":", color="#999", lw=1)
    ax.plot(*zip(P(-w1, 0), P(T, 0)), ":", color="#999", lw=1)
    ax.plot(*P(0, 0), "o", color="black", ms=7, zorder=10)
    ax.text(*P(-1.0, 1.2), "原点（交差点の中心）", fontsize=14, ha="left", va="bottom")
    ax.annotate("", P(10, -9), P(1, -9), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(*P(5.5, -9.8), "横位置 +", fontsize=13, ha="center", va="top")
    ax.annotate("", P(1, -0.5), P(1, -9), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(*P(0.4, -5), "縦位置 +", fontsize=13, ha="left", va="center")

    # 基地局・鏡像・端末・端末の鏡像
    tx, img, rx, rxi, v = (0, -x1), (xI, -x1), (Xh, 0), (Xh, yR), (w2, -w3 - C)
    ax.plot(*P(*tx), "^", color="blue", ms=20, mec="black", zorder=10)
    ax.text(*P(1.2, -x1 + 1), "基地局 TX", color="blue", fontsize=17, ha="right", va="bottom")
    ax.plot(*P(*img), "^", color=ORANGE, ms=18, mec="black", alpha=0.8, zorder=10)
    ax.text(*P(xI - 0.6, -x1 + 2), "基地局の鏡像\n($x_I$, −$x_1$)", color=ORANGE, fontsize=15, ha="left", va="bottom")
    ax.plot(*P(*rx), "v", color="#C0392B", ms=18, mec="black", zorder=10)
    ax.text(*P(Xh, -1.5), "端末", color="#C0392B", fontsize=17, ha="center", va="top")
    ax.plot(*P(*rxi), "v", color="#C0392B", ms=16, mec="black", alpha=0.6, zorder=10)
    ax.text(*P(Xh + 1.2, yR + 1.2), "端末の鏡像\n($X_h$, $y_R$)", color="#C0392B", fontsize=15, ha="right", va="bottom")
    ax.plot(*P(*v), "o", color="red", ms=12, mec="black", zorder=11)
    ax.annotate("左下ビルの隅切りの頂点\n($w_2$, −$w_3$ − $C$)", P(*v), xytext=P(w2 + 16, -w3 - C - 12),
                fontsize=15, ha="center", arrowprops=dict(arrowstyle="->", lw=1.2), zorder=12)

    # 鏡像の直線（頂点をかすめる）と実際の反射のパス
    ax.plot(*zip(P(*img), P(*rxi)), "--", color=ORANGE, lw=1.6, alpha=0.9)
    t1 = (-w1 - xI) / (Xh - xI); p1 = (-w1, -x1 + t1 * (yR + x1))
    t2 = (w4 - (-x1)) / (yR + x1); p2 = (xI + t2 * (Xh - xI), w4)
    ax.plot(*zip(P(*tx), P(*p1), P(*p2), P(*rx)), "-", color=ORANGE, lw=2.6)
    for q in (p1, p2):
        ax.plot(*P(*q), "s", color=ORANGE, ms=10, mec="black", zorder=10)

    # 寸法
    dim(ax, (0, -58), (w2, -58), "$w_2$", off=(0, 1.4))
    dim(ax, (0, -58), (-w1, -58), "$w_1$", off=(0, 1.4))
    dim(ax, (0, -x1 - 3), (xI, -x1 - 3), "$x_I$ = −2$w_1$（原点から鏡像まで）", off=(0, -2.2), fs=14)
    dim(ax, (36, 0), (36, -w3), "$w_3$", off=(1.6, 0))
    dim(ax, (36, 0), (36, w4), "$w_4$", off=(1.6, 0))
    dim(ax, (w2 + 2.2, -w3), (w2 + 2.2, -w3 - C), "$C$", off=(-1.8, -0.2), fs=15)
    dim(ax, (Xh - 3.5, 0), (Xh - 3.5, yR), "$y_R$ = 2$w_4$", off=(-0.3, 4.5), fs=15, ha="left")
    xa, xb, xc = -16.5, -21.0, -25.5
    dim(ax, (xa, -x1), (xa, 0), "$x_1$", off=(0, -8), fs=17)
    dim(ax, (xb, -x1), (xb, -w3 - C), "$x_1$ − $w_3$ − $C$", off=(0, -3), fs=15, rot=90)
    dim(ax, (xc, -x1), (xc, yR), "$x_1$ + $y_R$", off=(0, 8), fs=15, rot=90)
    for yy in (-x1, 0, -w3 - C, yR):
        ax.plot(*zip(P(-w1 if yy != -x1 else xI, yy), P(xc - 0.8, yy)), ":", color=DIM, lw=1)
    dim(ax, (0, 4.5), (Xh, 4.5), "$X_h$（交差点の中心から端末までの横位置）", off=(0, 1.6), fs=15, color="#C0392B")

    ax.set_xlim(*sorted(P(T, 0)[0:1] + P(L, 0)[0:1]))
    ax.set_ylim(-x1 - 6, TOP)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("境界点の式の記号（例：$X_{rs}$）\n"
                 "$X_h$ = $x_I$ + ($w_2$ − $x_I$)($x_1$ + $y_R$) / ($x_1$ − $w_3$ − $C$)，"
                 "　道に沿った距離 $x$ = $x_1$ + $X_h$", fontsize=17, pad=12)
    plt.tight_layout(); plt.savefig("説明_境界点の式の記号_左折.png", dpi=150); plt.close(fig)
    print("説明_境界点の式の記号_左折.png", f"X_rs = {x1 + Xh:.2f} m")


if __name__ == "__main__":
    main()
