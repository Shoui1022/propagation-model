"""説明図：境界点 X_dr（直接波 → 反射波）と X_rc（反射波 → 隅切りでの反射）を決める光線（上空図）.

  X_dr = x1 + w2·x1 / (x1 − w3 − C)
      TX から右下ビルの隅切りの下の頂点 (w2, −w3 − C) をかすめる直線が、RX 街路の中心線に届く点
  X_rc = x1 − 2w1 + (w2 + 2w1)(x1 + 2w4) / (x1 − w3 − C)
      左下ビルの壁（TX 街路側）で 1 回、右上ビルの壁（RX 街路側）で 1 回反射するパス（反射 2 回）が、
      右下ビルの同じ頂点をかすめて届かなくなる点。鏡像（−2w1, −x1）から見て頂点をかすめる直線で決まる
出力: figs_archive/説明_境界点を決める光線.png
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
Xdr = w2 * x1 / (x1 - w3 - C)
Xrc = -2 * w1 + (w2 + 2 * w1) * (x1 + 2 * w4) / (x1 - w3 - C)


def main(mirror=False):
    """mirror=True：実際の交差点と同じ左折の向き（左右反転）。建物の呼び名も見た目の位置に合わせて入れ替わり、
    曲面の角で反射するビルは「右上ビル」、光線がかすめる頂点のビルは「左下ビル」になる。梗概用。"""
    setup_jp_font()
    sx = -1.0 if mirror else 1.0
    M = lambda pts: [(sx * x, y) for x, y in pts]
    fig, ax = plt.subplots(figsize=(13, 11) if not mirror else (9.5, 11))
    L, T = -30, 60
    gray = dict(fc="#d0d0d0", ec="#666", lw=1.5)
    c = C_SITE
    ax.add_patch(patches.Polygon(M([(L, -x1 - 8), (-w1, -x1 - 8), (-w1, -w3 - c["C1-"]), (-w1 - c["C1-"], -w3), (L, -w3)]), **gray))
    ax.add_patch(patches.Polygon(M([(w2, -x1 - 8), (T, -x1 - 8), (T, -w3), (w2 + C, -w3), (w2, -w3 - C)]), **gray))
    if mirror:   # 曲面の角（RS モデル、曲率半径 a = C1+）として描く
        a = c["C1+"]; cc = np.array([-w1 - a, w4 + a])
        arc = [tuple(cc + a * np.array([np.cos(t), np.sin(t)])) for t in np.linspace(-np.pi / 2, 0, 30)]
        ax.add_patch(patches.Polygon(M([(L, w4)] + arc + [(-w1, 32), (L, 32)]), **gray))
    else:
        ax.add_patch(patches.Polygon(M([(L, w4), (-w1 - c["C1+"], w4), (-w1, w4 + c["C1+"]), (-w1, 32), (L, 32)]), **gray))
    ax.add_patch(patches.Polygon(M([(w2, w4), (T, w4), (T, 32), (w2, 32)]), **gray))
    tx = np.array([0, -x1]); v = np.array([w2, -w3 - C])
    ax.plot(*tx, "^", color="blue", ms=18, mec="black")
    ax.text(sx * 1.5, -x1, "TX", fontsize=16 if not mirror else 20, color="blue", ha="left" if not mirror else "right")
    ax.plot([0, sx * T], [0, 0], ":", color="#888")
    # X_dr
    ax.plot([tx[0], sx * Xdr], [tx[1], 0], "-", color="#2C3E50", lw=2.2)
    ax.plot(sx * Xdr, 0, "v", color="#2C3E50", ms=15, mec="black")
    ax.text(sx * Xdr, 2, f"$X_{{dr}}$\n{x1 + Xdr:.1f} m", ha="center", va="bottom", fontsize=14 if not mirror else 19, color="#2C3E50")
    # X_rc：TX → 左下ビルの壁 → 右上ビルの壁 → RX、鏡像 (−2w1, −x1)（mirror では左右が入れ替わる）
    I = np.array([-2 * w1, -x1]); RM = np.array([Xrc, 2 * w4])
    t = (-w1 - I[0]) / (RM[0] - I[0]); P1 = I + t * (RM - I)
    t2 = (w4 - P1[1]) / (RM[1] - P1[1]); P2 = P1 + t2 * (RM - P1)
    ax.plot([tx[0], sx * P1[0], sx * P2[0], sx * Xrc], [tx[1], P1[1], P2[1], 0], "-", color="#E67E22", lw=2.2)
    ax.plot([sx * I[0], sx * P1[0]], [I[1], P1[1]], "--", color="#E67E22", lw=1.2, alpha=0.7)
    ax.plot(sx * I[0], I[1], "^", color="#E67E22", ms=13, mec="black", alpha=0.7)
    if mirror:
        ax.text(sx * I[0], I[1] + 3, "TX の鏡像", fontsize=20, color="#E67E22", ha="center")
    else:
        ax.text(I[0] - 1, I[1] + 2, "TX の鏡像\n(−2$w_1$, −$x_1$)", fontsize=12, color="#E67E22", ha="right")
    for pp in (P1, P2):
        ax.plot(sx * pp[0], pp[1], "s", color="#E67E22", ms=9, mec="black")
    ax.plot(sx * Xrc, 0, "v", color="#C0392B", ms=15, mec="black")
    if mirror:   # 隅切り（曲面の角）での反射：TX → 曲面 → X_rs
        from rounded_corner import _reflect_point
        Pt, _ = _reflect_point(tx.astype(float), np.array([Xrc, 0.0]), cc, a)
        ax.plot([0, sx * Pt[0], sx * Xrc], [tx[1], Pt[1], 0], "-", color="#8E44AD", lw=2.2, zorder=5)
        ax.plot(sx * Pt[0], Pt[1], "s", color="#8E44AD", ms=9, mec="black", zorder=6)
        from matplotlib.lines import Line2D
        ax.legend(handles=[Line2D([], [], color="#2C3E50", lw=2.2, label="直接波（$X_{dr}$ を決める）"),
                           Line2D([], [], color="#E67E22", lw=2.2, label="反射波（$X_{rs}$ を決める）"),
                           Line2D([], [], color="#8E44AD", lw=2.2, label="隅切り（曲面）での反射")],
                  loc="lower left", bbox_to_anchor=(0.0, 0.02), fontsize=16, framealpha=1.0)
    lab = "rs" if mirror else "rc"
    ax.text(sx * Xrc, -3, f"$X_{{{lab}}}$\n{x1 + Xrc:.1f} m", ha="center", va="top", fontsize=14 if not mirror else 19, color="#C0392B")
    ax.plot(sx * v[0], v[1], "o", color="red", ms=11, mec="black", zorder=10)
    if mirror:
        ax.annotate("左下ビルの隅切りの頂点\n（2 本ともここをかすめる）", (sx * v[0], v[1]),
                    xytext=(sx * v[0] - 34, v[1] - 16), fontsize=20, arrowprops=dict(arrowstyle="->"))
        ax.text(sx * L - 1, -w3 - 6, "右下ビル", fontsize=20, ha="right", va="top"); ax.text(sx * T + 1, -w3 - 6, "左下ビル", fontsize=20)
        ax.text(sx * L - 1, 28, "右上ビル", fontsize=20, ha="right"); ax.text(sx * T + 1, 28, "左上ビル", fontsize=20)
        ax.text(sx * 40, 9, "RX 街路", fontsize=20, color="#555", ha="center")
        ax.text(1.5, -45, "TX 街路", fontsize=20, color="#555", rotation=90, va="center")
        ax.set_xlim(sx * T, sx * L)
    else:
        ax.annotate("右下ビルの隅切りの頂点 ($w_2$, −$w_3$ − C)\n（2 本ともここをかすめる）", v, xytext=(v[0] + 8, v[1] - 14),
                    fontsize=13, arrowprops=dict(arrowstyle="->"))
        ax.text(L + 1, -x1 + 2, "左下ビル", fontsize=14); ax.text(T - 14, -x1 + 2, "右下ビル", fontsize=14)
        ax.text(L + 1, 28, "左上ビル", fontsize=14); ax.text(T - 14, 28, "右上ビル", fontsize=14)
        ax.set_xlim(L, T)
        ax.set_title("境界点を決める光線：$X_{dr}$（直接波 → 反射波）と $X_{rc}$（反射波 → 隅切りでの反射）", fontsize=16)
    ax.set_ylim(-x1 - 8, 32); ax.set_aspect("equal"); ax.axis("off")
    out = "梗概_上空図_境界点を決める光線_左折.png" if mirror else "説明_境界点を決める光線.png"
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close(fig); print(out)


if __name__ == "__main__":
    main()
    main(mirror=True)
