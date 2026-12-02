"""後期セミナー梗概の図（前期の梗概の体裁：右上に条件の枠。色付き）。1 枚に 1 グラフ.

出力（figs_archive/）:
  梗概_切り替わり_反射波と曲面の角.png     反射波と曲面の角（a = 3 m）での反射、切り替わり点 X_rc（3.35 GHz）
  梗概_RX街路幅による影響.png             RX 街路の幅 20 / 35 / 50 m
  梗概_基地局位置による影響.png           基地局から交差点までの距離 x1 = 40 / 64 / 100 m
  梗概_実測データとの比較_{3p35,15p75}GHz.png  提案モデルと実測（周波数ごと、領域を色分け）
"""
import numpy as np
import _paths
_paths.use_figs_dir(archive=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from region_formulas import model_formula_geom, fit_far_slope       # noqa: E402
from raytrace2d import Geometry, trace                              # noqa: E402
from rounded_corner import rounded_reflection                       # noqa: E402
from model2d import C_SITE                                          # noqa: E402
from model_utils import setup_jp_font                               # noqa: E402
from measurements import DATASETS                                   # noqa: E402

D = np.round(np.arange(50, 400.01, 0.25), 2)
R = 0.40
LS = ["-", "--", ":"]
COLS = ["#1F77B4", "#C0392B", "#2CA02C"]
MEAS = "#1F5FA0"


def frame(title, box):
    fig, ax = plt.subplots(figsize=(7.0, 4.9))
    ax.set_xscale("log"); ax.set_xlim(50, 400); ax.set_ylim(-150, -70)
    ax.set_xlabel("$x$ [m]", fontsize=16)
    ax.set_ylabel("伝搬損失（×−1）[dB]", fontsize=15)
    ax.set_title(title, fontsize=17)
    ax.tick_params(labelsize=12); ax.grid(True, alpha=0.3, which="both")
    ax.text(0.97, 0.95, box, transform=ax.transAxes, ha="right", va="top", fontsize=13, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1.2))
    return fig, ax


def save(fig, ax, name, legend_loc="lower left"):
    ax.legend(fontsize=11, loc=legend_loc, framealpha=1.0, edgecolor="black")
    plt.tight_layout(); plt.savefig(name, dpi=200); plt.close(fig); print(name)


def fig_switch(f=3.35e9):
    fig, ax = frame("反射波と隅切り（曲面の角）での反射", f"R = {R:.2f}\n{f / 1e9:g} GHz")
    rt = trace(D, f, R=R, geom=Geometry(C=C_SITE), n_max=6, no_reflect={"C"})["level"]
    rc = rounded_reflection(D, f, a=3.0, R=R)["sum"]
    w = np.where((D > 72) & (rt >= rc))[0]; sw = float(D[w[-1]])
    dm, ym = DATASETS[0][2][:, 0], -DATASETS[0][2][:, 1]
    k = (dm >= 50) & (dm <= 400)
    ax.plot(dm[k], ym[k], "o", mfc="none", mec=MEAS, ms=5, mew=0.9, label="実測 3.35 GHz")
    ax.plot(D, np.where(np.isfinite(rt), rt, np.nan), "-", color="#E67E22", lw=1.6, label="反射波（壁での正反射）")
    ax.plot(D, np.where(np.isfinite(rc), rc, np.nan), "-", color="#C0392B", lw=2.0, label="隅切り（曲面の角）での反射（a = 3 m）")
    ax.axvline(sw, color="#C0392B", lw=1.0, ls="--")
    ax.text(sw * 1.02, -73, f"$X_{{rs}}$ = {sw:.1f} m", fontsize=12, va="top", color="#C0392B")
    save(fig, ax, "梗概_切り替わり_反射波と曲面の角.png")


def fig_sweep(kind, A, f=3.35e9):
    if kind == "width":
        fig, ax = frame("RX 街路幅（$w_3 + w_4$）の影響", f"R = {R:.2f}\n{f / 1e9:g} GHz")
        cases = [(dict(w3=W / 2, w4=W / 2), f"RX 街路幅 = {W:g} m") for W in (20.0, 35.0, 50.0)]
        name = "梗概_RX街路幅による影響.png"
    else:
        fig, ax = frame("基地局-交差点間距離（$x_1$）の影響", f"R = {R:.2f}\n{f / 1e9:g} GHz")
        cases = [(dict(x1=x1), f"基地局-交差点間距離 = {x1:g} m") for x1 in (40.0, 64.0, 100.0)]
        name = "梗概_基地局位置による影響.png"
    for (kw, lab), ls, col in zip(cases, LS, COLS):
        y, pts = model_formula_geom(D, f, A, R=R, **kw)
        ax.plot(D, y, ls, color=col, lw=1.8, label=lab)
    save(fig, ax, name)


def fig_measured(A):
    """周波数ごとに 1 枚。① 直接波領域・② 反射波領域・③ 合成波領域を色分けし、境界点 X_dr・X_rs に点を打つ。"""
    for lbl, f, data, _ in DATASETS:
        fig, ax = frame(f"実測データとの比較（{lbl}）", f"R = {R:.2f}\nA = {A:g}")
        y, pts = model_formula_geom(D, f, A, R=R)
        Xdr, Xrs = pts[0][0], pts[-1][0]
        dm, ym = data[:, 0], -data[:, 1]
        k = (dm >= 50) & (dm <= 400)
        ax.plot(dm[k], ym[k], "o", mfc="none", mec=MEAS, ms=5, mew=0.9, ls="none", label=f"実測 {lbl}")
        ax.plot(D, np.where(D <= Xdr, y, np.nan), "-", color="#2C3E50", lw=2.0, label="① 直接波領域")
        ax.plot(D, np.where((D >= Xdr) & (D <= Xrs), y, np.nan), "-", color="#E67E22", lw=2.0, label="② 反射波領域")
        ax.plot(D, np.where(D >= Xrs, y, np.nan), "-", color="#C0392B", lw=2.0, label="③ 合成波領域")
        for (x, L), nm, o in ((pts[0], "dr", (6, 6)), (pts[-1], "rs", (4, 10))):
            ax.plot(x, L, "o", color="black", ms=6, zorder=10)
            ax.annotate(f"$X_{{{nm}}}$", (x, L), xytext=o, textcoords="offset points", fontsize=13, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
        save(fig, ax, f"梗概_実測データとの比較_{lbl.replace(' GHz', 'GHz').replace('.', 'p')}.png")


def main():
    setup_jp_font()
    A = round(fit_far_slope(), 1)
    fig_switch()
    fig_sweep("width", A)
    fig_sweep("x1", A)
    fig_measured(A)


if __name__ == "__main__":
    main()
