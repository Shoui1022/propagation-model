"""式だけで書いた版 4（region_formulas.model_formula）と、レイトレースの階段、実測。周波数ごとに 1 枚.
出力: figs_archive/モデル版4式_折れ線で連続化_{3p35,15p75}GHz.png
"""
import numpy as np
import _paths
_paths.use_figs_dir(archive=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from region_formulas import model_formula          # noqa: E402
from model_current import current_model_v4         # noqa: E402
from model2d import X1_DEFAULT                     # noqa: E402
from model_utils import setup_jp_font              # noqa: E402
from measurements import DATASETS                  # noqa: E402

D = np.round(np.arange(60, 400.01, 0.25), 2)
NAMES = ["$X_{dr}$", "$X_a$", "$X_b$", "$X_{rc}$"]


def main(A=40.0):
    setup_jp_font()
    for lbl, f, data, _ in DATASETS:
        y, pts = model_formula(D, f, A=A)
        rt = current_model_v4(D, f)["level"]
        Xdr, Xrc = pts[0][0], pts[-1][0]
        dm, ym = data[:, 0], -data[:, 1]
        fig, ax = plt.subplots(figsize=(11.5, 7.2))
        km = (dm >= 60) & (dm <= 400) & (ym >= -160) & (ym <= -70)
        ax.plot(dm[km], ym[km], "o", color="#1F5FA0", ms=5, mfc="none", mew=1.1, ls="none", label=f"実測 [3] {lbl}")
        ax.plot(D, np.where((D > Xdr) & (D <= Xrc), rt, np.nan), "-", color="#E8A49C", lw=1.3, label="レイトレースの支配波（階段、参考）")
        ax.plot(D, np.where(D <= Xdr, y, np.nan), "-", color="#2C3E50", lw=2.4, label="① 直接波領域")
        ax.plot(D, np.where((D >= Xdr) & (D <= Xrc), y, np.nan), "-", color="#E67E22", lw=2.4, label="② 反射波領域（点を直線で結ぶ）")
        ax.plot(D, np.where(D >= Xrc, y, np.nan), "-", color="#C0392B", lw=2.4, label=f"③ 隅切りでの反射・合成の領域（傾き {A:g}）")
        offs = [(8, 6), (-70, -30), (-75, -38), (6, 10)]
        for (x, L), nm, o in zip(pts, NAMES, offs):
            ax.plot(x, L, "o", color="black", ms=7, zorder=10)
            ax.annotate(f"{nm} {x:.1f} m", (x, L), xytext=o, textcoords="offset points", fontsize=12,
                        bbox=dict(fc="white", ec="none", alpha=0.85))
        ax.axvline(X1_DEFAULT, color="gray", lw=1, ls=":")
        ax.set_xscale("log"); ax.set_xlim(60, 400); ax.set_ylim(-160, -70)
        ax.set_xlabel("基地局からの距離 $x$ [m]", fontsize=18, labelpad=10)
        ax.set_ylabel("伝搬損失 [dB]", fontsize=18, labelpad=10)
        ax.set_title(f"式で書いたモデルと実測（{lbl}、R = 0.40、隅切り 3 m）", fontsize=18, pad=14)
        ax.tick_params(labelsize=14); ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=12, loc="lower left", framealpha=0.95)
        sfx = "" if A == 40.0 else f"_傾き{A:g}".replace(".", "p")
        out = f"モデル版4式_折れ線で連続化{sfx}_{lbl.replace(' GHz', 'GHz').replace('.', 'p')}.png"
        plt.tight_layout(); plt.savefig(out, dpi=150); plt.close(fig); print(out)


if __name__ == "__main__":
    main(40.0)
    # 実測（3.35 / 15.75 GHz）に共通の傾きを最小二乗法で当てはめた値（北先生の論文と同じ決め方）
    from region_formulas import fit_far_slope
    main(round(fit_far_slope(), 1))
