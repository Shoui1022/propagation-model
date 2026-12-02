"""左上ビルの角を曲面（RS モデル、教科書の発散係数 D^r）にした反射と、反射波・実測の比較。周波数ごとに 1 枚.
曲率半径 a = 3 m（隅切り 3 m と同じ接点）。
出力: figs_archive/切替_曲面の角_反射波と曲面反射_{3p35,15p75}GHz.png
"""
import numpy as np
import _paths
_paths.use_figs_dir(archive=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from raytrace2d import Geometry, trace              # noqa: E402
from rounded_corner import rounded_reflection       # noqa: E402
from chamfer_po import chamfer_reflection           # noqa: E402
from model2d import C_SITE, X1_DEFAULT              # noqa: E402
from model_utils import setup_jp_font               # noqa: E402
from measurements import DATASETS                   # noqa: E402

R = 0.40
D = np.round(np.arange(64.5, 400.01, 0.25), 2)
F0 = 3.35e9


def main():
    setup_jp_font()
    rt = trace(D, F0, R=R, geom=Geometry(C=C_SITE), n_max=6, no_reflect={"C"})["level"]
    r3 = rounded_reflection(D, F0, a=3.0, R=R)["sum"]
    r7 = rounded_reflection(D, F0, a=7.0, R=R)["sum"]
    for lbl, f, data, _ in DATASETS:
        sh = 20 * np.log10(F0 / f)
        refl, c3, c7 = rt + sh, r3 + sh, r7 + sh
        sp = chamfer_reflection(D, f, R=R, finite=False)["max"]
        w = np.where((D > 72) & (refl >= c3))[0]; sw = float(D[w[-1]])
        mdl = np.where(D <= sw, refl, c3)
        fig, ax = plt.subplots(figsize=(11.5, 7.2))
        dm, ym = data[:, 0], -data[:, 1]
        km = (dm >= 60) & (dm <= 400) & (ym >= -160) & (ym <= -70)
        ax.plot(dm[km], ym[km], "o", color="#1F5FA0", ms=5, mfc="none", mew=1.1, ls="none", label=f"実測 [3] {lbl}")
        for y, st, c, wd, name in [(refl, "-", "#E67E22", 2.0, "反射波（TX 街路の壁を経由、正反射）"),
                                   (c3, "-", "#C0392B", 2.4, "曲面の角での反射 a = 3 m")]:
            y = np.where(np.isfinite(y), y, np.nan); y[(y < -160) | (y > -70)] = np.nan
            ax.plot(D, y, st, color=c, lw=wd, label=name)
        ax.axvline(sw, color="#C0392B", lw=1.2, ls="--")
        ax.text(sw * 1.01, -73, f"切り替わり点 {sw:.1f} m", color="#C0392B", fontsize=13, va="top")
        ax.axvline(X1_DEFAULT, color="gray", lw=1, ls=":")
        ax.set_xscale("log"); ax.set_xlim(60, 400); ax.set_ylim(-160, -70)
        ax.set_xlabel("基地局からの距離 $x$ [m]", fontsize=18, labelpad=10)
        ax.set_ylabel("伝搬損失 [dB]", fontsize=18, labelpad=10)
        ax.set_title(f"隅切りの角を曲面にした反射と実測（{lbl}、R = {R}）", fontsize=18, pad=14)
        ax.tick_params(labelsize=14); ax.grid(True, alpha=0.3, which="both")
        ax.legend(fontsize=12, loc="lower left", framealpha=0.95)
        out = f"切替_曲面の角_反射波と曲面反射_{lbl.replace(' GHz', 'GHz').replace('.', 'p')}.png"
        plt.tight_layout(); plt.savefig(out, dpi=150); plt.close(fig)
        print(out, sw)


if __name__ == "__main__":
    main()
