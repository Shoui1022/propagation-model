# -*- coding: utf-8 -*-
"""共通ユーティリティ：m の切替、日本語フォント、連結モデルの評価

定数の一元管理について (2026-07-26 整理)
---------------------------------------
T_DIFFRACT (回折波領域の傾き) と R_DEFAULT (反射係数の既定値) は
model2d.py で定義し、ここでは re-export するだけにしている。
以前は model_utils 側に T_DIFFRACT = 40.0 を別途書いていた一方で
model2d/model3d_simple の level10 には 33 が直書きされており、
同じ「回折波領域の傾き」が 2 か所で違う値を持っていた。
"""
import os
import numpy as np
import matplotlib as mpl
import matplotlib.font_manager as fm
from model3d_simple import run_model_3d
from model2d import T_DIFFRACT, R_DEFAULT, N_REFL_MAX   # 40.0, 0.47, 4
from model2d import W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT

__all__ = ["T_DIFFRACT", "R_DEFAULT", "F_THRESHOLD", "select_m",
           "xrd_regression", "xrd_of_f",
           "switch_frequencies", "crossing_t2", "setup_jp_font", "final_model"]

# =====================================================================
# m (= t2 として採用する反射回数) の決定
# =====================================================================
# 【基準】t2 は反射波 PWL と UTD 回折波の交点である。実装ではその交点に
#   **いちばん近い反射点 d_m** を t2 として採用する（最近傍への丸め）。
#   したがって m が n から n+1 に変わるのは、交点が d_n と d_{n+1} の
#   「中点」を越えたときである。これが本研究で使ってきた基準であり、
#   2026-07-27 に本人に確認して明文化した。
#
# 【以前の実装との違い】
#   以前は F_THRESHOLD = 13 GHz を直書きし、m は 3 か 4 の 2 通りだけだった。
#   13 GHz は上の中点基準を **R = 0.40** で計算した値である（再現済み。
#   交点が d3-d4 の中点に一致するのは R=0.40 で 13.08 GHz）。
#   しかし梗概・ポスターの採用値は R = 0.47 であり、R を更新したときに
#   閾値を計算し直していなかった。また 2〜40 GHz を見渡すと d4-d5 の
#   区間にも入るため、2 通りでは足りない。
#
# 【現在の実装】閾値を直書きせず、毎回 d_n との距離を比べて最近傍を選ぶ。
#   R や幾何を変えても自動的に正しい m が出る。参考までに R = 0.47・
#   基準幾何での切替周波数は次のとおり（switch_frequencies() で再計算できる）。
#
#       ～ 1.23 GHz      m = 2
#       1.23 ～  4.23 GHz  m = 3
#       4.23 ～ 16.42 GHz  m = 4
#       16.42 ～ 67.81 GHz  m = 5
#       67.81 GHz ～       m = 6
#
#   実測 2 周波数は 3.35 GHz -> m = 3、15.75 GHz -> m = 4 となり、
#   従来の 13 GHz 閾値と同じ割り当てになる（結果は変わらない）。
#   28 GHz は従来 m = 4 だったが、正しくは m = 5 である。
#
# 【注意】この丸め自体をやめて t2 に交点をそのまま使う選択肢もある
#   （final_model(..., t2_mode="crossing")）。その場合 m は不要になる。
#   詳細は notes/t2_現状整理.md を参照。

# 旧実装の閾値。参照している箇所が残っている場合のために残すが、
# select_m はもう使っていない。R = 0.40 での中点基準の値である。
F_THRESHOLD = 13e9

_M_CACHE = {}


def switch_frequencies(R=R_DEFAULT, n_max=8, f_lo=0.5e9, f_hi=400e9, **geom):
    """m が n から n+1 に切り替わる周波数の一覧 {n: f [Hz]} を返す。

    交点が d_n と d_{n+1} の中点に一致する周波数を数値的に解く。
    f_lo〜f_hi の範囲に解がない n は含めない。
    """
    from scipy.optimize import brentq
    g = dict(x1=geom.get("x1", 64.0), w2=geom.get("w2", 5.5),
             w3=geom.get("w3", W3_DEFAULT), w4=geom.get("w4", W4_DEFAULT),
             h_tx=geom.get("h_tx", 2.5), h_rx=geom.get("h_rx", 1.7))
    w1 = geom.get("w1", 5.5)
    xs = [_refl_point(1e10, n, R, g["x1"], g["w2"], g["w3"], g["w4"],
                      g["h_tx"], g["h_rx"])[0] for n in range(n_max + 2)]
    out = {}
    lo, hi = np.log10(f_lo / 1e10), np.log10(f_hi / 1e10)
    for n in range(1, n_max + 1):
        mid = (xs[n] + xs[n + 1]) / 2.0

        def diff(lg):
            return crossing_t2(1e10 * 10**lg, R=R, w1=w1, **g) - mid

        try:
            if diff(lo) * diff(hi) > 0:
                continue
            out[n] = 1e10 * 10 ** brentq(diff, lo, hi, xtol=1e-8)
        except (ValueError, RuntimeError):
            continue
    return out


def select_m(f, R=R_DEFAULT, h_tx=2.5, h_rx=1.7, x1=X1_DEFAULT,
             w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT):
    """交点にいちばん近い反射点の番号 m を返す（中点基準）。

    閾値は使わない。R や幾何を変えても正しい m が出る。
    """
    key = (round(f, 3), R, h_tx, h_rx, x1, w1, w2, w3, w4)
    if key in _M_CACHE:
        return _M_CACHE[key]
    xc = crossing_t2(f, R=R, h_tx=h_tx, h_rx=h_rx, x1=x1,
                     w1=w1, w2=w2, w3=w3, w4=w4)
    xs = np.array([_refl_point(f, n, R, x1, w2, w3, w4, h_tx, h_rx)[0]
                   for n in range(N_REFL_EXT + 1)])
    if np.isnan(xc):
        m = int(np.clip(N_REFL_MAX, 0, len(xs) - 1))
    else:
        m = int(np.argmin(np.abs(xs - xc)))
    _M_CACHE[key] = m
    return m


# =====================================================================
# 日本語フォント
# =====================================================================
def setup_jp_font():
    candidates = ["MS Gothic", "Yu Gothic", "Meiryo",
                  "Noto Sans CJK JP", "Hiragino Sans", "IPAGothic"]
    available = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for c in candidates:
        if c in available:
            chosen = c
            break
    if chosen is None:
        for f in fm.fontManager.ttflist:
            if "NotoSansCJK" in (f.fname or "") or "noto" in (f.name or "").lower():
                chosen = f.name
                break
    if chosen is None:
        path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            chosen = "Noto Sans CJK JP"
    mpl.rcParams["font.family"] = chosen or "DejaVu Sans"
    mpl.rcParams["axes.unicode_minus"] = False
    return chosen


# =====================================================================
# t2 を交点として求める（丸めなし）
# =====================================================================
# 反射波 PWL と UTD 回折波のレベル差
#     Δ(x, f) = L_ref(x, f) − L_dif(x, f)
# が 0 になる位置が、モデルの前提（損失最小の波が支配的）から出る t2 である。
# 反射波領域の式は折れ線なので d_n の間でも値を返せる。したがって t2 を
# 反射点に丸める必要はない。詳細は notes/t2_現状整理.md を参照。
N_REFL_EXT = 18   # 交点が遠方に出る条件でも拾えるよう PWL を延長する

def _refl_point(f, n, R, x1, w2, w3, w4, h_tx, h_rx):
    """n 回反射波の最大到達位置 (x, レベル [dB])。model3d_simple と同じ式。"""
    lam = 3e8 / f
    dh = h_tx - h_rx
    x2 = (w2 * x1) / (x1 - w3)
    p = (x2 * w4) / x1
    q = (w3 * x2) / x1
    x2d = np.sqrt(x1**2 + ((w2 * x1) / (x1 - w3))**2)
    r = (x2d * w4) / x1
    s = (w3 * x2d) / x1
    if n % 2 == 1:
        xa = x2 + (n + 1) * p + (n - 1) * q
        xd = x2d + (n + 1) * r + (n - 1) * s
    else:
        xa = x2 + n * p + n * q
        xd = x2d + n * r + n * s
    return xa + x1, 20 * np.log10((lam * R**n) / (4 * np.pi * np.sqrt(dh**2 + xd**2)))


def crossing_t2(f, R=R_DEFAULT, h_tx=2.5, h_rx=1.7, x1=X1_DEFAULT,
                w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT):
    """Δ(x, f) = 0 を解いて t2 [m] を返す。見つからなければ nan。"""
    rp = np.array([_refl_point(f, n, R, x1, w2, w3, w4, h_tx, h_rx)
                   for n in range(N_REFL_EXT + 1)])
    r = run_model_3d(w1=w1, w2=w2, w3=w3, w4=w4,
                     h_tx=h_tx, h_rx=h_rx, f=f, R=R, x1=x1, x5_max=2000)
    xs = np.linspace(rp[1, 0], rp[-1, 0], 40001)
    delta = (np.interp(xs, rp[:, 0], rp[:, 1])
             - np.interp(xs, r["x_axis"], r["diff_level9"]))
    i = np.where(delta <= 0.0)[0]
    return float(xs[i[0]]) if len(i) else float("nan")


# =====================================================================
# X_rd（= t2）の周波数回帰式
# =====================================================================
# 根拠（analyze_t2.py で検証済み）
#   反射波は周波数の −20 dB/decade、UTD 回折波は −30 dB/decade で下がるので、
#   レベル差 Δ(x, f) = L_ref − L_dif は周波数によらず形を保ったまま
#   +10·log10(f) だけ平行移動する。交点 Δ = 0 の近くで Δ をほぼ直線とみなすと
#       X_rd(f) = X_rd(f0) + b·log10(f / f0),   b = 10 / |dΔ/dx|
#   となり、b は幾何と R だけで決まる。したがって log10 f の 1 次式で書ける。
# 当てはめ
#   2〜40 GHz を対数で 25 点に分け、crossing_t2 の交点に最小二乗で当てる。
#   2〜40 GHz は発表資料の掃引と同じ範囲（SHF 帯を含む）。
#   既定の寸法・R = 0.47 では X_rd = 79.695 + 4.543·log10(f/3.35 GHz) [m]、
#   交点との差は最大 0.08 m。
XRD_F_REF = 3.35e9
XRD_F_RANGE = (2e9, 40e9)
XRD_N_FIT = 25
_XRD_CACHE = {}


def xrd_regression(R=R_DEFAULT, h_tx=2.5, h_rx=1.7, x1=X1_DEFAULT,
                   w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT,
                   f_ref=XRD_F_REF, f_range=XRD_F_RANGE, n_fit=XRD_N_FIT):
    """X_rd(f) = a + b·log10(f/f_ref) の (a, b) を返す（交点への最小二乗）。"""
    key = (R, h_tx, h_rx, x1, w1, w2, w3, w4, f_ref, f_range, n_fit)
    if key in _XRD_CACHE:
        return _XRD_CACHE[key]
    fs = np.logspace(np.log10(f_range[0]), np.log10(f_range[1]), n_fit)
    xc = np.array([crossing_t2(f, R=R, h_tx=h_tx, h_rx=h_rx, x1=x1,
                               w1=w1, w2=w2, w3=w3, w4=w4) for f in fs])
    ok = np.isfinite(xc)
    b, a = np.polyfit(np.log10(fs[ok] / f_ref), xc[ok], 1)
    _XRD_CACHE[key] = (float(a), float(b))
    return _XRD_CACHE[key]


def xrd_of_f(f, R=R_DEFAULT, f_ref=XRD_F_REF, **geom):
    """回帰式による X_rd [m]。"""
    a, b = xrd_regression(R=R, f_ref=f_ref, **geom)
    return a + b * np.log10(f / f_ref)


# =====================================================================
# 連結モデルの評価
# =====================================================================
def final_model(d_arr, f, h_tx=2.5, h_rx=1.7, x1=X1_DEFAULT,
                w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT, R=R_DEFAULT,
                t2_mode="snap", m_fixed=None):
    """連結モデル：直接波・反射波・回折波を距離 d_arr [m] で評価する。

    引数
        d_arr : 基地局からの距離の配列 [m]
        f     : 周波数 [Hz]
        R     : 反射係数（既定 0.47 = 文献[2]）
        t2_mode :
            "snap"     … 現行。t2 を反射点 d_m に丸める（m は select_m で決まる）
            "crossing" … 丸めなし。t2 = Δ=0 の交点。閾値も m も使わない
            "regression" … t2 = 周波数の回帰式 xrd_of_f(f)。交点を log10 f の
                         1 次式で表したもの（周波数とともに連続的に奥へ動く）
        m_fixed : m を指定した値に固定する（例 m_fixed=3 で常に t2 = d3）。
            梗概の記述「t2 = d3」を再現したいときに使う。t2_mode="snap" のときのみ有効。

    戻り値
        out : 伝搬損失 [dB]（受信レベル基準の負値）
        d1  : 直接波→反射波の境界 t1 (= d0)
        d2  : 反射波→回折波の境界 t2 (= d_m)
        rp  : 反射点 (x, L) の配列 n = 0..N_REFL_EXT（延長版）
        m   : 採用した反射回数
    """
    r = run_model_3d(w1=w1, w2=w2, w3=w3, w4=w4,
                     h_tx=h_tx, h_rx=h_rx, f=f, R=R, x1=x1)
    # 反射点は d_0 .. d_N_REFL_EXT まで延長して持つ。
    # run_model_3d が返すのは n=0..4 までだが、高い周波数では交点が
    # d5 や d6 まで動くため、m がそこまで取れるようにしておく必要がある。
    rp = np.array([_refl_point(f, n, R, x1, w2, w3, w4, h_tx, h_rx)
                   for n in range(N_REFL_EXT + 1)])
    d1 = r["refl_line_x0"]
    if t2_mode in ("crossing", "regression"):
        m = None
        g = dict(h_tx=h_tx, h_rx=h_rx, x1=x1, w1=w1, w2=w2, w3=w3, w4=w4)
        if t2_mode == "crossing":
            d2 = crossing_t2(f, R=R, **g)
        else:
            d2 = float(xrd_of_f(f, R=R, **g))
        L_d2 = float(np.interp(d2, rp[:, 0], rp[:, 1]))
    elif t2_mode == "snap":
        if m_fixed is not None:
            m = int(m_fixed)
        else:
            m = select_m(f, R=R, h_tx=h_tx, h_rx=h_rx, x1=x1,
                         w1=w1, w2=w2, w3=w3, w4=w4)
        d2 = rp[m, 0]
        L_d2 = rp[m, 1]
    else:
        raise ValueError('t2_mode は "snap" / "crossing" / "regression"')
    dh = h_tx - h_rx
    lamda = 3e8 / f
    out = np.zeros_like(d_arr, dtype=float)
    for i, dd in enumerate(d_arr):
        if dd <= d1:                                   # 直接波領域
            r_tot = np.sqrt(dd**2 + dh**2)
            out[i] = 20*np.log10(lamda / (4*np.pi*r_tot))
        elif dd <= d2:                                 # 反射波領域（PWL）
            if m is None:
                out[i] = np.interp(dd, rp[:, 0], rp[:, 1])
            else:
                out[i] = np.interp(dd, rp[:m+1, 0], rp[:m+1, 1])
        else:                                          # 回折波領域
            out[i] = -T_DIFFRACT * np.log10(dd / d2) + L_d2
    return out, d1, d2, rp, m
