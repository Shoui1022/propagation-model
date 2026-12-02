"""
=========================================================================
model3d_simple.py  ―  簡易な高さ(3D) モデル
=========================================================================
役割:
  2D モデル (model2d.py) に、送信高 h_tx と受信高 h_rx を導入する。

考え方 (幾何的経路展開):
  各波の水平経路長 D_2D を、高さ差 dh = h_tx - h_rx を使って
        D_3D = sqrt(dh^2 + D_2D^2)
  と「展開」する (三平方の定理)。
  - 直接波 / 反射波 : tx-rx 全体を展開
  - 回折波         : tx→edge→rx 全体を展開し、元の比で 2 つに分け直す

性質:
  dh = 0 (h_tx == h_rx) のとき、結果は 2D と機械精度で一致する。
  これを「壊れていない」ことの簡易テスト指標として使える。

注意:
  回折係数 d1〜d4 は model2d から借りる。簡易版では sinβ0 = 1 のまま
  使っている (本来 3D ではβ0 が 90° から外れる)。これは厳密 3D 版で
  修正する予定。

angle_set:
  NEW (デフォルト) を物理的な基準として使う。φ・φ' は垂直エッジ上で
  測る量で、2D→3D で値が変わらないため、3D 化でもそのまま流用できる。
"""
# ===== ライブラリと再利用する関数の読み込み ===========================
import numpy as np
from numpy.lib.scimath import arccos as cacos                   # 複素対応 arccos
from model2d import (d1, d2, d3, d4, N_REFL_MAX,                # 回折係数の 4 項 と 定数を再利用
                     T_DIFFRACT, R_DEFAULT,
                     W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT)                     # 40 dB/decade, R=0.47


def run_model_3d(w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT,   # 道幅 [m]（実測環境）
                 f=8.45e9,                                       # 周波数 [Hz]
                 R=R_DEFAULT,                                    # 反射係数 (既定 0.47 = 文献[2])
                 x1=X1_DEFAULT,                                  # 送信点 → 交差点 [m]
                 h_tx=2.5,                                       # 送信高 (基地局高) [m]
                 h_rx=1.7,                                       # 受信高 (端末高) [m]
                 x5_max=1000,                                    # 受信点を何 m まで動かすか
                 dx=1.0,                                         # 受信点の刻み [m]（既定 1 m は従来どおり）
                 angle_set="NEW"):                               # 角度式 ("OLD" or "NEW")
    """
    使い方 (例):
        res = run_model_3d(h_tx=10, h_rx=1.7)     # 基地局高 10 m
        res = run_model_3d(h_tx=2.5, h_rx=2.5)    # dh=0 → 2D と一致
        res["direct_level"][99]                    # x5 = 100 m の直接波の損失 [dB]
    """
    # --- 物理定数 -----------------------------------------------------
    c = 3e8                                                      # 光速 [m/s]
    lamda = c / f                                                # 波長 λ
    k = 2.0 * np.pi / lamda                                      # 波数 k
    dh = h_tx - h_rx                                             # 送受信の高さ差 [m]

    # --- 高さ展開のための小道具 -------------------------------------
    def unfold(D2d):
        """水平距離 D_2D を 3D 経路長へ展開 (三平方の定理)"""
        return np.sqrt(dh**2 + D2d**2)

    # ================================================================
    # 反射 5 点 (各経路長を unfold で 3D 化してから損失を計算)
    # ================================================================
    x2  = (w2*x1)/(x1 - w3)
    p   = (x2*w4)/x1
    q   = (w3*x2)/x1
    x2d = np.sqrt(x1**2 + ((w2*x1)/(x1 - w3))**2)
    r   = (x2d*w4)/x1
    s   = (x2d*w3)/x1

    x_arr     = np.zeros(N_REFL_MAX + 1)
    xd_arr    = np.zeros(N_REFL_MAX + 1)
    gain_refl = np.zeros(N_REFL_MAX + 1)

    # index 0..4 : 0〜4 回反射 を 1 本のループで扱う
    # n=0 を偶数式に代入すると x_arr[0]=x2, xd_arr[0]=x2d, gain_refl[0] は
    # 20·log10(λ/(4π·unfold(x2d))) となり、直接波が LoS 端 x=x2 へ届くときの
    # 3D 展開後の値 (= direct_level(x2) at 3D) と自然に一致する。
    refl_points = []
    for n_refl in range(0, N_REFL_MAX + 1):
        if n_refl % 2 == 1:                                      # 奇数回反射
            x_arr[n_refl]  = x2  + (n_refl + 1)*p + (n_refl - 1)*q
            xd_arr[n_refl] = x2d + (n_refl + 1)*r + (n_refl - 1)*s
        else:                                                    # 偶数回反射
            x_arr[n_refl]  = x2  + n_refl*p + n_refl*q
            xd_arr[n_refl] = x2d + n_refl*r + n_refl*s
        gain_refl[n_refl] = 20*np.log10((lamda * R**n_refl) / (4*np.pi*unfold(xd_arr[n_refl])))
        refl_points.append((x_arr[n_refl] + x1, gain_refl[n_refl]))

    # ================================================================
    # UTD 回折波 の準備
    # ================================================================
    alpha   = 90.0 * (np.pi/180)
    n_wedge = (2.0*np.pi - alpha) / np.pi
    sb      = 1.0                                                # sinβ0 = 1 (簡易版は固定)

    xr           = np.arange(dx, x5_max + dx / 2, dx, dtype=float)
    direct_level = np.zeros_like(xr)
    diff_level9  = np.zeros_like(xr)
    level10      = np.zeros_like(xr)

    # ================================================================
    # メインループ
    # ================================================================
    for ii, x5 in enumerate(xr):

        # (1) 4 つのエッジまでの水平距離
        p_d1  = np.sqrt(w2**2 + (x1 - w3)**2)
        p_d10 = np.sqrt((x5 - w2)**2 + w3**2)
        p_d2  = np.sqrt(w2**2 + (x1 + w4)**2)
        p_d20 = np.sqrt((x5 - w2)**2 + w4**2)
        p_d3  = np.sqrt(w1**2 + (x1 + w4)**2)
        p_d30 = np.sqrt((x5 + w1)**2 + w4**2)
        p_d4  = np.sqrt(w1**2 + (x1 - w3)**2)
        p_d40 = np.sqrt((x5 + w1)**2 + w3**2)

        # (2) 観測角 φ と入射角 φ' (2D と同じ式)
        if angle_set == "OLD":
            phai1  = cacos(x1 / p_d1)
            phai2  = np.pi/2 + np.arccos(w2 / p_d2)
            phai3  = np.pi/2 + np.arccos((w4 + x1) / p_d3)
            phai4  = np.arccos((x1 - w3) / p_d4)
            phaid1 = np.pi + np.arccos(w3 / p_d10)
            phaid2 = np.pi + np.arccos(w4 / p_d20)
            phaid3 = np.pi/2 + np.arccos(w4 / p_d30)
            phaid4 = np.pi + np.arccos(w3 / p_d40)
        else:
            phai1  = np.arccos((x1 - w3) / p_d1)
            phai2  = np.pi/2 + np.arccos(w2 / p_d2)
            phai3  = np.pi - np.arccos((w4 + x1) / p_d3)         # 統一幾何: 東面を基準
            phai4  = np.arccos((x1 - w3) / p_d4)
            phaid1 = np.pi + np.arccos(w3 / p_d10)
            phaid2 = np.pi + np.arccos(w4 / p_d20)
            phaid3 = np.pi/2 + np.arccos((x5 + w1) / p_d30)
            phaid4 = np.pi/2 + np.arccos((x5 + w1) / p_d40)      # 統一幾何: 東面を基準

        # (3) 直接波 (3D 展開後の経路長で自由空間損失)
        direct_level[ii] = 20*np.log10(lamda / (4*np.pi * unfold(np.sqrt(x5**2 + x1**2))))

        # (4) 回折係数の 4 項 (簡易版は 2D と同じ式で計算)
        L1 = ((p_d1*p_d10)/(p_d1 + p_d10)) * sb**2
        L2 = ((p_d2*p_d20)/(p_d2 + p_d20)) * sb**2
        L3 = ((p_d3*p_d30)/(p_d3 + p_d30)) * sb**2
        L4 = ((p_d4*p_d40)/(p_d4 + p_d40)) * sb**2
        D1 = d1(n_wedge, k, sb, L1, phai1, phaid1)
        D2 = d2(n_wedge, k, sb, L2, phai2, phaid2)
        D3 = d3(n_wedge, k, sb, L3, phai3, phaid3)
        D4 = d4(n_wedge, k, sb, L4, phai4, phaid4)
        Ds = D1 + D2 - (D3 + D4)

        # (5) 各エッジについて tx→edge→rx を 3D 展開し、元の比で 2 つに分け直す
        def edge3d(pa, pb):                                      # pa = tx→edge, pb = edge→rx
            tot = np.sqrt(dh**2 + (pa + pb)**2)                  # 全体の 3D 長
            pa3 = tot * pa / (pa + pb)                           # 元の比で前半に配分
            pb3 = tot - pa3                                      # 残りが後半
            return pa3, pb3

        a1, b1 = edge3d(p_d1, p_d10)                             # エッジ 1
        a2, b2 = edge3d(p_d2, p_d20)                             # エッジ 2
        a3, b3 = edge3d(p_d3, p_d30)                             # エッジ 3
        a4, b4 = edge3d(p_d4, p_d40)                             # エッジ 4

        # (6) 回折波電界 (球面拡散と位相回転に 3D 化された長さを使う)
        E1 = -Ds*(lamda/(4*np.pi*a1))*np.sqrt(a1/(b1*(a1+b1)))*np.exp(-1j*k*b1)
        E2 = -Ds*(lamda/(4*np.pi*a2))*np.sqrt(a2/(b2*(a2+b2)))*np.exp(-1j*k*b2)
        E3 = -Ds*(lamda/(4*np.pi*a3))*np.sqrt(a3/(b3*(a3+b3)))*np.exp(-1j*k*b3)
        E4 = -Ds*(lamda/(4*np.pi*a4))*np.sqrt(a4/(b4*(a4+b4)))*np.exp(-1j*k*b4)

        # (7) 4 エッジ分を電力で合算 → dB
        diff_level9[ii] = 10*np.log10(abs(E1)**2 + abs(E2)**2 + abs(E3)**2 + abs(E4)**2)

        # (8) 回折領域推定式
        # 傾きは T_DIFFRACT = 40 dB/decade (ITU-R P.1411-12 由来)
        level10[ii] = -T_DIFFRACT*np.log10(x5 / (x1 + x_arr[N_REFL_MAX])) + gain_refl[N_REFL_MAX]

    # ================================================================
    # 反射推定直線の係数 (3D : x2d は unfold で 3D 化)
    # ================================================================
    x2d_3D = unfold(x2d)                                       # 3D 経路長 (TX → LoS 境界)
    refl_line_slope = (20*np.log10(R) + 5*np.log10(x2d/(x2d + 4*(r+s)))) / (p + q)
    refl_line_x0    = x2 + x1
    refl_line_y0    = 20*np.log10(lamda/(4*np.pi*x2d_3D))      # 3D 経路長で評価
      # 3D 経路長で評価

    # ================================================================
    # 回折波領域の推定式 (3D 値で G(x) のパラメータを抽出)
    # ================================================================
    try:
        from scipy.optimize import curve_fit as _curve_fit
    except ImportError:                                        # scipy が無くても本体は動かす
        _curve_fit = None
    F_REF = 8.45e9
    diff_x_a = x_arr[N_REFL_MAX] + x1
    _G_x_at_fref = diff_level9 - direct_level + 10*np.log10(f/F_REF)
    _x_plot = xr + x1
    diff_G_0   = float(np.interp(diff_x_a, _x_plot, _G_x_at_fref))
    diff_G_inf = float(_G_x_at_fref[-1])
    _mask = _x_plot >= diff_x_a
    def _f_exp(xx, tau):
        return diff_G_inf + (diff_G_0 - diff_G_inf) * np.exp(-(xx - diff_x_a)/tau)
    diff_tau = 22.0
    if _curve_fit is not None:
        try:
            _popt, _ = _curve_fit(_f_exp, _x_plot[_mask], _G_x_at_fref[_mask], p0=[20.0])
            diff_tau = float(_popt[0])
        except RuntimeError:
            diff_tau = 22.0

    # ================================================================
    # 結果を辞書にまとめて返す
    # ================================================================
    return {
        "lamda": lamda, "k": k, "n_wedge": n_wedge,
        "dh": dh, "h_tx": h_tx, "h_rx": h_rx,
        "xr":           xr,
        "x_axis":       xr + x1,
        "direct_level": direct_level,
        "diff_level9":  diff_level9,
        "level10":      level10,
        "refl_points":  refl_points,
        "refl_line_slope":  refl_line_slope,
        "refl_line_x0":     refl_line_x0,
        "refl_line_y0":     refl_line_y0,
        "diff_line_x_a":    diff_x_a,
        "diff_line_G0":     diff_G_0,
        "diff_line_Ginf":   diff_G_inf,
        "diff_line_tau":    diff_tau,
        "diff_line_fref":   F_REF,
        "params":       dict(w1=w1, w2=w2, w3=w3, w4=w4, f=f, R=R, x1=x1),
    }
