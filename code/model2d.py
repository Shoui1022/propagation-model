"""
=====================================================================
model2d.py  ―  ストリートキャニオン環境 2D 伝搬損失モデル (Python版)
=====================================================================
役割:
  直接波 + 反射波 + 4 エッジ UTD 回折波 の伝搬損失を計算する。
  MATLAB の UTD2.m と等価。Python移植時に MATLAB 出力
  (level9.txt, Direct_level_1.txt 等) と数値が一致することを確認済み。

主な関数 (このファイル内に全部入っている):
  run_model(...)           : 受信点 x5 = 1..1000 [m] における損失を計算
  d1, d2, d3, d4           : UTD 回折係数 D の 4 つの項
  transfunc, a_pmm 等      : 上で使う遷移関数 F(x) と角度関数 a±(β)

引数 angle_set (松村さんの判断により NEW を物理的な基準として採用):
  "NEW" : OLD の幾何学的不整合 (φ1 で acos の引数 > 1 となり複素数化する等)
          を修正した版。デフォルト。φ・φ' は 2D→3D で不変なので、
          3D 拡張でもこの値をそのまま使う。
  "OLD" : 卒論付録の式。MATLAB 出力 (level9.txt 等) の再現用に残す
          アーカイブ。実測との一致は OLD で得られていたが、これは
          偶然の可能性があり、物理的には NEW を採用。

備考 (反射 5 点について):
  反射点列の先頭 (index 0) は厳密には反射波ではなく、直接波が届く境界点
  での自由空間損失。卒論の図と整合させるために便宜的に「0 回反射」として
  この位置に配置している。
"""
# ===== ライブラリの読み込み =========================================
import numpy as np                                # 数値計算ライブラリ。配列・三角関数・指数など全般
from numpy.lib.scimath import arccos as cacos     # 引数 > 1 でも複素数を返す arccos (MATLABの acos 互換)


# ===== モジュール定数 ================================================
N_REFL_MAX = 4   # 反射回数の最大値 (0..4 を扱う)。境界点 d2 は n=4 反射の最遠点付近で発生

# ---------------------------------------------------------------------
# 共通定数 (2026-07-26 整理)
# ---------------------------------------------------------------------
# 回折波領域の距離減衰係数 [dB/decade]
#   梗概・ポスター・model_utils.T_DIFFRACT と同じ値。
#   ※ 以前は卒論由来の 33 が level10 に直書きされており、論文の記述
#      (40 dB/decade) と食い違っていたため 40 に統一した。
#
#   出所について（2026-08-03 に確認して書き直した）
#   ・40 dB/decade は Rec. ITU-R P.1411-12 に確かにあるが、それは
#     §4.1.2 の見通し（LoS）で、ブレークポイント R_bp より遠い区間の
#     傾き  L = L_bp + 40 log10(d / R_bp)  である。
#     これは地面反射を含む 2 波モデル（d^-4）の話で、コーナー回折では
#     ない。「市街地 NLoS の 40 dB/decade」と書いていたのは誤り。
#   ・勧告の見通し外（§4.1.3.2）の距離減衰は 10*beta、beta = 6 なので
#     60 dB/decade。40 ではない。
#   ・本モデル自身の UTD 回折波（diff_level9）の傾きは距離で変わる。
#       79-200 m  -42 dB/decade
#       85-300 m  -32 dB/decade   ← 実測がある範囲
#       600-1500 m -21 dB/decade  ← 1/s の漸近値
#     実測の傾きは x > 85 m で -55（3.35 GHz）/ -42（15.75 GHz）dB/decade。
#   ・つまり 40 は実測範囲では妥当な大きさだが、UTD が出す一定値では
#     ないし、勧告の見通し外の値でもない。回折波領域を diff_level9 で
#     直接置けば、この定数自体が要らなくなる。要検討。
T_DIFFRACT = 40.0

# 反射係数の既定値
#   文献 [2] H. Zhao et al., IEEE ICC 2013, pp.5163-5167 より 0.47。
#   ※ 以前の既定は 0.4 で、梗概・ポスターの採用値 (0.47) と食い違って
#      いたため 0.47 に変更した。R を明示せずに呼ぶと 0.47 になる。
R_DEFAULT = 0.47

# 実測環境の寸法（文献 [3] H. Masui et al., IEEE VTC 2001 Spring, pp.395-398）
#   基地局のある街路（BS2）の幅 11 m        → w1 = w2 = 5.5 m
#   基地局 → 交差点 64 m                    → x1 = 64 m
#   見通し外街路の幅 約 35 m（64 m の角）    → w3 = w4 = 17.5 m
#     受信点は見通し外街路の中心を進むとみなし、左右に等分した。
#   ※ 2026-10-26 までは w3 = w4 = 12.5 m（幅 25 m）を使っていた。原論文で約 35 m と
#      確認したので直した。卒論の 2D モデル run_model() と MATLAB 照合は 25 m のまま。
W1_DEFAULT, W2_DEFAULT = 5.5, 5.5
W3_DEFAULT, W4_DEFAULT = 17.5, 17.5
X1_DEFAULT = 64.0

# 実測交差点（永代通り × 八重洲仲通り）の隅切り [m]。raytrace2d.Geometry(C=C_SITE) で使う
#   地理院地図 Vector（z16 x58212 y25806）の道路縁 ftCode 2201 の頂点から、
#   切り欠きの両端を正方形の対角とみなして 1 辺 = 対角線 / √2（3.97 / 3.99 / 3.97 m → 2.81 / 2.82 / 2.81 m）。
#   現地の北東 = C2-、北西 = C1-、南西 = C1+、南東 = C2+（南東だけ道路縁に切り欠きなし）。
#   建物の壁ではなく道路と敷地の境界線の形。詳細は notes/資料メモ_実測交差点と隅切り.md
# 2026-11-11：道路縁の値 2.81〜2.82 m を丸め、2001 年の空中写真の見積もり（1 辺 3〜4 m）とも合う 3 m にした
#   （建物の外周は直角で、壁の形は確かめられていない。本人と相談して 3 m で進める）
C_SITE = {"C1-": 3.0, "C1+": 3.0, "C2-": 3.0, "C2+": 0.0}


# ---------------------------------------------------------------------
# matlab_round(x)
#   MATLAB 流の四捨五入。Python 組込み round() は「銀行家丸め」(0.5 を
#   偶数側へ) で挙動が違うので、ここを自作して MATLAB と完全一致させる。
# ---------------------------------------------------------------------
def matlab_round(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)   # 符号 × floor(|x| + 0.5)


# ---------------------------------------------------------------------
# transfunc(x)  ― UTD の遷移関数 F(x)
#   x の大きさに応じて 4 通りの近似式を使い分ける。
#   負の x は |x| で計算し、最後に複素共役をとる (MATLAB transfunc.m と同じ)。
# ---------------------------------------------------------------------
def transfunc(x):
    neg = x < 0                                   # 引数が負だったかを覚えておく
    x = abs(x)                                    # 以降は絶対値で計算
    f = 0.0 + 0.0j                                # 結果を入れる箱。複素数のゼロで初期化

    if x > 5.5:                                   # 大きい x : 漸近展開
        f = (1 + 1/(2*x)*1j - 3/(4*x*x)
             - 15/(8*x**3)*1j + 75/(16*x**4))
    elif x < 0.3:                                 # 小さい x : 級数展開
        f = ((np.sqrt(np.pi*x)
              - 2*x*np.exp(np.pi/4*1j)
              - 2/3*x*x*np.exp(-1*np.pi/4*1j))
             * np.exp(np.pi/4*1j) * np.exp(x*1j))
    elif 0.3 <= x < 1.5:                          # 中間域その 1 : 多項式近似
        f = ((0.29623 + 1.2558*x - 1.3212*x**2 + 0.74885*x**3 - 0.17021*x**4)
             + (0.20112 + 0.42749*x - 0.85705*x**2 + 0.62091*x**3 - 0.16027*x**4)*1j)
    elif 1.5 <= x <= 5.5:                         # 中間域その 2 : 多項式近似
        f = ((0.68581 + 0.17399*x - 0.036874*x**2 + 0.0027192*x**3)
             + (0.31768 - 0.10224*x + 0.016641*x**2 - 0.0010577*x**3)*1j)

    if neg:                                       # 元の x が負だったら複素共役を返す
        f = np.conj(f)
    return f                                      # 計算した複素数を返す


# ---------------------------------------------------------------------
# 角度関数 a±(β)  ― 4 種類
#   a_pmm : β = φ - φ' ・ N+ を使う  (d1 内で呼ばれる)
#   a_mmm : β = φ - φ' ・ N- を使う  (d2 内で呼ばれる)
#   a_ppp : β = φ + φ' ・ N+ を使う  (d3 内で呼ばれる)
#   a_mpp : β = φ + φ' ・ N- を使う  (d4 内で呼ばれる)
# ---------------------------------------------------------------------
def a_pmm(phai, phaid, n):                                          # N+ ・ β = φ - φ'
    Np = matlab_round((np.pi + (phai - phaid)) / (2*n*np.pi))       # β に最も近い整数 N+ を選ぶ
    return 2.0 * np.cos((2*n*np.pi*Np - (phai - phaid)) / 2)**2     # 2 · cos²(...) を返す

def a_mmm(phai, phaid, n):                                          # N- ・ β = φ - φ'
    Nm = matlab_round((-np.pi + (phai - phaid)) / (2*n*np.pi))
    return 2.0 * np.cos((2*n*np.pi*Nm - (phai - phaid)) / 2)**2

def a_ppp(phai, phaid, n):                                          # N+ ・ β = φ + φ'
    Np = matlab_round((np.pi + (phai + phaid)) / (2*n*np.pi))
    return 2.0 * np.cos((2*n*np.pi*Np - (phai + phaid)) / 2)**2

def a_mpp(phai, phaid, n):                                          # N- ・ β = φ + φ'
    Nm = matlab_round((-np.pi + (phai + phaid)) / (2*n*np.pi))
    return 2.0 * np.cos((2*n*np.pi*Nm - (phai + phaid)) / 2)**2


# ---------------------------------------------------------------------
# _pre(n, k, sin_beta0)
#   d1〜d4 で共通する先頭の係数  -exp(-jπ/4) / (2n √(2πk) sinβ0)
#   先頭の _ は「このモジュール内部の補助関数」という慣習的なマーク。
# ---------------------------------------------------------------------
def _pre(n, k, sin_beta0):
    return -np.exp(-1j*np.pi/4) / (2.0 * n * np.sqrt(2.0*np.pi*k) * sin_beta0)


# ---------------------------------------------------------------------
# d1〜d4  ― UTD 回折係数の 4 項
#   各項 = (共通係数) × (cot 項：角度から決まる) × (遷移関数 F：境界を滑らかにする糊)
#   分母が 0 になる特定の角度では値を 0 にして発散を防ぐ (eps 判定)。
# ---------------------------------------------------------------------
def d1(n, k, sb, L, phai, phaid):
    d = _pre(n, k, sb) \
        * (1/np.tan((np.pi + (phai - phaid))/(2*n))) \
        * transfunc(k * L * a_pmm(phai, phaid, n))                  # 共通係数 × cot × F
    eps = 1e-5                                                       # 分母 0 判定の許容幅
    if phaid - np.pi - eps < phai < phaid - np.pi + eps:             # 入射シャドウ境界上だった場合
        d = 0                                                         # 発散を避けて 0 にする
    return d

def d2(n, k, sb, L, phai, phaid):
    d = _pre(n, k, sb) \
        * (1/np.tan((np.pi - (phai - phaid))/(2*n))) \
        * transfunc(k * L * a_mmm(phai, phaid, n))
    eps = 1e-5
    if phaid + np.pi - eps < phai < phaid + np.pi + eps:
        d = 0
    return d

def d3(n, k, sb, L, phai, phaid):
    d = _pre(n, k, sb) \
        * (1/np.tan((np.pi + (phai + phaid))/(2*n))) \
        * transfunc(k * L * a_ppp(phai, phaid, n))
    eps = 1e-5
    if -phaid + (2*n - 1)*np.pi - eps < phai < -phaid + (2*n - 1)*np.pi + eps:
        d = 0
    return d

def d4(n, k, sb, L, phai, phaid):
    d = _pre(n, k, sb) \
        * (1/np.tan((np.pi - (phai + phaid))/(2*n))) \
        * transfunc(k * L * a_mpp(phai, phaid, n))
    eps = 1e-5
    if -phaid + np.pi - eps < phai < -phaid + np.pi + eps:
        d = 0
    return d


# =====================================================================
# run_model  ― 距離ごとの伝搬損失を一気に計算する本体関数
# =====================================================================
def run_model(w1=5.5, w2=5.5, w3=12.5, w4=12.5,             # 道幅 [m]   (= 未指定なら卒論条件。W3_DEFAULT とは別)
              f=8.45e9,                                      # 周波数 [Hz]
              R=R_DEFAULT,                                   # 反射係数 (既定 0.47 = 文献[2])
              x1=64.0,                                       # 送信点 → 交差点 [m]
              x5_max=1000,                                   # 受信点を何 m まで動かすか
              angle_set="NEW"):                              # 角度式 ("OLD" or "NEW")
    """
    使い方 (例):
        res = run_model()                         # 卒論条件 (NEW) で計算
        res = run_model(angle_set="OLD")          # 卒論実測一致版の角度式で計算
        res["direct_level"][99]                   # x5 = 100 m の直接波の損失 [dB]
        res["x_axis"]                             # プロット用横軸 (= x5 + x1)
    """
    # --- 物理定数 -----------------------------------------------------
    c = 3e8                                                  # 光速 [m/s]
    lamda = c / f                                            # 波長 λ = c / f [m]
    k = 2.0 * np.pi / lamda                                  # 波数 k = 2π / λ [rad/m]

    # ================================================================
    # 反射波 5 点 (受信点を動かす前に 1 回だけ計算)
    #   index n_refl = 反射回数 (0..4)
    #   index 0 は 厳密には反射波ではなく、直接波が届く境界点での値。
    #   卒論の図と整合させるためにここに置いている (3-4 で議論済み)。
    # ================================================================
    x2  = (w2*x1)/(x1 - w3)                                  # 直接波が届きうる最大 x (LoS 境界)
    p   = (x2*w4)/x1                                         # 反射経路の補助量 p
    q   = (w3*x2)/x1                                         # 反射経路の補助量 q
    x2d = np.sqrt(x1**2 + ((w2*x1)/(x1 - w3))**2)            # tx → LoS 境界点 の経路長
    r   = (x2d*w4)/x1                                        # 経路長系の補助量 r
    s   = (x2d*w3)/x1                                        # 経路長系の補助量 s

    # 反射点用の配列。長さ N_REFL_MAX+1 = 5。index i = i 回反射。
    x_arr     = np.zeros(N_REFL_MAX + 1)                     # 各反射点の x 座標
    xd_arr    = np.zeros(N_REFL_MAX + 1)                     # 各反射点までの経路長
    gain_refl = np.zeros(N_REFL_MAX + 1)                     # 各反射点の損失 [dB]

    # --- index 0..4 : 0〜4 回反射 を 1 本のループで扱う -----------------
    # n=0 を偶数式に代入すると x_arr[0]=x2, xd_arr[0]=x2d, gain_refl[0] は
    # 20·log10(λ/(4π·x2d)) となり、直接波が LoS 端 x=x2 へ届くときの値
    # (= direct_level(x2)) と自然に一致する。よって n=0 を別扱いする必要はない。
    refl_points = []
    for n_refl in range(0, N_REFL_MAX + 1):                  # n_refl = 0, 1, 2, 3, 4
        if n_refl % 2 == 1:                                  # 奇数回反射
            x_arr[n_refl]  = x2  + (n_refl + 1)*p + (n_refl - 1)*q
            xd_arr[n_refl] = x2d + (n_refl + 1)*r + (n_refl - 1)*s
        else:                                                # 偶数回反射
            x_arr[n_refl]  = x2  + n_refl*p + n_refl*q
            xd_arr[n_refl] = x2d + n_refl*r + n_refl*s
        gain_refl[n_refl] = 20*np.log10((lamda * R**n_refl) / (4*np.pi*xd_arr[n_refl]))
        refl_points.append((x_arr[n_refl] + x1, gain_refl[n_refl]))

    # ================================================================
    # UTD 回折波 の準備
    # ================================================================
    alpha   = 90.0 * (np.pi/180)                             # 内角 90° をラジアンに
    n_wedge = (2.0*np.pi - alpha) / np.pi                    # くさび形状パラメータ n (= 1.5)
    sb      = 1.0                                            # sinβ0 (2D ではエッジに垂直入射と仮定)

    # 受信点 x5 を 1..x5_max [m] で 1 m ずつ動かす配列
    xr           = np.arange(1, x5_max + 1, dtype=float)
    direct_level = np.zeros_like(xr)                         # 直接波の損失を入れる空箱
    diff_level9  = np.zeros_like(xr)                         # 回折波 (4 エッジ電力和) の損失
    level10      = np.zeros_like(xr)                         # 回折領域の推定式 -T_DIFFRACT·log10(x)

    # ================================================================
    # メインループ : 受信点 x5 を 1 m ずつ動かしながら全部計算
    # ================================================================
    for ii, x5 in enumerate(xr):                             # ii = 0..999, x5 = 1..1000

        # --- (1) 4 つのエッジまでの水平距離 (ピタゴラス) -----------
        p_d1  = np.sqrt(w2**2 + (x1 - w3)**2)                # tx → エッジ 1
        p_d10 = np.sqrt((x5 - w2)**2 + w3**2)                # エッジ 1 → rx
        p_d2  = np.sqrt(w2**2 + (x1 + w4)**2)                # tx → エッジ 2
        p_d20 = np.sqrt((x5 - w2)**2 + w4**2)                # エッジ 2 → rx
        p_d3  = np.sqrt(w1**2 + (x1 + w4)**2)                # tx → エッジ 3
        p_d30 = np.sqrt((x5 + w1)**2 + w4**2)                # エッジ 3 → rx
        p_d4  = np.sqrt(w1**2 + (x1 - w3)**2)                # tx → エッジ 4
        p_d40 = np.sqrt((x5 + w1)**2 + w3**2)                # エッジ 4 → rx

        # --- (2) 観測角 φ と入射角 φ' を距離から逆算 -----------------
        if angle_set == "OLD":                               # 卒論付録の式 (level9.txt 一致)
            phai1  = cacos(x1 / p_d1)                        # x1/p_d1 > 1 で複素数になり得る
            phai2  = np.pi/2 + np.arccos(w2 / p_d2)
            phai3  = np.pi/2 + np.arccos((w4 + x1) / p_d3)
            phai4  = np.arccos((x1 - w3) / p_d4)
            phaid1 = np.pi + np.arccos(w3 / p_d10)
            phaid2 = np.pi + np.arccos(w4 / p_d20)
            phaid3 = np.pi/2 + np.arccos(w4 / p_d30)
            phaid4 = np.pi + np.arccos(w3 / p_d40)
        else:                                                # UTD2.m (5/18) の式 (NEW)
            phai1  = np.arccos((x1 - w3) / p_d1)
            phai2  = np.pi/2 + np.arccos(w2 / p_d2)
            phai3  = np.pi - np.arccos((w4 + x1) / p_d3)         # 統一幾何: 東面を基準
            phai4  = np.arccos((x1 - w3) / p_d4)
            phaid1 = np.pi + np.arccos(w3 / p_d10)
            phaid2 = np.pi + np.arccos(w4 / p_d20)
            phaid3 = np.pi/2 + np.arccos((x5 + w1) / p_d30)
            phaid4 = np.pi/2 + np.arccos((x5 + w1) / p_d40)      # 統一幾何: 東面を基準

        # --- (3) 直接波 : 自由空間伝搬損失 --------------------------
        direct_level[ii] = 20*np.log10(lamda / (4*np.pi * np.sqrt(x5**2 + x1**2)))

        # --- (4) 回折の距離パラメータ L (遷移関数の中で使う) ---------
        L1 = ((p_d1*p_d10)/(p_d1 + p_d10)) * sb**2
        L2 = ((p_d2*p_d20)/(p_d2 + p_d20)) * sb**2
        L3 = ((p_d3*p_d30)/(p_d3 + p_d30)) * sb**2
        L4 = ((p_d4*p_d40)/(p_d4 + p_d40)) * sb**2

        # --- (5) 回折係数の 4 項を呼び出して合成 ---------------------
        D1 = d1(n_wedge, k, sb, L1, phai1, phaid1)
        D2 = d2(n_wedge, k, sb, L2, phai2, phaid2)
        D3 = d3(n_wedge, k, sb, L3, phai3, phaid3)
        D4 = d4(n_wedge, k, sb, L4, phai4, phaid4)
        Ds = D1 + D2 - (D3 + D4)                             # soft 偏波の組合せ方

        # --- (6) 各エッジから届く回折波電界 -------------------------
        # 形 : 電界 = -Ds × (λ/(4π·tx→edge)) × √(...) × exp(-jk·edge→rx)
        E1 = -Ds*(lamda/(4*np.pi*p_d1))*np.sqrt(p_d1/(p_d10*(p_d1+p_d10)))*np.exp(-1j*k*p_d10)
        E2 = -Ds*(lamda/(4*np.pi*p_d2))*np.sqrt(p_d2/(p_d20*(p_d2+p_d20)))*np.exp(-1j*k*p_d20)
        E3 = -Ds*(lamda/(4*np.pi*p_d3))*np.sqrt(p_d3/(p_d30*(p_d3+p_d30)))*np.exp(-1j*k*p_d30)
        E4 = -Ds*(lamda/(4*np.pi*p_d4))*np.sqrt(p_d4/(p_d40*(p_d4+p_d40)))*np.exp(-1j*k*p_d40)

        # --- (7) 4 エッジ分を電力で合算 → dB に変換 ----------------
        diff_level9[ii] = 10*np.log10(abs(E1)**2 + abs(E2)**2 + abs(E3)**2 + abs(E4)**2)

        # --- (8) 回折領域の推定式 [回折波領域] -----------------------
        # x_arr[N_REFL_MAX] = 4 回反射点の x 座標
        # gain_refl[N_REFL_MAX] = 4 回反射の損失
        # 傾きは T_DIFFRACT = 40 dB/decade (ITU-R P.1411-12 由来)
        level10[ii] = -T_DIFFRACT*np.log10(x5 / (x1 + x_arr[N_REFL_MAX])) + gain_refl[N_REFL_MAX]

    # ================================================================
    # 結果を辞書 (名前つきの引き出し) にまとめて返す
    # ================================================================
    # === 反射波領域の推定直線 (端点 n=0 と n=4 を結ぶ) ===
    # 任意の道幅・周波数で動く一般式
    refl_line_slope = (20*np.log10(R) + 5*np.log10(x2d/(x2d + 4*(r+s)))) / (p + q)
    refl_line_x0    = x2 + x1                                # n=0 点の x 座標 (プロット座標)
    refl_line_y0    = 20*np.log10(lamda/(4*np.pi*x2d))       # n=0 点の値 (= 直接波の LoS 境界値)

    # === 回折波領域の推定式 (指数飽和形) ===
    # G(x) = G_inf + (G_0 - G_inf) · exp(-(x - x_a)/tau)  ← コーヒーの冷却型
    # x_a = 反射 4 回点 (反射推定式の終端 = 回折領域の出発点)
    # G_0, G_inf は UTD から直接読み取り, tau だけフィット
    from scipy.optimize import curve_fit as _curve_fit
    F_REF = 8.45e9                                            # 基準周波数 (固定)

    diff_x_a = x_arr[N_REFL_MAX] + x1                         # 反射 4 回点

    # G(x) を f_ref 基準に換算 (補正項 +10·log(f/f_ref) を加える)
    _G_x_at_fref = diff_level9 - direct_level + 10*np.log10(f/F_REF)
    _x_plot = xr + x1

    # G_0 = G(x_a)
    diff_G_0   = float(np.interp(diff_x_a, _x_plot, _G_x_at_fref))
    # G_inf = 遠方の値
    diff_G_inf = float(_G_x_at_fref[-1])

    # tau のフィット
    _mask = _x_plot >= diff_x_a
    def _f_exp(xx, tau):
        return diff_G_inf + (diff_G_0 - diff_G_inf) * np.exp(-(xx - diff_x_a)/tau)
    try:
        _popt, _ = _curve_fit(_f_exp, _x_plot[_mask], _G_x_at_fref[_mask], p0=[20.0])
        diff_tau = float(_popt[0])
    except RuntimeError:
        diff_tau = 22.0

    return {
        "lamda": lamda, "k": k, "n_wedge": n_wedge,
        "xr":           xr,                                  # 受信点 x5 (1..x5_max)
        "x_axis":       xr + x1,                             # プロット用横軸 (x5 + x1)
        "direct_level": direct_level,                        # 直接波 [dB]
        "diff_level9":  diff_level9,                         # 回折波 (4 エッジ電力和) [dB]
        "level10":      level10,                             # 回折領域推定 -40logx [dB]
        "refl_points":  refl_points,                         # 反射 5 点 (横軸, dB) のリスト
        "refl_line_slope":  refl_line_slope,                 # 反射推定直線の傾き [dB/m]
        "refl_line_x0":     refl_line_x0,                    # 反射推定直線の基準 x 座標
        "refl_line_y0":     refl_line_y0,                    # 反射推定直線の基準 y 値
        "diff_line_x_a":    diff_x_a,                        # 回折推定式の出発点 (反射 4 回点)
        "diff_line_G0":     diff_G_0,                        # x_a での G の値 (f_ref 基準) [dB]
        "diff_line_Ginf":   diff_G_inf,                      # 遠方の漸近値 (f_ref 基準) [dB]
        "diff_line_tau":    diff_tau,                        # 指数飽和の特性距離 [m]
        "diff_line_fref":   F_REF,                           # 基準周波数 [Hz]
        "params":       dict(w1=w1, w2=w2, w3=w3, w4=w4, f=f, R=R, x1=x1),
    }


# =====================================================================
# diff_line  ― 回折波推定式 (補正項アプローチ + 指数飽和の G(x))
# =====================================================================
def diff_line(x, f, res):
    """
    任意の (x, f) における回折波の推定損失 [dB] を返す。

    式:
        L_diff(x, f) = L_direct(x, f) + G(x) - 10·log10(f / f_ref)
        G(x)         = G_inf + (G_0 - G_inf) · exp(-(x - x_a) / tau)

    引数:
        x   : 距離 (プロット座標 = 受信点 + x1) [m] (スカラー or 配列)
        f   : 周波数 [Hz]
        res : run_model() の返り値の辞書

    返り値:
        推定損失 [dB] (同じ shape)

    使用例:
        r = run_model()
        L = diff_line(np.array([100, 200, 500]), 8.45e9, r)
    """
    x = np.asarray(x, dtype=float)
    c = 3e8
    lamda = c / f
    x_a   = res["diff_line_x_a"]
    G_0   = res["diff_line_G0"]
    G_inf = res["diff_line_Ginf"]
    tau   = res["diff_line_tau"]
    F_REF = res["diff_line_fref"]
    x1    = res["params"]["x1"]
    dh    = res.get("dh", 0.0)        # 3D 経路の高さ差 (2D の場合は 0)

    # G(x) : 指数飽和
    G = G_inf + (G_0 - G_inf) * np.exp(-(x - x_a) / tau)
    # 直接波 (フリスの式, 3D 経路長)
    r_total = np.sqrt(dh**2 + (x - x1)**2 + x1**2)
    L_direct = 20*np.log10(lamda / (4*np.pi*r_total))
    # 周波数補正
    correction = -10*np.log10(f / F_REF)
    return L_direct + G + correction


# =====================================================================
# compute_boundaries  ― d1 (LoS 境界) と d2 (反射↔回折境界) の解析解
# =====================================================================
def compute_boundaries(res):
    """推定式パラメータから境界 d1, d2 を解析的に求める。
    d1 = x_1·(x_1 - w_3 + w_2)/(x_1 - w_3)  (純幾何)
    d2 = x_a + tau·W_0(arg) - B/m            (Lambert W)
       arg = ΔG/(m·tau) · exp(B/(m·tau))
       B(f) = m·(x_a - d1) - G_inf + 10·log10(f/f_ref)
    """
    from scipy.special import lambertw
    p = res["params"]
    w2, w3, x1, f = p["w2"], p["w3"], p["x1"], p["f"]
    d1 = x1 * (x1 - w3 + w2) / (x1 - w3)
    m       = res["refl_line_slope"]
    tau     = res["diff_line_tau"]
    G_0     = res["diff_line_G0"]
    G_inf   = res["diff_line_Ginf"]
    F_REF   = res["diff_line_fref"]
    x_a     = res["diff_line_x_a"]
    DeltaG = G_0 - G_inf
    B = m*(x_a - d1) - G_inf + 10*np.log10(f / F_REF)
    arg = (DeltaG / (m*tau)) * np.exp(B / (m*tau))
    w_val = lambertw(arg, k=0).real
    d2 = x_a + tau*w_val - B/m
    return {"d1": d1, "d2": d2, "B": B}
