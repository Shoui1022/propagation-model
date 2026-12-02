"""版 4 のモデルを、レイトレースを使わない式で書く（2026-11-23）.

境界の点（すべて右下ビルの隅切りの頂点 (w2, −w3 − C) をかすめる光線で決まる）：
    X(xI, yR) = x1 + xI + (w2 − xI)(x1 + yR) / (x1 − w3 − C)
  xI : TX を TX 街路の壁で折り返した鏡像の x 座標（反射なし 0、左下ビルの壁 1 回 −2w1、右下 → 左下 −2(w1 + w2) …）
  yR : 受信点を RX 街路の壁で折り返した鏡像の y 座標（反射なし 0、右上ビルの壁 1 回 2w4 …）
  その鏡像から頂点をかすめる直線が受信点の通る道に届く点。卒論の X₂,ₙ と同じ考え方（隅切り C を含む）。

    X_dr = X(0, 0)                    直接波が届かなくなる点              72.1 m
    X_a  = X(−2w1, 0)                 左下ビルの壁 1 回のパスが届かなくなる点  77.3 m
    X_b  = X(−2(w1 + w2), 0)          右下 → 左下ビルの壁のパス                82.5 m
    X_rc = X(−2w1, 2w4)               左下ビルの壁 → 右上ビルの壁のパス        90.6 m
各点のレベルは、その点で次に支配的になるパスの正反射の式 20 log10(λ / 4πD) + n·20 log10 R（D は鏡像から受信点）。
X_rc では、隅切り（曲面の角）での反射のレベル L(X_rc) を使い、③ の領域とつなぐ。
反射波領域 ② は、これらの点を log10 d に対して直線で結ぶ（卒論の反射波領域と同じ形）。
"""
import numpy as np

from model2d import C_SITE, W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT

H_TX, H_RX = 2.5, 1.7


def boundary(xI, yR, x1=X1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, C=C_SITE["C2-"]):
    return x1 + xI + (w2 - xI) * (x1 + yR) / (x1 - w3 - C)


def path_level(d, f, xI, yR, n, R=0.40, x1=X1_DEFAULT):
    """鏡像 (xI, −x1) から、受信点の鏡像 (d − x1, yR) までの正反射のレベル [dB]。"""
    lam = 3e8 / f
    D = np.sqrt((d - x1 - xI) ** 2 + (yR + x1) ** 2 + (H_TX - H_RX) ** 2)
    return 20 * np.log10(lam / (4 * np.pi * D)) + n * 20 * np.log10(R)


def knots(f, R=0.40, w1=W1_DEFAULT, w2=W2_DEFAULT, w4=W4_DEFAULT, start="direct"):
    """反射波領域の折れ線の点 [(d, L), ...]。start="direct" は X_dr で直接波のレベル（卒論と同じ）、
    "step" は X_dr で 1 回反射のレベル。"""
    from far_region import switch_and_level
    Xdr = boundary(0.0, 0.0)
    Xa = boundary(-2 * w1, 0.0)
    Xb = boundary(-2 * (w1 + w2), 0.0)
    Xrc = boundary(-2 * w1, 2 * w4)
    L0 = path_level(Xdr, f, 0.0, 0.0, 0, R) if start == "direct" else path_level(Xdr, f, -2 * w1, 0.0, 1, R)
    pts = [(Xdr, L0),
           (Xa, path_level(Xa, f, -2 * (w1 + w2), 0.0, 2, R)),
           (Xb, path_level(Xb, f, -2 * w1, 2 * w4, 2, R))]
    _, LX = switch_and_level(f, R=R)
    pts.append((Xrc, LX))
    return pts


def model_formula(d, f, A=40.0, R=0.40, start="direct"):
    d = np.atleast_1d(np.asarray(d, float))
    pts = knots(f, R, start=start)
    xs = np.log10([p[0] for p in pts]); ys = [p[1] for p in pts]
    Xdr, Xrc, LX = pts[0][0], pts[-1][0], pts[-1][1]
    los = 20 * np.log10((3e8 / f) / (4 * np.pi * np.sqrt(d ** 2 + (H_TX - H_RX) ** 2)))
    refl = np.interp(np.log10(d), xs, ys)
    far = LX - A * np.log10(np.maximum(d, Xrc) / Xrc)
    return np.where(d <= Xdr, los, np.where(d <= Xrc, refl, far)), pts


def fit_far_slope(datasets=None, d_max=400.0):
    """③ の傾き A [dB/decade] を実測から最小二乗法で求める（北先生の屋根越えモデルと同じ決め方）.

    X_rc〜d_max の実測に「傾きは全周波数で共通、切片は周波数ごと」の直線を当てはめる。
    datasets を省略すると 3.35 / 15.75 GHz（measurements.DATASETS）。
    """
    from measurements import DATASETS
    ds = DATASETS if datasets is None else datasets
    x_rc = boundary(-2 * W1_DEFAULT, 2 * W4_DEFAULT)
    cols, ys, g = [], [], []
    for i, (_, _, data, _) in enumerate(ds):
        dm, ym = data[:, 0], -data[:, 1]
        k = (dm >= x_rc) & (dm <= d_max)
        cols += list(np.log10(dm[k])); ys += list(ym[k]); g += [i] * int(k.sum())
    g = np.array(g)
    M = np.column_stack([np.array(cols)] + [(g == i).astype(float) for i in range(len(ds))])
    return -float(np.linalg.lstsq(M, np.array(ys), rcond=None)[0][0])


def model_formula_geom(d, f, A, R=0.40, w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT, x1=X1_DEFAULT):
    """道幅を変えられる版（2026-11-27、梗概の「道幅による違い」の図用）.

    境界点は式 X(xI, yR) に道幅を入れて求め、L(X_rc) は X_rc での曲面の角（a = 3 m）での反射
    （rounded_corner.rounded_reflection、同じ道幅）で求める。既定の道幅では model_formula とほぼ同じ
    （L(X_rc) を切り替わり点 90.6 m ではなく式の 90.55 m で評価する差と、X_dr の点を直接波の式
    20log10(λ/4πx) で置く（① と連続、model_formula は鏡像からの直線距離で約 0.9 dB 高い）差）。
    """
    from rounded_corner import rounded_reflection
    d = np.atleast_1d(np.asarray(d, float))
    B = lambda xI, yR: boundary(xI, yR, x1=x1, w2=w2, w3=w3)
    Xdr, Xa, Xb, Xrc = B(0.0, 0.0), B(-2 * w1, 0.0), B(-2 * (w1 + w2), 0.0), B(-2 * w1, 2 * w4)
    LX = float(rounded_reflection(np.array([Xrc]), f, a=3.0, R=R, x1=x1, w1=w1, w2=w2, w3=w3, w4=w4)["sum"][0])
    los_at = lambda x: 20 * np.log10((3e8 / f) / (4 * np.pi * np.sqrt(x ** 2 + (H_TX - H_RX) ** 2)))
    pts = [(Xdr, float(los_at(Xdr))),   # X_dr では直接波の式そのもの（① と連続にする）
           (Xa, path_level(Xa, f, -2 * (w1 + w2), 0.0, 2, R, x1)),
           (Xb, path_level(Xb, f, -2 * w1, 2 * w4, 2, R, x1)),
           (Xrc, LX)]
    xs = np.log10([p[0] for p in pts]); ys = [p[1] for p in pts]
    los = 20 * np.log10((3e8 / f) / (4 * np.pi * np.sqrt(d ** 2 + (H_TX - H_RX) ** 2)))
    refl = np.interp(np.log10(d), xs, ys)
    far = LX - A * np.log10(np.maximum(d, Xrc) / Xrc)
    return np.where(d <= Xdr, los, np.where(d <= Xrc, refl, far)), pts
