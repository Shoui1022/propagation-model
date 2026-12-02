# -*- coding: utf-8 -*-
"""反射係数 R を材料定数から計算する。

なぜこれが要るか
----------------
本モデルの R は文献 [2]（Zhao 2013）の 0.47 として説明されてきたが、
Zhao の本文に載っている 28 GHz の値は

    着色ガラス 0.896 / コンクリート 0.815（屋外・入射角 10°）
    透明ガラス 0.740 / 石膏ボード 0.704（屋内・入射角 10°）

であり、0.47 はどれとも一致しない。そこで別の根拠として、材料の電気定数から
Fresnel 反射係数を計算する経路を用意する。

    ITU-R P.2040-3 Table 3:  eps_r = a * f^b,  sigma = c * f^d   （f は GHz）

本モデルの入射角は幾何から決まる。反射 1 回で街路幅 w3 + w4 を横断し、
進行方向には (p + q) だけ進むので

    theta = arctan( (p + q) / (w3 + w4) )   ≈ 6.8°（実測環境の寸法。幅 25 m のときは 6.1°）

つまり「ほぼ垂直入射」であり、Zhao の 2 条件のうち 10° 側に近い。
垂直入射に近いので偏波依存もほとんどない。

使い方
------
    >>> from reflection import fresnel_R, model_incidence_angle
    >>> model_incidence_angle()
    6.09...
    >>> fresnel_R("concrete", 3.35e9)
    0.397...
"""
import numpy as np

from model2d import W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT

# ITU-R P.2040-3 Table 3 (a, b, c, d)。有効周波数範囲はコメント参照。
ITU_P2040 = {
    "concrete":     (5.24,  0.0, 0.0462, 0.7822),   # 1-100 GHz
    "brick":        (3.91,  0.0, 0.0238, 0.16),     # 1-10 GHz
    "glass":        (6.31,  0.0, 0.0036, 1.3394),   # 0.1-100 GHz
    "plasterboard": (2.73,  0.0, 0.0085, 0.9395),   # 1-100 GHz
    "wood":         (1.99,  0.0, 0.0047, 1.0718),   # 0.001-100 GHz
    "marble":       (7.074, 0.0, 0.0055, 0.9262),   # 1-60 GHz
}

JP_NAME = {
    "concrete": "コンクリート", "brick": "レンガ", "glass": "ガラス",
    "plasterboard": "石膏ボード", "wood": "木材", "marble": "大理石",
}

# Zhao 2013 (IEEE ICC) の実測値。入射角 10°、28 GHz、垂直偏波。
ZHAO_2013 = {
    "着色ガラス（屋外）": 0.896,
    "コンクリート（屋外）": 0.815,
    "透明ガラス（屋内）": 0.740,
    "石膏ボード（屋内）": 0.704,
}


def complex_permittivity(material, f_hz):
    """ITU-R P.2040-3 の複素比誘電率 eps = eps_r - j*17.98*sigma/f_GHz を返す。"""
    a, b, c, d = ITU_P2040[material]
    fg = f_hz / 1e9
    eps_r = a * fg**b
    sigma = c * fg**d
    return eps_r - 1j * 17.98 * sigma / fg, eps_r, sigma


def fresnel_R(material, f_hz, theta_deg=None, pol="TE"):
    """入射角 theta_deg での Fresnel 反射係数の大きさ |Γ| を返す。

    theta_deg を省略すると、本モデルの幾何から決まる入射角を使う。
    垂直入射に近いので TE / TM の差はごく小さい。
    """
    if theta_deg is None:
        theta_deg = model_incidence_angle()
    eps, _, _ = complex_permittivity(material, f_hz)
    th = np.radians(theta_deg)
    c = np.cos(th)
    root = np.sqrt(eps - np.sin(th) ** 2)
    if pol.upper() == "TE":
        g = (c - root) / (c + root)
    else:
        g = (eps * c - root) / (eps * c + root)
    return float(abs(g))


def fresnel_abs(material, f_hz, theta_rad, pol="TE"):
    """fresnel_R の配列版。theta_rad は入射角 [rad]（配列可）。|Γ| の配列を返す。"""
    eps, _, _ = complex_permittivity(material, f_hz)
    th = np.asarray(theta_rad, float)
    c = np.cos(th)
    root = np.sqrt(eps - np.sin(th) ** 2)
    if pol.upper() == "TE":
        g = (c - root) / (c + root)
    else:
        g = (eps * c - root) / (eps * c + root)
    return np.abs(g)


def model_incidence_angle(w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT, x1=X1_DEFAULT):
    """本モデルで反射波が壁に当たる入射角（法線から、度）。

    反射 1 回で街路幅 w3+w4 を横断し、進行方向に p+q 進む。
    """
    x2 = (w2 * x1) / (x1 - w3)
    p = (x2 * w4) / x1
    q = (w3 * x2) / x1
    return float(np.degrees(np.arctan((p + q) / (w3 + w4))))


def recommended_R(f_hz=None, material="concrete"):
    """本モデルで使うべき R の推奨値。

    既定はコンクリート。1〜100 GHz でほぼ一定（0.395〜0.397）なので、
    周波数を渡さなければ 3.35 GHz の値を返す。
    """
    return fresnel_R(material, f_hz if f_hz is not None else 3.35e9)


if __name__ == "__main__":
    th = model_incidence_angle()
    print(f"本モデルの入射角: {th:.2f}°（法線から）\n")
    print(f"{'材料':<14}{'3.35 GHz':>10}{'15.75 GHz':>11}{'28 GHz':>9}")
    for m in ("concrete", "brick", "glass", "plasterboard"):
        vals = [fresnel_R(m, f) for f in (3.35e9, 15.75e9, 28e9)]
        print(f"{JP_NAME[m]:<14}" + "".join(f"{v:>10.3f}" for v in vals))
    print("\nZhao 2013 の実測値（28 GHz, 入射角 10°）")
    for k, v in ZHAO_2013.items():
        print(f"  {k:<22}{v:.3f}")
    print(f"\n推奨: R = {recommended_R():.2f}（コンクリート、ITU-R P.2040-3）")
