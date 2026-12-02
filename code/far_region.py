"""切り替わり点より先（隅切りでの反射・合成の領域）を L(X) − A·log10(d/X) で表す試し（2026-11-22）.

X   : 切り替わり点。反射波（レイトレース、隅切り面の反射なし）が、左上ビルの曲面の角（a = 3 m）での反射に
      最後に勝つ点（rounded_corner、幾何光学なので周波数によらない。90.5 m）
L(X): X での曲面の角での反射のレベル（電力和）
A   : 傾き [dB/decade]。いくつかの根拠で試す（SLOPES）
  ITU 隅切り : Rec. ITU-R P.1411-12 §4.1.3.2 式 (21)(22)。隅切りのある交差点（市街地）で
               L_att = 10β log10((x1 + x2)/(x1 + w1/2 + d_corner))、β = 4.2 + (1.4 log10 f[MHz] − 7.8)(0.8 log10 x1 − 1.0)。
               x1 + x2 は基地局からの移動距離 d そのものなので、本モデルの横軸と同じで、傾きは 10β。
  ITU 直角   : 同じ式で β = 6（角が直角の建物）→ 60
  40         : これまでの値（勧告の見通し内のブレークポイント以遠の値の流用。見通し外の根拠ではない）
  UTD        : 角ごとの UTD（直角、反射と組み合わせた回折を含む）の X〜400 m の傾き
  実測       : 実測を X〜400 m で回帰した傾き（実測に合わせた値。参考）
"""
import numpy as np

from model2d import C_SITE, X1_DEFAULT
from raytrace2d import Geometry, trace
from rounded_corner import rounded_reflection

A_RADIUS = 3.0
R = 0.40


def itu_beta_chamfer(f, x1=X1_DEFAULT):
    return 4.2 + (1.4 * np.log10(f / 1e6) - 7.8) * (0.8 * np.log10(x1) - 1.0)


def switch_and_level(f, R=R, a=A_RADIUS):
    D = np.round(np.arange(72.0, 200.01, 0.1), 2)
    rt = trace(D, f, R=R, geom=Geometry(C=C_SITE), n_max=6, no_reflect={"C"})["level"]
    rr = rounded_reflection(D, f, a=a, R=R)["sum"]
    w = np.where(rt >= rr)[0]
    i = w[-1] + 1
    return float(D[i]), float(rr[i])
