"""隅切り面での反射を「有限の大きさの面」として連続的に計算する（2026-11-10）.

正反射（鏡像法）では、隅切り面の上に反射点があるときだけ反射波が届き、断片的な「窓」になる。
ここでは鏡像法の考え方はそのままに、隅切り面を有限の幅の鏡（スリット）とみなし、鏡像から受信点への
波がその幅を通り抜ける割合をフレネル積分で求める（物理光学近似 = Kirchhoff 近似と同じ結果）：

    E = E_image · R^n · |F(v2) − F(v1)| / |1 + j|,   F(v) = C(v) + j S(v)
    v = h · sqrt( 2 (d1 + d2) / (λ d1 d2) )

  E_image : 鏡像から受信点までの自由空間の振幅（正反射のときと同じ）
  h       : 鏡像→受信点の直線と隅切り面の交点から、面の両端までの符号付き距離（面に沿って）
  d1, d2  : 交点までの距離（TX 側 / 受信点側、どちらも反射を展開した直線距離）
面が十分大きい（v1 → −∞、v2 → +∞）と係数は 1 で正反射に一致する。反射点が面の外にあるときも
小さな値で続くので、窓の外まで連続になる。面の幅と波長の比で決まるので、周波数で形が変わる。

対象のパス：TX 街路の壁（x = −w1, w2）で k 回 → 隅切り面 C1+ → RX 街路の壁（y = −w3, w4）で m 回 → 受信点。
TX 街路・RX 街路の壁は十分長いとみなし、反射点がそれぞれの壁の上（ほかの角の隅切りを除いた範囲）にあるかだけ確かめる。
途中の区間が建物に遮られるかは raytrace2d と同じ壁で判定する。ただし隅切り面 → 受信点（RX 街路で反射しない
パス）で右上のビルの角（南東、切り欠きなし）にさえぎられるところは、ナイフエッジのフレネル係数
sqrt(((0.5−C(v))² + (0.5−S(v))²)/2) でなめらかに減衰させる（遠方で窓が急に切れないように）。
"""
import numpy as np
from scipy.special import fresnel

from raytrace2d import Geometry, _blocked
from model2d import C_SITE, W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT


def _fresnel_F(v):
    S, C = fresnel(v * 1.0)
    return C + 1j * S


def _mirror_line(p, a, b):
    """点 p を直線 a·x = b（a は単位法線）で折り返す。"""
    return p - 2 * (p @ a - b) * a


def chamfer_reflection(d, f, R=0.40, C=C_SITE["C1+"], kmax=3, mmax=3, h_tx=2.5, h_rx=1.7,
                       x1=X1_DEFAULT, w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT,
                       finite=True, detail=False):
    """隅切り面 C1+ を経由する反射波（有限面）の電力和と最大 [dB]。戻り値 dict(sum, max, paths)。"""
    d = np.atleast_1d(np.asarray(d, float))
    lam = 3e8 / f
    dh = h_tx - h_rx
    rx = np.c_[np.where(d > x1, d - x1, 0.0), np.where(d > x1, 0.0, d - x1)]
    tx = np.array([0.0, -x1])
    e1 = np.array([-w1, w4 + C])          # 隅切り面の TX 街路側の端
    e2 = np.array([-w1 - C, w4])          # RX 街路側の端
    u = (e2 - e1) / np.linalg.norm(e2 - e1)
    nrm = np.array([1.0, -1.0]) / np.sqrt(2)  # 面の法線（街路側）
    bpl = nrm @ e1
    Wf = np.linalg.norm(e2 - e1)
    Cs = dict(C_SITE, **{"C1+": C})
    g = Geometry(C=Cs, w1=w1, w2=w2, w3=w3, w4=w4, x1=x1)
    walls_block = [w for w in g.walls if not (w["kind"] in "TR" and False)]
    P = np.zeros(len(d))
    best = np.full(len(d), -np.inf)
    out = {}
    det = {}
    for k in range(kmax + 1):
        for first_t in ((-w1, w2) if k else (None,)):
            # TX の鏡像（TX 街路の壁で k 回、x 方向に交互に折り返す）
            IT, wall, xs = tx.copy(), first_t, []
            for _ in range(k):
                IT = np.array([2 * wall - IT[0], IT[1]]); xs.append(wall)
                wall = w2 if wall == -w1 else -w1
            I2 = _mirror_line(IT, nrm, bpl)
            for m in range(mmax + 1):
                for first_r in ((-w3, w4) if m else (None,)):
                    RM, wall, ys = rx.copy(), first_r, []
                    for _ in range(m):
                        RM = np.c_[RM[:, 0], 2 * wall - RM[:, 1]]; ys.append(wall)
                        wall = w4 if wall == -w3 else -w3
                    # 鏡像 I2 → RM の直線と隅切り面の直線の交点
                    v = RM - I2
                    with np.errstate(all="ignore"):
                        t = (bpl - I2 @ nrm) / (v @ nrm)
                    Pt = I2 + t[:, None] * v
                    ok = (t > 0) & (t < 1)
                    s = (Pt - e1) @ u                     # 面に沿った位置（0〜Wf が面の上）
                    # 実際の反射点を復元する（展開した空間での壁の位置を、交点側から順に求める）
                    s_c = np.clip(s, 0.0, Wf)
                    Pc = e1 + s_c[:, None] * u            # 面の上の点（交点が面の外なら近い端）
                    pts_t, cur = [], None
                    ux = []                                 # 展開した空間での TX 街路の壁の x
                    for j, wx in enumerate(reversed(xs)):
                        cur = wx if j == 0 else 2 * cur - wx
                        ux.append((cur, wx))
                    for cu, wx in ux:                       # 交点に近い反射から
                        with np.errstate(all="ignore"):
                            tt = (cu - Pt[:, 0]) / (IT[0] - Pt[:, 0])
                        yc = Pt[:, 1] + tt * (IT[1] - Pt[:, 1])
                        ylim = -w3 - (Cs["C2-"] if wx == w2 else Cs["C1-"])   # 手前の角の隅切りを除いた壁の範囲
                        ok &= (tt > 0) & (tt < 1) & (yc < ylim)
                        pts_t.append(np.c_[np.full(len(d), wx), yc])
                    pts_r, cur = [], None
                    for j, wy in enumerate(ys):             # 交点に近い反射から
                        cur = wy if j == 0 else 2 * cur - wy
                        with np.errstate(all="ignore"):
                            tt = (cur - Pt[:, 1]) / (RM[:, 1] - Pt[:, 1])
                        xc = Pt[:, 0] + tt * (RM[:, 0] - Pt[:, 0])
                        xlim = w2 + (Cs["C2+"] if wy == w4 else Cs["C2-"])   # 右の角の隅切りを除いた壁の範囲
                        ok &= (tt > 0) & (tt < 1) & (xc > xlim)
                        pts_r.append(np.c_[xc, np.full(len(d), wy)])
                    chain = [np.broadcast_to(tx, rx.shape)] + pts_t[::-1] + [Pc] + pts_r + [rx]
                    knife = np.ones(len(d))
                    for j, (A, B) in enumerate(zip(chain[:-1], chain[1:])):
                        idx = np.where(ok)[0]
                        if not len(idx):
                            continue
                        skip = {"C1+"}
                        if finite and j == len(pts_t) + 1 and m == 0:
                            # 隅切り面 → 受信点：右上のビルの角 (w2, w4)（南東、切り欠きなし）は
                            # 遮る/遮らないの二択にせず、ナイフエッジのフレネル係数でなめらかに減衰させる
                            skip |= {"T2+", "R4+"}
                            with np.errstate(all="ignore"):
                                tt = (w2 - A[:, 0]) / (B[:, 0] - A[:, 0])
                            yl = A[:, 1] + tt * (B[:, 1] - A[:, 1])
                            on = (tt > 0) & (tt < 1)
                            Lab = np.linalg.norm(B - A, axis=1)
                            a_ = tt * Lab; b_ = (1 - tt) * Lab
                            ang = np.arctan2(np.abs(B[:, 1] - A[:, 1]), np.abs(B[:, 0] - A[:, 0]))
                            hk = (yl - w4) * np.cos(ang)             # 正なら角が線をさえぎる側
                            with np.errstate(all="ignore"):
                                vk = hk * np.sqrt(2 * (a_ + b_) / (lam * a_ * b_))
                            Sv, Cv = fresnel(np.where(on, vk, -50.0))
                            knife = np.sqrt(((0.5 - Cv) ** 2 + (0.5 - Sv) ** 2) / 2)
                        bl = _blocked(A[idx], B[idx], walls_block, skip)
                        ok[idx[bl]] = False
                    ok &= d > x1
                    d1 = np.linalg.norm(Pt - IT, axis=1)
                    d2 = np.linalg.norm(RM - Pt, axis=1)
                    D2 = d1 + d2
                    D = np.sqrt(D2 ** 2 + dh ** 2)
                    amp = R ** (k + 1 + m) * lam / (4 * np.pi * D)
                    if finite:
                        sc = np.sqrt(2 * D2 / (lam * d1 * d2))
                        # 交点から見た面の両端（面の上に交点があれば h1 < 0 < h2）。
                        # 光線に垂直な方向の距離に直すため、入射角の余弦を掛ける
                        cosi = np.abs((Pt - IT) @ nrm) / d1
                        v1, v2 = (0 - s) * cosi * sc, (Wf - s) * cosi * sc
                        fac = np.abs(_fresnel_F(v2) - _fresnel_F(v1)) / np.abs(1 + 1j)
                    else:
                        fac = ((s >= 0) & (s <= Wf)).astype(float)
                    a = np.where(ok, amp * fac * (knife if finite else 1.0), 0.0)
                    with np.errstate(divide="ignore"):
                        L = 20 * np.log10(a)
                    lab = f"T{k}-C1+-R{m}" + (f"({first_t},{first_r})")
                    out[lab] = L
                    if detail:
                        det[lab] = dict(L=L, s=s, fac=fac * (knife if finite else 1.0), Pt=Pt,
                                        chain=[np.array(c, float) for c in chain], k=k, m=m, ok=ok)
                    P += a ** 2
                    best = np.maximum(best, L)
    with np.errstate(divide="ignore"):
        res = dict(sum=10 * np.log10(P), max=best, paths=out)
    if detail:
        res["detail"] = det
        res["Wf"] = Wf
    return res
