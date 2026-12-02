"""左上ビルの角を曲面（Rounded-Shape, RS モデル）とみなした反射（2026-11-22）.

文献：大巻・北尾・今井・奥村 2015（信学技報 AP2015-54）の RS モデル。角を曲率半径 a の円柱面にすると、
くさびの回折の代わりに曲面からの反射が見通し外へ回り込む。
反射の振幅は幾何光学（教科書 3.3.3「2 媒質境界面が曲率をもつ場合」式 3.85・3.86）の発散係数で求める：

    u_r = u_i · Γ · D^r · sqrt(l0 / (l0 + l1)) e^{-jk l1}
    D^r = [ (l0 + l1) a cosθ / (2 l0 l1 + (l0 + l1) a cosθ) ]^{1/2}

  l0：（鏡像の）送信点 → 反射点、l1：反射点 → （鏡像の）受信点、θ：入射角（反射点の法線から）
  平面（a → ∞）なら D^r = 1 で正反射と一致する。凸面なので波面が広がる分だけ弱くなる。
点波源（3 次元）でも、円柱の軸は鉛直なので水平面の広がりだけが変わり、同じ D^r を掛ければよい。
したがって受信レベルは 正反射と同じ式 × D^r²（電力）。

円柱面は、左上ビルの 2 つの壁（x = −w1 と y = w4）に接する半径 a の円（中心 (−w1 − a, w4 + a)）の、
交差点側の 4 分の 1。接点は角から a の位置なので、a = C とすると隅切りの両端と同じ所で壁につながる。
曲面のどこかで必ず反射の法則が成り立つ範囲が広いので、窓にならず連続に届く。

TX 街路の壁で k 回、RX 街路の壁で m 回の正反射を組み合わせたパスも鏡像法で含める（chamfer_po と同じ扱い）。
"""
import numpy as np
from scipy.optimize import brentq

from model2d import C_SITE, W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT
from raytrace2d import Geometry, _blocked


def _reflect_point(S, Rx, c, a):
    """円（中心 c、半径 a）の 4 分の 1 の弧（角度 −90°〜0°）上で、S → P → Rx が反射の法則を満たす P。"""
    def g(phi):
        n = np.array([np.cos(phi), np.sin(phi)])
        P = c + a * n
        u1 = (S - P) / np.linalg.norm(S - P)
        u2 = (Rx - P) / np.linalg.norm(Rx - P)
        b = u1 + u2
        return n[0] * b[1] - n[1] * b[0]
    lo, hi = -np.pi / 2, 0.0
    ga, gb = g(lo), g(hi)
    if ga * gb > 0:
        return None
    phi = brentq(g, lo, hi, xtol=1e-10)
    n = np.array([np.cos(phi), np.sin(phi)])
    P = c + a * n
    if (S - P) @ n <= 0 or (Rx - P) @ n <= 0:
        return None
    return P, n


def rounded_reflection(d, f, a=3.0, R=0.40, kmax=3, mmax=3, h_tx=2.5, h_rx=1.7,
                       x1=X1_DEFAULT, w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT,
                       divergence=True):
    """左上ビルの曲面の角での反射の電力和 [dB] と、一番強いパス。戻り値 dict(sum, max, paths)。"""
    d = np.atleast_1d(np.asarray(d, float))
    lam = 3e8 / f
    dh = h_tx - h_rx
    Cs = dict(C_SITE, **{"C1+": a})
    g = Geometry(C=Cs, w1=w1, w2=w2, w3=w3, w4=w4, x1=x1)
    c = np.array([-w1 - a, w4 + a])
    tx = np.array([0.0, -x1])
    P = np.zeros(len(d)); best = np.full(len(d), -np.inf); out = {}
    skip_p = {"C1+", "T1+", "R4-"}           # 曲面の両隣の壁（反射点のすぐ脇）は遮りの判定から外す
    for k in range(kmax + 1):
        for first_t in ((-w1, w2) if k else (None,)):
            IT, wall, xs = tx.copy(), first_t, []
            for _ in range(k):
                IT = np.array([2 * wall - IT[0], IT[1]]); xs.append(wall)
                wall = w2 if wall == -w1 else -w1
            for m in range(mmax + 1):
                for first_r in ((-w3, w4) if m else (None,)):
                    lab = f"TX壁{k}回({first_t})→曲面→RX壁{m}回({first_r})"
                    L = np.full(len(d), -np.inf)
                    for i, di in enumerate(d):
                        if di <= x1:
                            continue
                        rx = np.array([di - x1, 0.0])
                        RM, wall, ys = rx.copy(), first_r, []
                        for _ in range(m):
                            RM = np.array([RM[0], 2 * wall - RM[1]]); ys.append(wall)
                            wall = w4 if wall == -w3 else -w3
                        sol = _reflect_point(IT, RM, c, a)
                        if sol is None:
                            continue
                        Pt, n = sol
                        ok = True
                        pts_t, cur = [], None
                        for j, wx in enumerate(reversed(xs)):          # 曲面に近い反射から
                            cur = wx if j == 0 else 2 * cur - wx
                            tt = (cur - Pt[0]) / (IT[0] - Pt[0])
                            yc = Pt[1] + tt * (IT[1] - Pt[1])
                            lim = -w3 - (Cs["C2-"] if wx == w2 else Cs["C1-"])
                            if not (0 < tt < 1 and yc < lim):
                                ok = False; break
                            pts_t.append(np.array([wx, yc]))
                        if not ok:
                            continue
                        pts_r, cur = [], None
                        for j, wy in enumerate(ys):
                            cur = wy if j == 0 else 2 * cur - wy
                            tt = (cur - Pt[1]) / (RM[1] - Pt[1])
                            xc = Pt[0] + tt * (RM[0] - Pt[0])
                            lim = w2 + (Cs["C2+"] if wy == w4 else Cs["C2-"])
                            if not (0 < tt < 1 and xc > lim):
                                ok = False; break
                            pts_r.append(np.array([xc, wy]))
                        if not ok:
                            continue
                        chain = [tx] + pts_t[::-1] + [Pt] + pts_r + [rx]
                        for jj, (A, B) in enumerate(zip(chain[:-1], chain[1:])):
                            sk = skip_p if (A is Pt or B is Pt) else {"C1+"}
                            if _blocked(A[None], B[None], g.walls, sk)[0]:
                                ok = False; break
                        if not ok:
                            continue
                        l0 = np.linalg.norm(Pt - IT); l1 = np.linalg.norm(RM - Pt)
                        cos_i = ((IT - Pt) / l0) @ n
                        Dr2 = (l0 + l1) * a * cos_i / (2 * l0 * l1 + (l0 + l1) * a * cos_i) if divergence else 1.0
                        Dtot = np.sqrt((l0 + l1) ** 2 + dh ** 2)
                        amp2 = (R ** (k + 1 + m) * lam / (4 * np.pi * Dtot)) ** 2 * Dr2
                        L[i] = 10 * np.log10(amp2)
                    out[lab] = L
                    P += np.where(np.isfinite(L), 10 ** (L / 10), 0.0)
                    best = np.maximum(best, L)
    with np.errstate(divide="ignore"):
        return dict(sum=10 * np.log10(P), max=best, paths=out)
