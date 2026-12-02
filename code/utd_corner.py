"""交差点の角ごとの UTD 回折（隅切りの角は 135° の縁として扱う）.

model3d_simple.run_model_3d の diff_level9 は、4 つの角を直角（n = 1.5）とし、回折係数の
4 項を 4 つの角で混ぜて使っている（MATLAB から引き継いだ形）。ここでは角ごとに
UTD を計算し直し、隅切りのある角の形を反映する。

方法（2026-11-08 の「方法 1」）
  ・隅切りのない角：直角のくさび 1 本（内角 90°、n = 1.5）
  ・隅切りのある角：45° に切ると縁が 2 本できる（どちらも内角 135°、n = 1.25）。
    2 本それぞれで 1 回回折を計算し、その角の値は強い方（2 回回折は考えない）
  ・TX → 縁、縁 → 受信点 が他の壁に遮られない縁だけを使う（raytrace2d と同じ壁）
  ・4 つの角の電力和（diff_level9 と同じ合成）と、一番強い角の値の両方を返す
回折係数は model2d.d1〜d4（Kouyoumjian–Pathak、垂直偏波・垂直な縁なので soft：
  D = d1 + d2 − (d3 + d4)）。高さは model3d_simple と同じ展開（経路全体を 3 次元に
  伸ばし、元の比で TX 側と受信点側に分ける）で、sinβ0 は水平長 / 3 次元長。

座標は raytrace2d と同じ（原点 = 交差点中心、TX = (0, −x1)、受信点は +x へ進む）。
"""
import numpy as np

from model2d import d1, d2, d3, d4, X1_DEFAULT
from raytrace2d import Geometry, _blocked

S2 = 1 / np.sqrt(2)


def _ccw(a, b):
    """a から b へ反時計回りに測った角 [0, 2π)。"""
    return np.mod(np.arctan2(a[0] * b[1] - a[1] * b[0], a[0] * b[0] + a[1] * b[1]), 2 * np.pi)


def corner_edges(g):
    """角ごとの縁のリスト {角名: [(位置, 面1の向き, 面2の向き), ...]}。"""
    w1, w2, w3, w4, Cs = g.w1, g.w2, g.w3, g.w4, g.Cs
    # 直角の角の位置と、2 つの壁の向き（角から壁に沿って建物の外周を進む向き）
    base = {
        "C2-": ((w2, -w3), (0, -1), (1, 0)),     # TX 街路の壁は −y へ、RX 街路の壁は +x へ
        "C2+": ((w2, w4), (0, 1), (1, 0)),
        "C1-": ((-w1, -w3), (0, -1), (-1, 0)),
        "C1+": ((-w1, w4), (0, 1), (-1, 0)),
    }
    out = {}
    for name, (p, ut, ur) in base.items():
        p, ut, ur = np.array(p, float), np.array(ut, float), np.array(ur, float)
        C = Cs[name]
        if C <= 0:
            out[name] = [(p, ut, ur)]
        else:
            ea = p + C * ut                       # TX 街路の壁と隅切り面の境目
            eb = p + C * ur                       # 隅切り面と RX 街路の壁の境目
            ab = (eb - ea) / np.linalg.norm(eb - ea)
            out[name] = [(ea, ut, ab), (eb, -ab, ur)]
    return out


def _edge_params(edge, tx, rx):
    """1 本の縁について (n, φ', φ, 有効か)。φ・φ' は外側の面から外側の空間を通って測る。"""
    q, f1, f2 = edge
    a12 = _ccw(f1, f2)
    if a12 > np.pi:                              # f1 → f2 の反時計回りが外側
        u0, ext = f1, a12
    else:
        u0, ext = f2, 2 * np.pi - a12
    n = ext / np.pi
    vi = tx - q
    phid = _ccw(u0, vi)
    vr = rx - q                                    # (M, 2)
    phi = np.mod(np.arctan2(u0[0] * vr[:, 1] - u0[1] * vr[:, 0], vr @ u0), 2 * np.pi)
    ok = (phid <= ext + 1e-9) & (phi <= ext + 1e-9)
    return n, phid, phi, ok


def _D(n, k, sb, L, phi, phid, R_face):
    """soft の回折係数（Luebbers：反射境界の項に R_face）。"""
    return (d1(n, k, sb, L, phi, phid) + d2(n, k, sb, L, phi, phid)
            - R_face * (d3(n, k, sb, L, phi, phid) + d4(n, k, sb, L, phi, phid)))


def _angle_from(u0, v):
    return float(_ccw(u0, v))


def _edge_frame(edge):
    """(位置, 外側を測り始める面の向き u0, 外角 nπ)。"""
    q, f1, f2 = edge
    a12 = _ccw(f1, f2)
    return (q, f1, a12) if a12 > np.pi else (q, f2, 2 * np.pi - a12)


def double_diffraction(d, f, g, name, R_face=1.0, h=1e-4):
    """隅切りのある角で、2 本の縁を続けて回る 2 回回折（soft、傾き回折）[dB]。

    1 本目の縁から 2 本目の縁へは隅切り面に沿って進む。垂直偏波（soft）では面に沿う電界は 0 なので、
    2 本目では「電界の傾き（面に垂直な方向の変化）」が入射し、傾き回折係数 ∂D/∂φ' で回折する
    （Kouyoumjian–Pathak の slope diffraction）。面に沿った入射なので 1/2 を掛ける。
        E = (1/2) (1/(jk sinβ0)) · E_i(1) · (∂D_1/∂φ_1)/s12 · A_1 · (∂D_2/∂φ'_2) · A_2
        A_1 = sqrt(s1 / (s12 (s1 + s12)))、A_2 = sqrt((s1 + s12) / (s2 (s1 + s12 + s2)))
    高さは経路全体を 3 次元に伸ばして比で配分（model3d_simple と同じ）。
    """
    edges = corner_edges(g)[name]
    rx = g.receivers(d)
    M = len(rx)
    out = np.full(M, -np.inf)
    if len(edges) != 2:
        return out
    lam = 3e8 / f
    k = 2 * np.pi / lam
    dh = g.h_tx - g.h_rx
    tx = g.tx
    for e1, e2 in (edges, edges[::-1]):
        q1, u1, ext1 = _edge_frame(e1)
        q2, u2, ext2 = _edge_frame(e2)
        n1, n2 = ext1 / np.pi, ext2 / np.pi
        phid1 = _angle_from(u1, tx - q1)
        phi1 = _angle_from(u1, q2 - q1)
        phid2 = _angle_from(u2, q1 - q2)
        if phid1 > ext1 + 1e-9:
            continue
        if _blocked(tx[None, :], q1[None, :], g.walls, set())[0]:
            continue
        vr = rx - q2
        phi2 = np.mod(np.arctan2(u2[0] * vr[:, 1] - u2[1] * vr[:, 0], vr @ u2), 2 * np.pi)
        ok = (phi2 <= ext2 + 1e-9) & ~_blocked(np.broadcast_to(q2, rx.shape), rx, g.walls, set())
        s1 = float(np.linalg.norm(q1 - tx))
        s12 = float(np.linalg.norm(q2 - q1))
        for i in np.where(ok)[0]:
            s2 = float(np.linalg.norm(rx[i] - q2))
            S = s1 + s12 + s2
            tot = np.sqrt(dh ** 2 + S ** 2)
            c = tot / S
            a, b, e = s1 * c, s12 * c, s2 * c
            sb = S / tot
            L1 = a * b / (a + b) * sb ** 2
            L2 = b * e / (b + e) * sb ** 2
            dD1 = (_D(n1, k, sb, L1, phi1 + h, phid1, R_face)
                   - _D(n1, k, sb, L1, phi1 - h, phid1, R_face)) / (2 * h)
            dD2 = (_D(n2, k, sb, L2, phi2[i], phid2 + h, R_face)
                   - _D(n2, k, sb, L2, phi2[i], phid2 - h, R_face)) / (2 * h)
            A1 = np.sqrt(a / (b * (a + b)))
            A2 = np.sqrt((a + b) / (e * (a + b + e)))
            E = 0.5 / (k * sb) * (lam / (4 * np.pi * a)) * dD1 / b * A1 * dD2 * A2
            if abs(E) > 0:
                out[i] = max(out[i], 20 * np.log10(abs(E)))
    return out


def _images_1d(p, a, b, K):
    """座標 p を平行な 2 本の線 a, b で交互に折り返した鏡像（反射 0..K 回）。
    戻り値 [(鏡像の座標, 反射回数, 折り返した線の列), ...]。"""
    out = [(p, 0, [])]
    for first in (a, b):
        q, seq, wall = p, [], first
        for _ in range(K):
            q = 2 * wall - q
            seq = seq + [wall]
            out.append((q, len(seq), list(seq)))
            wall = b if wall == a else a
    return out


def _combo_power(d, f, g, R_face, R_wall, K, M, right_angle=()):
    """反射と組み合わせた回折の電力（角ごと）。
    TX → TX 街路の壁で k 回反射 → 角の縁で回折 → RX 街路の壁で m 回反射 → 受信点（k ≦ K、m ≦ M）。
    鏡像法：TX を TX 街路の壁（x = −w1, w2）で、受信点を RX 街路の壁（y = −w3, w4）で折り返し、
    反射点がそれぞれの壁の上（TX 街路は y < −w3、RX 街路は x > w2）にあるものだけ使う。
    振幅に R_wall^(k+m) を掛ける。k = m = 0 は通常の 1 回回折（遮りの判定あり）。"""
    lam = 3e8 / f
    k = 2 * np.pi / lam
    dh = g.h_tx - g.h_rx
    rx, tx = g.receivers(d), g.tx
    Mn = len(rx)
    edges_all = corner_edges(g)
    if right_angle:
        e0 = corner_edges(Geometry(C=0.0, w1=g.w1, w2=g.w2, w3=g.w3, w4=g.w4, x1=g.x1))
        for nm in right_angle:
            edges_all[nm] = e0[nm]
    corner = {}
    for name, edges in edges_all.items():
        P = np.zeros(Mn)
        for edge in edges:
            q = edge[0]
            for xi, kk, wx in _images_1d(tx[0], -g.w1, g.w2, K):
                I = np.array([xi, tx[1]])
                v = q - I
                good = True
                for w in wx:
                    t = (w - I[0]) / v[0] if abs(v[0]) > 1e-12 else -1
                    if not (0 < t < 1 and I[1] + t * v[1] < -g.w3):
                        good = False
                        break
                if not good:
                    continue
                if kk == 0 and _blocked(tx[None, :], q[None, :], g.walls, set())[0]:
                    continue
                for yy_first in (-g.w3, g.w4):
                    for m in range(0, M + 1):
                        if m == 0 and yy_first == g.w4:
                            continue
                        yy, wall, ys = rx[:, 1].copy(), yy_first, []
                        for _ in range(m):
                            yy = 2 * wall - yy
                            ys.append(wall)
                            wall = g.w4 if wall == -g.w3 else -g.w3
                        RI = np.c_[rx[:, 0], yy]
                        n, phid, phi, ok = _edge_params(edge, I, RI)
                        if m == 0:
                            ok &= ~_blocked(np.broadcast_to(q, rx.shape), rx, g.walls, set())
                        vv = RI - q
                        for wy in ys:
                            with np.errstate(all="ignore"):
                                t = (wy - q[1]) / vv[:, 1]
                                xc = q[0] + t * vv[:, 0]
                            ok &= (t > 0) & (t < 1) & (xc > g.w2)
                        a2 = np.linalg.norm(q - I)
                        b2 = np.linalg.norm(RI - q, axis=1)
                        tot = np.sqrt(dh ** 2 + (a2 + b2) ** 2)
                        a3 = tot * a2 / (a2 + b2)
                        b3 = tot - a3
                        sb = (a2 + b2) / tot
                        for i in np.where(ok)[0]:
                            ai, bi = float(a3[i]), float(b3[i])
                            L = ai * bi / (ai + bi) * sb[i] ** 2
                            D = _D(n, k, sb[i], L, phi[i], phid, R_face)
                            E = abs(D) * lam / (4 * np.pi * ai) * np.sqrt(ai / (bi * (ai + bi))) * R_wall ** (kk + m)
                            P[i] += E ** 2
        with np.errstate(divide="ignore"):
            corner[name] = 10 * np.log10(P)
    return corner


def diffraction(d, f, geom=None, h_tx=None, h_rx=None, R_face=1.0, right_angle=(), double=True,
                combo=0, R_wall=None):
    """受信点ごとの回折波レベル [dB]。

    戻り値 dict
        sum    : 4 つの角の電力和（diff_level9 に相当）
        max    : 一番強い角の値
        corner : 角ごとの値 {角名: 配列}（その角の縁のうち強い方）
    """
    """
    R_face      : 反射境界の項 d3・d4 に掛ける壁の反射係数の大きさ（Luebbers の経験的 UTD）。
                  1.0 で完全導体（既存の diff_level9 と同じ）。モデルの R とそろえるなら 0.40
    right_angle : 隅切りがあっても直角として扱う角の名前（例 ("C2-",)）
    double      : 隅切りのある角で 2 回回折（傾き回折）も計算し、1 回回折と強い方をとる
    combo       : > 0 なら、反射と組み合わせた回折を足す（TX 街路の壁で最大 combo 回反射してから回折、
                  回折してから RX 街路の壁で最大 combo 回反射。_combo_power）。角ごとに電力で合算する。
                  隅切りのある角では 1 回回折の縁だけを使う（2 回回折とは組み合わせない）
    R_wall      : combo の壁の反射係数（省略時は R_face）
    """
    g = geom or Geometry()
    if combo:
        corner = _combo_power(d, f, g, R_face, R_face if R_wall is None else R_wall, combo, combo, right_angle)
        P = sum(np.where(np.isfinite(v), 10 ** (v / 10), 0.0) for v in corner.values())
        with np.errstate(divide="ignore"):
            s_ = 10 * np.log10(P)
        return dict(sum=s_, max=np.max(np.vstack(list(corner.values())), axis=0), corner=corner)
    h_tx = g.h_tx if h_tx is None else h_tx
    h_rx = g.h_rx if h_rx is None else h_rx
    dh = h_tx - h_rx
    lam = 3e8 / f
    k = 2 * np.pi / lam
    rx = g.receivers(d)
    tx = g.tx
    M = len(rx)
    corner = {}
    edges_all = corner_edges(g)
    if right_angle:
        g0 = Geometry(C=0.0, w1=g.w1, w2=g.w2, w3=g.w3, w4=g.w4, x1=g.x1)
        e0 = corner_edges(g0)
        for nm in right_angle:
            edges_all[nm] = e0[nm]
    for name, edges in edges_all.items():
        best = np.full(M, -np.inf)
        for edge in edges:
            q = edge[0]
            n, phid, phi, ok = _edge_params(edge, tx, rx)
            ok &= ~_blocked(np.broadcast_to(tx, rx.shape), np.broadcast_to(q, rx.shape), g.walls, set())
            ok &= ~_blocked(np.broadcast_to(q, rx.shape), rx, g.walls, set())
            a2 = np.linalg.norm(q - tx)
            b2 = np.linalg.norm(rx - q, axis=1)
            tot = np.sqrt(dh ** 2 + (a2 + b2) ** 2)
            a3 = tot * a2 / (a2 + b2)
            b3 = tot - a3
            sb = (a2 + b2) / tot
            lev = np.full(M, -np.inf)
            for i in np.where(ok)[0]:
                ai, bi = float(a3[i]), float(b3[i])
                L = ai * bi / (ai + bi) * sb[i] ** 2
                D = (d1(n, k, sb[i], L, phi[i], phid) + d2(n, k, sb[i], L, phi[i], phid)
                     - R_face * (d3(n, k, sb[i], L, phi[i], phid) + d4(n, k, sb[i], L, phi[i], phid)))
                E = D * lam / (4 * np.pi * ai) * np.sqrt(ai / (bi * (ai + bi)))
                if abs(E) > 0:
                    lev[i] = 20 * np.log10(abs(E))
            best = np.maximum(best, lev)
        if double and name not in right_angle and len(edges) == 2:
            best = np.maximum(best, double_diffraction(d, f, g, name, R_face))
        corner[name] = best
    P = sum(np.where(np.isfinite(v), 10 ** (v / 10), 0.0) for v in corner.values())
    with np.errstate(divide="ignore"):
        s = 10 * np.log10(P)
    return dict(sum=s, max=np.max(np.vstack(list(corner.values())), axis=0), corner=corner)
