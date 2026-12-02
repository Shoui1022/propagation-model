# -*- coding: utf-8 -*-
"""
=========================================================================
raytrace2d.py  ―  交差点の 2 次元鏡像法レイトレーサ（正反射のみ）
=========================================================================
役割
    既存モデル（model3d_simple / model_utils）は「RX 街路の両壁で反射する波」
    だけを考え、n 回反射波の到達限界 X_2,n を式で求めている。
    このモジュールは交差点を多角形の壁で表し、
        ・TX 街路（X_1 側）の壁での反射（橙のパス）
        ・隅切りした角の面での反射（赤のパス）
        ・それらと RX 街路の反射の組み合わせ
    を鏡像法で総当たりに探す。各受信点でいちばん強いパスを支配波とする
    （支配的な到来波の考え方は既存モデルと同じ）。

    既存コードは一切変更しない。独立したモジュールとして追加する。

反射の扱い
    すべて正反射（鏡面反射）とし、反射係数 R は全ての壁で同じ値を使う。
    実際の壁面は窓・柱などで散乱するが、多数のパスをならした平均的な
    ふるまいを正反射と一定の R で代表させる、という考え方。
    有限の面（隅切り面など）でのフレネルゾーンの欠けは考えない。

座標系（model3d_simple.py の式に合わせる）
    原点 : 交差点の中心
    TX 街路 : y 軸方向。-w1 ≦ x ≦ +w2。TX は (0, -x1)
    RX 街路 : x 軸方向。-w3 ≦ y ≦ +w4。端末は +x 側へ進む
    見通しを決める角 : (w2, -w3)。model3d_simple の x2 = w2·x1/(x1 - w3) と同じ
    ※ 上空図（plot_raytrace_top.py）は w1 と w2 の表記が左右逆。今回の寸法は
      w1 = w2 なので数値は同じになる。

隅切り
    交差点に面した 4 つの角を 45° で C [m] 切り欠く（C = 0 で直角）。
    C は数値（4 つの角に同じ値）か、角ごとの辞書 {"C1-": .., "C1+": .., "C2-": .., "C2+": ..}。
    辞書で省いた角は 0。実測交差点の値は model2d.C_SITE（地理院地図 Vector の道路縁から）。

受信点
    基地局からの移動距離 d で指定する（既存モデルの横軸と同じ）。
        d ≦ x1 : TX 街路の中心線上 (0, d - x1)
        d > x1 : RX 街路の中心線上 (d - x1, 0)

レベル
    L = 20 log10( R^n λ / (4π D) ),  D = sqrt(D_2D^2 + Δh^2)
    D_2D は鏡像から受信点までの距離（= 折れ線の全長）。高さの扱いは
    model3d_simple の unfold と同じ。

壁の名前（3 文字）
    1 文字目  T = TX 街路の壁 / R = RX 街路の壁 / C = 隅切り面
    2 文字目  T なら 1（-x 側）/ 2（+x 側 = RX 側）、R なら 3（手前）/ 4（奥）
              C なら 1 / 2（T と同じ左右）
    3 文字目  - / +（交差点より手前側 / 奥側、または左 / 右）
    例 "T1-" = TX 街路の左壁（交差点より手前）＝ 橙のパスが反射する壁

使い方
    >>> from raytrace2d import Geometry, trace
    >>> g = Geometry(C=3.0)
    >>> res = trace(d_array, 3.35e9, R=0.47, geom=g, n_max=6)
    >>> res["level"]      # 各受信点の支配波のレベル [dB]
    >>> res["label"]      # 支配波の経路（例 "T1-|R4+"）
=========================================================================
"""
import numpy as np

from model2d import W1_DEFAULT, W2_DEFAULT, W3_DEFAULT, W4_DEFAULT, X1_DEFAULT

EPS = 1e-9
CORNERS = ("C1-", "C1+", "C2-", "C2+")


# =====================================================================
# 幾何
# =====================================================================
class Geometry:
    """十字路（隅切りつき）の壁の集合。"""

    def __init__(self, w1=W1_DEFAULT, w2=W2_DEFAULT, w3=W3_DEFAULT, w4=W4_DEFAULT,
                 x1=X1_DEFAULT, C=0.0,
                 h_tx=2.5, h_rx=1.7, L=3000.0):
        self.w1, self.w2, self.w3, self.w4 = w1, w2, w3, w4
        self.x1, self.L = x1, L
        if isinstance(C, dict):
            unknown = set(C) - set(CORNERS)
            if unknown:
                raise ValueError(f"角の名前が不正: {sorted(unknown)}（{CORNERS} のどれか）")
            self.Cs = {k: float(C.get(k, 0.0)) for k in CORNERS}
        else:
            self.Cs = {k: float(C) for k in CORNERS}
        # 4 つの角が同じなら self.C にその値、違えば None（一律の C を前提にする古いコード向け）
        vals = set(self.Cs.values())
        self.C = vals.pop() if len(vals) == 1 else None
        self.h_tx, self.h_rx = h_tx, h_rx
        self.tx = np.array([0.0, -x1])
        self.walls = self._build()

    def _build(self):
        w1, w2, w3, w4, L = self.w1, self.w2, self.w3, self.w4, self.L
        c1m, c1p, c2m, c2p = (self.Cs[k] for k in ("C1-", "C1+", "C2-", "C2+"))
        s = 1 / np.sqrt(2)
        W = []

        def add(name, p0, p1, n):
            W.append(dict(name=name, kind=name[0], p0=np.array(p0, float),
                          p1=np.array(p1, float), n=np.array(n, float)))
        # n は街路側を向く法線
        add("T2-", (w2, -L), (w2, -w3 - c2m), (-1, 0))      # 右下のビル
        add("R3+", (w2 + c2m, -w3), (L, -w3), (0, 1))
        add("T2+", (w2, w4 + c2p), (w2, L), (-1, 0))        # 右上のビル
        add("R4+", (w2 + c2p, w4), (L, w4), (0, -1))
        add("T1-", (-w1, -L), (-w1, -w3 - c1m), (1, 0))     # 左下のビル
        add("R3-", (-L, -w3), (-w1 - c1m, -w3), (0, 1))
        add("T1+", (-w1, w4 + c1p), (-w1, L), (1, 0))       # 左上のビル
        add("R4-", (-L, w4), (-w1 - c1p, w4), (0, -1))
        if c2m > 0:
            add("C2-", (w2, -w3 - c2m), (w2 + c2m, -w3), (-s, s))
        if c2p > 0:
            add("C2+", (w2, w4 + c2p), (w2 + c2p, w4), (-s, -s))
        if c1m > 0:
            add("C1-", (-w1, -w3 - c1m), (-w1 - c1m, -w3), (s, s))
        if c1p > 0:
            add("C1+", (-w1, w4 + c1p), (-w1 - c1p, w4), (s, -s))
        return W

    def receivers(self, d):
        """移動距離 d [m] → 受信点の座標 (M, 2)。"""
        d = np.atleast_1d(np.asarray(d, float))
        P = np.zeros((len(d), 2))
        los = d <= self.x1
        P[los, 1] = d[los] - self.x1
        P[~los, 0] = d[~los] - self.x1
        return P


# =====================================================================
# 幾何の小道具
# =====================================================================
def _mirror(p, wall):
    """点 p を壁の直線について折り返す。"""
    n = wall["n"]
    return p - 2.0 * np.dot(p - wall["p0"], n) * n


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _hit_wall(A, B, wall):
    """線分 A→B（配列）と壁の直線の交点。
    戻り値 (Q, t, s)：Q = A + t(B-A) = p0 + s(p1-p0)。"""
    p0, p1 = wall["p0"], wall["p1"]
    r = B - A
    q = np.broadcast_to(p1 - p0, r.shape)
    den = _cross(r, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(p0 - A, q) / den
        s = _cross(p0 - A, r) / den
        Q = A + t[..., None] * r
    return Q, t, s


def _blocked(A, B, walls, skip):
    """線分 A→B が、skip 以外の壁の内部を横切るか（配列）。
    壁の端点をかすめるだけ（s = 0, 1）は遮られないとみなす。
    既存モデルの X_2,n は角をちょうどかすめる光線なので、これが必要。"""
    out = np.zeros(len(A), bool)
    for w in walls:
        if w["name"] in skip:
            continue
        _, t, s = _hit_wall(A, B, w)
        out |= (t > EPS) & (t < 1 - EPS) & (s > EPS) & (s < 1 - EPS)
    return out


# =====================================================================
# 鏡像の木
# =====================================================================
def _image_tree(tx, walls, n_max):
    """(鏡像の列, 壁番号の列) を反射回数 0..n_max まで列挙する。
    鏡像が壁の表側（街路側）にあるときだけ、その壁で反射できる。"""
    out = [([tx], [])]
    frontier = [([tx], [])]
    for _ in range(n_max):
        nxt = []
        for imgs, ws in frontier:
            I = imgs[-1]
            for k, w in enumerate(walls):
                if ws and ws[-1] == k:
                    continue
                if np.dot(I - w["p0"], w["n"]) <= EPS:
                    continue
                nxt.append((imgs + [_mirror(I, w)], ws + [k]))
        out += nxt
        frontier = nxt
    return out


# =====================================================================
# 本体
# =====================================================================
def trace(d, f, R=0.47, geom=None, n_max=6, keep_all=False, kinds=None,
          keep_points=False, no_reflect=None, material="concrete", pol="TE"):
    """各受信点で有効な正反射パスを探し、いちばん強いもの（支配波）を返す。

    引数
        d       : 移動距離 [m] の配列
        f       : 周波数 [Hz]
        R       : 反射係数。次のどれか
                  ・数値      全ての壁で共通（従来どおり）
                  ・辞書      壁の種類ごと {"T": .., "R": .., "C": ..}（T = TX 街路の壁、
                              R = RX 街路の壁、C = 隅切り面）。省いた種類は R_DEFAULT
                  ・"fresnel" 反射ごとに入射角からフレネル係数 |Γ_TE| を計算（コンクリート、
                              ITU-R P.2040-3）。material / pol で材料と偏波を変えられる
        material, pol : R="fresnel" のときの材料（reflection.ITU_P2040 のキー）と偏波
        geom    : Geometry（省略時は既存モデルと同じ寸法、隅切りなし）
        n_max   : 反射回数の上限
        keep_all: True なら有効な全パスも返す
        kinds   : 使ってよい壁の種類（例 {"R"} で RX 街路の壁だけ）。
                  None なら全て。既存モデルとの照合に使う。
        no_reflect : 反射させない壁の種類（例 {"C"} で隅切り面では反射しない）。
                  kinds と違い、その壁は遮るものとしては残る（隅切りの形は保ったまま、
                  隅切り面での反射だけを除きたいときに使う）。
        keep_points : True なら、有効なパスごとに折れ線の頂点（TX → 反射点 … →
                  受信点）も返す（paths の 4 番目の要素、形 (頂点数, M, 2)）。

    戻り値 dict
        level  : 支配波のレベル [dB]（有効パスがなければ -inf）
        n      : 支配波の反射回数
        label  : 支配波の経路（壁名を "|" でつないだもの。直接波は "LOS"）
        D      : 支配波の経路長（3 次元）[m]
        angles : 支配波の各反射の入射角 [°]（受信点ごとのタプル。壁の法線から、3 次元）
        paths  : keep_all=True のとき (label, n, level配列) のリスト
                 （keep_points=True なら (label, n, level配列, 頂点配列)）
    """
    g = geom or Geometry()
    lam = 3e8 / f
    dh = g.h_tx - g.h_rx
    P = g.receivers(d)
    M = len(P)
    block = [w for w in g.walls if (kinds is None or w["kind"] in kinds)]   # 遮る壁
    walls = [w for w in block if not (no_reflect and w["kind"] in no_reflect)]  # 反射する壁
    names_all = [w["name"] for w in walls]

    best = np.full(M, -np.inf)
    best_n = np.full(M, -1)
    best_D = np.full(M, np.nan)
    best_lab = np.array([""] * M, dtype=object)
    best_ang = np.empty(M, dtype=object)
    best_ang[:] = [()] * M
    paths = []
    if isinstance(R, str):
        if R.lower() != "fresnel":
            raise ValueError(f"R に文字列を渡すときは 'fresnel' のみ: {R!r}")
        from reflection import fresnel_abs
        r_of = lambda kind, th: fresnel_abs(material, f, th, pol)        # noqa: E731
    elif isinstance(R, dict):
        from model2d import R_DEFAULT
        unknown = set(R) - {"T", "R", "C"}
        if unknown:
            raise ValueError(f"R の辞書のキーは T / R / C: {sorted(unknown)}")
        r_of = lambda kind, th: np.full(th.shape, float(R.get(kind, R_DEFAULT)))  # noqa: E731
    else:
        r_of = lambda kind, th: np.full(th.shape, float(R))               # noqa: E731

    for imgs, ws in _image_tree(g.tx, walls, n_max):
        k = len(ws)
        valid = np.ones(M, bool)
        pts = [P]
        cur = P
        # 受信点から逆にたどり、各反射点を求める
        for j in range(k, 0, -1):
            w = walls[ws[j - 1]]
            A = np.broadcast_to(imgs[j], cur.shape)
            Q, t, s = _hit_wall(A, cur, w)
            valid &= (t > EPS) & (t < 1 - EPS) & (s >= -EPS) & (s <= 1 + EPS)
            if not valid.any():
                break
            cur = np.where(valid[:, None], Q, cur)
            pts.append(cur)
        if not valid.any():
            continue
        pts.append(np.broadcast_to(g.tx, P.shape))
        pts = pts[::-1]                      # TX → 反射点 … → 受信点
        names = [names_all[i] for i in ws]
        # 各区間が他の壁に遮られていないか
        for j in range(len(pts) - 1):
            skip = set()
            if j >= 1:
                skip.add(names[j - 1])
            if j < k:
                skip.add(names[j])
            idx = np.where(valid)[0]
            if len(idx) == 0:
                break
            bl = _blocked(pts[j][idx], pts[j + 1][idx], block, skip)
            valid[idx[bl]] = False
        if not valid.any():
            continue
        D2 = np.linalg.norm(P - imgs[-1], axis=1)
        D = np.sqrt(D2**2 + dh**2)
        # 各反射の入射角（壁の法線から）。経路は展開すると傾き dh/D2 の直線なので
        # 3 次元の cosθ = 2 次元の cosθ × D2/D
        amp = np.ones(M)
        angs = []
        for j in range(1, k + 1):
            w = walls[ws[j - 1]]
            v = pts[j] - pts[j - 1]
            nv = np.linalg.norm(v, axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                c2 = np.abs(v @ w["n"]) / nv
            c3 = np.clip(np.nan_to_num(c2) * D2 / D, 0.0, 1.0)
            th = np.arccos(c3)
            amp = amp * r_of(w["kind"], th)
            angs.append(np.degrees(th))
        with np.errstate(divide="ignore"):
            L = np.where(valid, 20 * np.log10(amp * lam / (4 * np.pi * D)), -np.inf)
        lab = "|".join(names) if k else "LOS"
        if keep_all:
            if keep_points:
                paths.append((lab, k, L, np.array([np.asarray(q) for q in pts])))
            else:
                paths.append((lab, k, L))
        m = L > best
        best = np.where(m, L, best)
        best_n = np.where(m, k, best_n)
        best_D = np.where(m, D, best_D)
        best_lab = np.where(m, lab, best_lab)
        if m.any():
            for i in np.where(m)[0]:
                best_ang[i] = tuple(float(a[i]) for a in angs)

    return dict(level=best, n=best_n, label=best_lab, D=best_D, angles=best_ang,
                paths=paths if keep_all else None, P=P)


def family(label):
    """経路ラベルを種類に分ける。
        LOS    : 直接波
        RX     : RX 街路の壁だけ（既存モデルの n 回反射波）
        TX+RX  : TX 街路の壁を含む（橙のパス）
        隅切り : 隅切り面を含む（赤のパス）
    """
    if label == "LOS":
        return "LOS"
    kinds = {name[0] for name in label.split("|")}
    if "C" in kinds:
        return "隅切り"
    if "T" in kinds:
        return "TX+RX"
    return "RX"
