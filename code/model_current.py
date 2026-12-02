"""現段階のモデル（2026-11-08）：各地点で一番強い到来波（支配波）を伝搬損失とする.

    L(d) = max( 直接波・反射波（レイトレースの支配波）, 回折波（UTD） )

  直接波・反射波 : raytrace2d.trace（正反射の鏡像法）。隅切りは実測交差点の値 model2d.C_SITE
                   （北東・北西・南西 2.8 m、南東 0）、反射係数は一定 R = 0.40
                   （北先生の論文の −8 dB/反射。根拠は Bramley & Cherry 1973）
  回折波         : model3d_simple.run_model_3d の diff_level9（4 つの角の UTD 回折の電力和）。
                   交差点の角から先（d > x1）だけ使う

境界 X_dr・X_rd は与えず、どの波が一番強いかの結果として決まる（source で返す）。
既存の final_model（反射波 = RX 街路だけの反射、回折波 = X_rd から 40 dB/decade）とは別物で、
既存のモデルとゴールデン値は変えていない。

注意
  ・隅切り面は 2.8 m と小さいが、鏡像法では大きさによらず正反射の強さで返る
    （フレネルゾーンの欠けを考えない）。遠方の隅切りの窓は強めに出る可能性がある。
  ・UTD の角は直角のまま（隅切りの形を回折に反映していない）。
"""
import numpy as np

from model2d import C_SITE, X1_DEFAULT
from model3d_simple import run_model_3d
from raytrace2d import Geometry, trace, family

R_CURRENT = 0.40


def current_model(d, f, R=R_CURRENT, C=C_SITE, n_max=6, h_tx=2.5, h_rx=1.7):
    """戻り値 dict
        level  : 伝搬損失 [dB]（受信レベル基準の負値）
        source : 支配波の種類（"LOS" / "TX+RX" / "隅切り" / "RX" / "回折"）
        label  : レイトレースの経路ラベル（回折のときは ""）
        refl   : 直接波・反射波の支配波レベル、diff : 回折波レベル
    """
    d = np.atleast_1d(np.asarray(d, float))
    g = Geometry(C=C, h_tx=h_tx, h_rx=h_rx)
    r = trace(d, f, R=R, geom=g, n_max=n_max)
    refl = r["level"]
    u = run_model_3d(f=f, R=R, h_tx=h_tx, h_rx=h_rx, dx=0.5)
    diff = np.interp(d, u["x_axis"], u["diff_level9"])
    diff = np.where(d > X1_DEFAULT, diff, -np.inf)
    use_diff = diff > refl
    fam = np.array([family(lb) if lb else "" for lb in r["label"]], dtype=object)
    source = np.where(use_diff, "回折", fam)
    label = np.where(use_diff, "", r["label"])
    return dict(level=np.maximum(refl, diff), source=source, label=label,
                refl=refl, diff=diff)


def segments(d, source, min_len=0.0):
    """支配波の種類が続く区間 [(始め, 終わり, 種類), ...]。"""
    out, s0, cur = [], d[0], source[0]
    for a, s in zip(d[1:], source[1:]):
        if s != cur:
            out.append((float(s0), float(a), cur)); s0, cur = a, s
    out.append((float(s0), float(d[-1]), cur))
    return [x for x in out if x[1] - x[0] >= min_len]


# =====================================================================
# 版 2（2026-11-08）：回折波 = 角ごとの UTD（4 角とも直角）＋ 周波数ごとの平行移動
# =====================================================================
#   L(d) = 直接波・反射波（レイトレース、隅切り面では反射させない）   d ≦ X_rd
#          回折波 UTD(d, f) + ΔL(f)                                     d > X_rd
#   X_rd = 反射波が回折波以上になる最後の点（周波数で変わる）
#   ΔL(f) = DL_A + DL_B · log10(f / 3.35 GHz)
#
# なぜ隅切り面で反射させないか
#   隅切り面は幅 約 4 m しかなく、遠くの受信点では第 1 フレネルゾーンより小さいので、鏡像法の正反射の
#   強さでは返らない（窓が実測より 5〜25 dB 高かった）。窓を外す方が実測と合う（RMS 7.3 → 3.8 dB、
#   3.35 GHz）。隅切りの形は、遮る壁としては残している。
# ΔL の決め方
#   3.35 GHz と 15.75 GHz それぞれで、71〜400 m の実測に対するモデルの二乗平均誤差が最小になる
#   平行移動量を求め（fit_offset）、その 2 点を log10 f の 1 次式で結んだ。
#   UTD（完全導体のくさび、壁の凹凸なし）は実測より低く、周波数が高いほど差が大きい。
#   8.45 GHz（精度に注意）の最適値は +5.5 dB で、この式（+16.9 dB）から外れる。
DL_A = 11.3     # [dB]  3.35 GHz での平行移動量
DL_B = 13.8     # [dB/decade]  (20.6 − 11.3) / log10(15.75 / 3.35)
F_REF = 3.35e9


def diff_offset(f):
    """回折波の平行移動量 ΔL(f) [dB]。"""
    return DL_A + DL_B * np.log10(f / F_REF)


def _combine(d, refl, diff, fam, labels):
    """X_rd = 交差点より先で反射波（直接波を含む）が回折波以上になる最後の点。
    d ≦ X_rd はレイトレースの値、d > X_rd は回折波。交差点のすぐ先で UTD が影の境界で
    跳ね上がる部分（平行移動すると直接波より強くなる）は使わない。"""
    after = d > X1_DEFAULT
    win = np.where(after & (refl >= diff))[0]
    x_rd = float(d[win[-1]]) if len(win) else float(X1_DEFAULT)
    use_diff = d > x_rd
    level = np.where(use_diff, diff, refl)
    return dict(level=level, source=np.where(use_diff, "回折", fam),
                label=np.where(use_diff, "", labels), x_rd=x_rd)


def current_model_v2(d, f, R=R_CURRENT, C=C_SITE, n_max=6, offset=None):
    """版 2 のモデル。戻り値 dict: level, source, label, refl, diff（平行移動後）, offset, x_rd。"""
    from utd_corner import diffraction
    d = np.atleast_1d(np.asarray(d, float))
    g = Geometry(C=C)
    r = trace(d, f, R=R, geom=g, n_max=n_max, no_reflect={"C"})
    refl = r["level"]
    dl = diff_offset(f) if offset is None else offset
    diff = diffraction(d, f, Geometry(C=0), R_face=R)["sum"] + dl
    diff = np.where(d > X1_DEFAULT, diff, -np.inf)
    fam = np.array([family(lb) if lb else "" for lb in r["label"]], dtype=object)
    out = _combine(d, refl, diff, fam, r["label"])
    out.update(refl=refl, diff=diff, offset=dl)
    return out


def fit_offset(dm, ym, f, R=R_CURRENT, C=C_SITE, lo=71.0, hi=400.0, grid=np.arange(-5, 35, 0.1)):
    """実測 (dm, ym) に対して、lo〜hi m の二乗平均誤差が最小になる平行移動量を探す
    （X_rd も平行移動量に応じて決め直す）。"""
    s = (dm > lo) & (dm <= hi)
    d = np.sort(np.unique(np.concatenate([dm[s], np.linspace(X1_DEFAULT + 0.5, hi, 400)])))
    base = current_model_v2(d, f, R=R, C=C, offset=0.0)
    fam = base["source"]

    def err(sh):
        lv = _combine(d, base["refl"], base["diff"] + sh, fam, base["label"])["level"]
        return np.mean((np.interp(dm[s], d, lv) - ym[s]) ** 2)
    return float(min(grid, key=err))


# =====================================================================
# 版 3（2026-11-09）：実測を使わず、UTD から X_rd と回折波の傾きを決める
# =====================================================================
#   X_rd   = 反射波（レイトレース）が UTD（平行移動なし）以上になる最後の点
#   d ≦ X_rd : 直接波・反射波（レイトレース）
#   d > X_rd : L(X_rd) − T(f)·log10(d / X_rd)
#   L(X_rd)  = X_rd での反射波のレベル（卒論と同じく X_rd でつなぐ）
#   T(f)     = UTD を X_rd〜400 m で log10 d の 1 次式に当てはめた傾き [dB/decade]
#   UTD は 4 角とも直角、反射と組み合わせた回折を含む（2026-11-09 追加、utd_corner の combo）
N_COMBO = 6   # 反射と組み合わせた回折：TX 街路・RX 街路の壁での反射をそれぞれ最大 6 回（4 回で収束）


def current_model_v3(d, f, R=R_CURRENT, C=C_SITE, n_max=6, d_fit_max=400.0, combo=N_COMBO):
    from utd_corner import diffraction
    d = np.atleast_1d(np.asarray(d, float))
    g = Geometry(C=C)
    grid = np.linspace(X1_DEFAULT + 0.5, d_fit_max, 1343)
    r = trace(grid, f, R=R, geom=g, n_max=n_max, no_reflect={"C"})
    ut = diffraction(grid, f, Geometry(C=0), R_face=R, combo=combo)["sum"]
    win = np.where(r["level"] >= ut)[0]
    i = win[-1] if len(win) else 0
    x_rd, L_rd = float(grid[i]), float(r["level"][i])
    s = grid > x_rd
    T = float(-np.polyfit(np.log10(grid[s] / x_rd), ut[s], 1)[0])
    rd = trace(d, f, R=R, geom=g, n_max=n_max, no_reflect={"C"})
    fam = np.array([family(lb) if lb else "" for lb in rd["label"]], dtype=object)
    use_diff = d > x_rd
    level = np.where(use_diff, L_rd - T * np.log10(np.maximum(d, x_rd) / x_rd), rd["level"])
    return dict(level=level, source=np.where(use_diff, "回折", fam), x_rd=x_rd, L_rd=L_rd, T=T)


# =====================================================================
# 版 4（2026-11-22）：直接波 → 反射波 → 隅切り（曲面の角）での反射・合成の領域（傾き一定）
# =====================================================================
#   d ≦ X : 直接波・反射波（レイトレース、R = 0.40、隅切り C_SITE、隅切り面では反射させない）
#   d > X : L(X) − A·log10(d / X)
#   X     : 反射波が、左上ビルの曲面の角（曲率半径 a = 3 m）での反射に最後に勝つ点（far_region.switch_and_level）
#   L(X)  : X での曲面の角での反射のレベル（発散係数 D^r を含む。周波数は自由空間損失の分でここに入る）
#   A     : 傾き。周波数によらない一定値（実測論文 [3]：減衰係数に周波数依存なし）。既定 40 dB/decade
#           （根拠の候補は ITU-R P.1411-12 §4.1.1 の市街地・高層・見通し外 α = 4.00。ただし直線距離で定義）
A_FAR = 40.0


def current_model_v4(d, f, R=R_CURRENT, A=A_FAR):
    from far_region import switch_and_level
    d = np.atleast_1d(np.asarray(d, float))
    X, LX = switch_and_level(f, R=R)
    r = trace(d, f, R=R, geom=Geometry(C=C_SITE), n_max=6, no_reflect={"C"})
    fam = np.array([family(lb) if lb else "" for lb in r["label"]], dtype=object)
    far = d > X
    level = np.where(far, LX - A * np.log10(np.maximum(d, X) / X), r["level"])
    return dict(level=level, source=np.where(far, "隅切り・合成", fam), X=X, LX=LX, A=A, refl=r["level"])
