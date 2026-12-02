# ストリートキャニオン環境におけるマイクロ波帯伝搬損失モデル

東京電機大学 システムデザイン工学研究科 松村 昇依（指導教員 北 直樹）

交差点を曲がって見通し外の道路へ進む端末の伝搬損失を、支配的な到来波に着目して
① 直接波領域・② 反射波領域・③ 合成波領域の 3 領域で表すモデル。
境界点は基地局の鏡像と隅切りの頂点を結ぶ直線から閉じた式で求め、
②と③の境界は隅切りを曲率半径 3 m の円柱面（RS モデル）とみなした反射波との切り替わりで確認した。

## 中身

| パス | 内容 |
|---|---|
| `梗概/` | 後期セミナー梗概（PDF） |
| `code/region_formulas.py` | 境界点の式 `boundary()` と 3 領域の推定式 `model_formula_geom()`、③の傾きの最小二乗 `fit_far_slope()` |
| `code/rounded_corner.py` | 隅切りを円柱面とみなした反射（発散係数つき） |
| `code/raytrace2d.py` | 交差点の 2 次元鏡像法レイトレーサ（推定式との照合用） |
| `code/far_region.py` | 切り替わり点 X_rs と、そこでのレベル |
| `code/measurements.py` | 実測データ（文献 Masui et al., IEEE VTC 2001 の図から読み取った値） |
| `code/plot_*.py` | 梗概の図の作図 |
| その他 | 上のモジュールが使う共通部品（定数 `model2d.py` など） |

## 使い方

```bash
cd code
pip install -r requirements.txt
python3 plot_kogai_figs.py          # 梗概の図（出力は ../figs_archive/）
python3 plot_boundaries_explain.py  # 上空図
```

主な条件：基地局-交差点間距離 64 m、TX 街路幅 11 m、RX 街路幅 35 m、隅切り 3 m、反射係数 0.40。
