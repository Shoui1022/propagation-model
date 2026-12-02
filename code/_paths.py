# -*- coding: utf-8 -*-
"""プロジェクト内のパスを一元管理する小さなヘルパー。

なぜ必要か
----------
2026-07-26 の整理で、コードは code/、図は figs/ figs_archive/、
データは data/ に分かれた。plot_*.py の多くは
    plt.savefig("○○.png")
のように相対パスで保存しているため、そのままだと code/ に図が出てしまう。

使い方（plot_*.py の先頭に 1 行）
--------------------------------
    import _paths; _paths.use_figs_dir()

これで
  - code/ が sys.path に入る（model3d_simple 等を import できる）
  - カレントディレクトリが figs/ になる（相対 savefig が figs/ に出る）

図をアーカイブ側に出したいスクリプトは use_figs_dir(archive=True) を使う。
明示的にパスを組み立てたい場合は fig("○○.png") / data("○○.csv") を使う。
"""
import os
import sys

CODE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(CODE)
FIGS = os.path.join(PROJ, "figs")
FIGS_ARCHIVE = os.path.join(PROJ, "figs_archive")
DATA = os.path.join(PROJ, "data")
DATA_QPC = os.path.join(DATA, "qpc_archive")
DOCS = os.path.join(PROJ, "docs")

for _d in (FIGS, FIGS_ARCHIVE, DATA, DATA_QPC):
    os.makedirs(_d, exist_ok=True)

if CODE not in sys.path:
    sys.path.insert(0, CODE)


def use_figs_dir(archive=False):
    """カレントディレクトリを figs/ (または figs_archive/) に移す。"""
    target = FIGS_ARCHIVE if archive else FIGS
    os.chdir(target)
    return target


def fig(name, archive=False):
    """図の保存先フルパスを返す。"""
    return os.path.join(FIGS_ARCHIVE if archive else FIGS, name)


def data(name):
    """データファイルのフルパスを返す。"""
    return os.path.join(DATA, name)
