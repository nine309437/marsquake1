# -*- coding: utf-8 -*-
"""复核 e14 偏振图脚本的 70 事件截断是否影响了效应量：用全样本重跑，不改动既有图件。

做法：导入 make_polar_fig2，把 NMAX 放大、FIGS 指到临时目录，仅取数值。
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_polar_fig2 as m

tmp = os.path.join(tempfile.gettempdir(), "polar_full_check")
os.makedirs(tmp, exist_ok=True)
m.FIGS = tmp
m.NMAX = 100000

sys.exit(m.main())
