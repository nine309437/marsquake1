# -*- coding: utf-8 -*-
"""去掉 caption 里手写的编号前缀（LaTeX 会自动编号，前缀导致 "表 1: 表 1 ..."）。"""

import io
import re
import os

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(HERE, "paper", "S2_结论.tex")

s = io.open(P, encoding="utf-8").read()
before = s.count("\\caption{")

s2 = re.sub(r"\\caption\{表\s*\d+\s*\\quad\s*", r"\\caption{", s)
s2 = re.sub(r"\\caption\{图\s*\d+\s*\\quad\s*", r"\\caption{", s2)

io.open(P, "w", encoding="utf-8", newline="\n").write(s2)
print("captions before:", before)
print("still prefixed:", len(re.findall(r"\\caption\{(表|图)\s*\d+", s2)))
print("ok")
