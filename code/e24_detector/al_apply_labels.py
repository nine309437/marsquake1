# -*- coding: utf-8 -*-
"""把用户 2026-12-16 的目检结果写入 human_labels.csv。

用户原话：「5,42,45 有点像，其他都不是」
  → 5 / 42 / 45 : unsure
  → 其余 41 个未标注窗 : not_event
备注列注明来源与日期；已标过的 6 行（15/16/29/36 event、25/35 unsure）不动。
"""

import csv
import os

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = os.path.join(BASE, "data", "processed")
LAB = os.path.join(PROC, "human_labels.csv")
SHEET = os.path.join(PROC, "label_sheet_sorted.csv")

SOME_LIKE = {5, 42, 45}
NOTE = "用户人工标注 2026-12-16：有点像/其他都不是"


def main():
    rows = list(csv.DictReader(open(LAB, encoding="utf-8-sig")))
    fields = list(rows[0].keys())
    n_new = 0
    for r in rows:
        i = int(r["id"])
        if r["label"].strip():
            continue                     # 保留 12-13 的 6 个标签
        r["label"] = "unsure" if i in SOME_LIKE else "not_event"
        r["note"] = NOTE
        n_new += 1
    with open(LAB, "w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    if os.path.exists(SHEET):
        s = list(csv.DictReader(open(SHEET, encoding="utf-8-sig")))
        lab = {r["id"]: (r["label"], r["note"]) for r in rows}
        for r in s:
            if r["id"] in lab:
                r["label"], r["note"] = lab[r["id"]]
        with open(SHEET, "w", encoding="utf-8", newline="\n") as f:
            w = csv.DictWriter(f, fieldnames=list(s[0].keys()))
            w.writeheader()
            w.writerows(s)

    from collections import Counter
    cnt = Counter(r["label"] or "(空)" for r in rows)
    print("新写 %d 行；全表分布：%s" % (n_new, dict(cnt)))


if __name__ == "__main__":
    main()
