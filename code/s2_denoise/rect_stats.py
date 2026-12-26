# -*- coding: utf-8 -*-
"""统计真实静窗的直线度（rect）分布，用来替换凭猜的 rect_target。

为什么要先测：
  losses.py 里 rect_target=0.85 是假设"火星低频噪声高度线性"。
  如果实测静窗 rect 只有 0.5，这个约束会把网络逼向"输出漂亮但不真的波形"。
  正确做法：rect_target 取静窗分布的 10-20 分位，只惩罚明显低于常态的预测。

输出：
  静窗 / 事件窗 的 rect 均值、分位数；以及建议的 rect_target。

用法：
    python rect_stats.py
"""

import numpy as np
import torch

from losses import rectilinearity
from dataset import InSightMultiModal, _day_index
from preprocess import load_arrivals, load_event_types


def stats(x, name):
    if x.numel() == 0:
        print("  %-10s (empty)" % name)
        return None
    a = x.numpy()
    d = dict(name=name, mean=float(a.mean()), p10=float(np.percentile(a, 10)),
             p20=float(np.percentile(a, 20)), p50=float(np.percentile(a, 50)),
             p90=float(np.percentile(a, 90)), n=len(a))
    print("  %-10s n=%-5d mean %.3f  p10 %.3f  p20 %.3f  p50 %.3f  p90 %.3f"
          % (name, d["n"], d["mean"], d["p10"], d["p20"], d["p50"], d["p90"]))
    return d


def main():
    torch.manual_seed(0)
    days = _day_index()
    k = max(2, len(days) * 3 // 4)
    va_days = days[k:]
    print("val days:", len(va_days))

    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(va_days, arr, typ, mode="val", n_per_day=40)
    print("windows:", len(ds))

    rq, re_ = [], []
    for i in range(len(ds)):
        b = ds[i]
        lo = b["x_low"].unsqueeze(0)
        r = rectilinearity(lo)
        if r.numel() == 0:
            continue
        if float(b["is_event"]) > 0.5:
            re_.append(float(r.mean()))
        else:
            rq.append(float(r.mean()))

    # 也看事件窗内的 rect（用同一个度量，但事件窗本身含事件）
    print("\n=== rect on REAL low-band 3C ===")
    dq = stats(torch.tensor(rq) if rq else torch.tensor([]), "quiet")
    de = stats(torch.tensor(re_) if re_ else torch.tensor([]), "event")

    if dq:
        print("\n=== suggested rect_target ===")
        print("  现在 losses.py 默认 0.85（凭猜）")
        print("  取静窗 p10 = %.3f" % dq["p10"])
        print("  取静窗 p20 = %.3f" % dq["p20"])
        print("  -> 建议 rect_target = %.2f （静窗 p10）"
              % round(dq["p10"], 2))
        print("  理由：只惩罚明显低于真实噪声常态的预测，不逼网络输出'过度线性'的假波形")

    # 顺带看：白噪声与纯线性参照
    t = torch.randn(4, 3, 1200)
    print("\nreference: white noise rect = %.3f"
          % float(rectilinearity(t).mean()))
    d = torch.randn(4, 1, 1200)
    lin = d * torch.tensor([1.0, 0.6, 0.4]).view(1, 3, 1)
    print("reference: pure linear rect = %.3f"
          % float(rectilinearity(lin).mean()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
