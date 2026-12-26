# -*- coding: utf-8 -*-
"""诊断谱减法：STFT/ISTFT 往返是否保幅？扣除是否真的在压制？

三个最小检验：
  1. 恒等性：istft(stft(x)) 与 x 的回归系数是否 ≈ 1
  2. 压制性：对纯静窗做谱减，输出能量应 < 输入能量
  3. 尺度：噪声 PSD 的量级是否与测试窗的功率谱同量级
"""

import numpy as np
from scipy.signal import stft, istft

from dataset import InSightMultiModal, _day_index
from preprocess import load_arrivals, load_event_types, FS

NPSEG, NOVER = 512, 448


def st(x, boundary=None):
    return stft(x, fs=FS, nperseg=NPSEG, noverlap=NOVER,
                boundary=boundary, padded=False)


def ist(Z, boundary=None):
    return istft(Z, fs=FS, nperseg=NPSEG, noverlap=NOVER, boundary=boundary)


def reg(y, x):
    return float((y * x).sum() / ((x * x).sum() + 1e-30))


def main():
    days = _day_index()
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(days, arr, typ, mode="val", n_per_day=2)
    qi = [i for i, it in enumerate(ds.items) if it[2] == 0]
    x3 = ds[qi[0]]["x_low"].numpy()
    x = x3[0]
    print("test window: len %d  std %.4f" % (len(x), x.std()))

    for bnd in (None, "zeros"):
        f, t, Z = st(x, boundary=bnd)
        _, y = ist(Z, boundary=bnd)
        y = y[:len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))
        print("\nboundary=%s" % bnd)
        print("  stft shape %s  istft len %d" % (Z.shape, len(y)))
        print("  roundtrip reg coefficient = %.4f  (should be 1.0)" % reg(y, x))
        print("  std in %.4f  std out %.4f" % (x.std(), y.std()))

    # 功率谱量级
    f, t, Z = st(x)
    P = np.abs(Z) ** 2
    print("\npower level: test window mean P = %.6e" % P.mean())
    print("  bins in 0.02-0.3 Hz: %s"
          % np.round(f[(f >= 0.02) & (f <= 0.3)], 3))
    print("  per-bin mean P in band: %s"
          % np.array2string(P[(f >= 0.02) & (f <= 0.3)].mean(axis=1),
                            precision=3))

    # 静窗 vs 事件窗的功率谱对比
    ei = [i for i, it in enumerate(ds.items) if it[2] == 1]
    if ei:
        xe = ds[ei[0]]["x_low"].numpy()[0]
        _, _, Ze = st(xe)
        Pe = np.abs(Ze) ** 2
        band = (f >= 0.02) & (f <= 0.3)
        print("\nquiet vs event in-band mean power ratio per bin:")
        print("  %s" % np.array2string(Pe[band].mean(axis=1)
                                       / (P[band].mean(axis=1) + 1e-30),
                                       precision=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
