# -*- coding: utf-8 -*-
"""E21 之八：rise 度量的合成自检。

在合成白噪声上注入一个已知幅度的台阶（后半段乘 R），看 rise(W) 能否线性还原 R。
若自检不过，l4_moon_step.py 的数值不可用。
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert

FS = 6.625
BAND = (0.5, 2.0)


def env(x, fs=FS, band=BAND):
    ny = fs / 2.0
    b, a = butter(4, [band[0] / ny, band[1] / ny], btype="band")
    return np.abs(hilbert(filtfilt(b, a, x - np.mean(x))))


def main():
    rng = np.random.default_rng(0)
    n = int(600 * FS)
    x = rng.normal(size=n)
    y = env(x)
    i, w = int(300 * FS), int(15 * FS)
    print("R   measured rise   normalized")
    base = None
    for R in (1.0, 1.5, 2.0, 4.0):
        z = y.copy()
        z[i + w:i + 2 * w] *= R
        j = i + w
        pre, post = z[j - w:j].mean(), z[j:j + w].mean()
        r = post / pre
        if R == 1.0:
            base = r
        print("%.1f  %.2f            %.2f" % (R, r, r / base))


if __name__ == "__main__":
    main()
