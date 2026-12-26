# -*- coding: utf-8 -*-
"""最小检验：fit_ica 在纯合成数据上能否还原已知源。

如果这一步都失败，说明实现有 bug，与火星数据无关。
"""

import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.decomposition import FastICA

SR = 100.0
NB = 6000
PG = 2000


def bp(x, lo=0.5, hi=2.0):
    ny = SR / 2.0
    b, a = butter(4, [lo / ny, min(hi / ny, 0.99)], btype="band")
    return filtfilt(b, a, x - np.mean(x))


def ricker(n, f0, center):
    t = (np.arange(n) - center) / SR
    a = (np.pi * f0 * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return abs(np.sum(a * b)) / (np.sqrt(np.sum(a * a) * np.sum(b * b)) + 1e-30)


def main():
    rng = np.random.default_rng(0)

    s1 = ricker(NB, 1.2, PG)
    s1 = s1 / np.max(np.abs(s1))
    s2 = rng.laplace(0, 1.0, NB)
    s3 = rng.laplace(0, 1.0, NB)
    S = np.vstack([s1, s2, s3])

    A = np.array([[0.9, 0.35, 0.2],
                  [0.3, 0.85, 0.25],
                  [0.15, 0.3, 0.8]])
    X = A @ S

    print("--- case 1: no filtering, no extra noise ---")
    ica = FastICA(n_components=3, whiten="unit-variance", max_iter=1000,
                  tol=1e-5, random_state=0)
    Sh = ica.fit_transform(X.T).T
    for i in range(3):
        print("  IC%d vs s1 %.3f  s2 %.3f  s3 %.3f"
              % (i, corr(Sh[i], s1), corr(Sh[i], s2), corr(Sh[i], s3)))

    print("--- case 2: bandpass applied (as in the real pipeline) ---")
    Xb = np.vstack([bp(r) for r in X])
    ica2 = FastICA(n_components=3, whiten="unit-variance", max_iter=1000,
                   tol=1e-5, random_state=0)
    Sh2 = ica2.fit_transform(Xb.T).T
    for i in range(3):
        print("  IC%d vs s1 %.3f  s2 %.3f  s3 %.3f"
              % (i, corr(Sh2[i], s1), corr(Sh2[i], s2), corr(Sh2[i], s3)))

    print("--- case 3: add broadband noise to the mixture ---")
    Xn = Xb + rng.normal(0, 0.3 * np.std(Xb), Xb.shape)
    ica3 = FastICA(n_components=3, whiten="unit-variance", max_iter=1000,
                   tol=1e-5, random_state=0)
    Sh3 = ica3.fit_transform(Xn.T).T
    for i in range(3):
        print("  IC%d vs s1 %.3f  s2 %.3f  s3 %.3f"
              % (i, corr(Sh3[i], s1), corr(Sh3[i], s2), corr(Sh3[i], s3)))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
