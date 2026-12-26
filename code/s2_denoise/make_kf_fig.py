# -*- coding: utf-8 -*-
"""Mechanism figure for the Kalman test: gain curves, KF vs hp.

The point of the figure: the oracle Kalman gain is nearly flat across the whole
0.02-0.30 Hz band (spread 1.3x), while the 4th-order 0.08 Hz high-pass spans
0.06 -> 1.00 (17.6x). A flat gain is a pure scaler, so a = b and s = 0 by
construction - which is what the injection test found (-0.020 / -0.029).

Reads paper/data_kf_gain.csv (written by kf_test.py); refuses to run without it.

Console output is ASCII-only.
"""

import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, "paper")
SRC = os.path.join(OUT, "data_kf_gain.csv")

if not os.path.exists(SRC):
    sys.stdout.write("missing %s - run code/s2_denoise/kf_test.py first\n" % SRC)
    sys.exit(1)

# the file carries a provenance comment line, then the header
f, g06, g10, ghp, snr = np.loadtxt(SRC, delimiter=",", skiprows=2, unpack=True)

fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.7))

ax[0].plot(f, ghp, "o-", color="#c0392b", ms=4, lw=1.4, label="hp 0.08 Hz (4th order)")
ax[0].plot(f, g10, "s-", color="#1f4e79", ms=4, lw=1.4, label="oracle Kalman, K=1.0")
ax[0].plot(f, g06, "^--", color="#1f4e79", ms=4, lw=1.0, alpha=0.65,
           label="oracle Kalman, K=0.6")
ax[0].set_xlabel("frequency (Hz)")
ax[0].set_ylabel("gain  |H(f)|")
ax[0].set_ylim(0, 1.08)
ax[0].set_title("gain curves in the analysis band", fontsize=9)
ax[0].legend(fontsize=7, loc="center right")
ax[0].grid(alpha=0.25, lw=0.5)

ax[1].axhline(0, color="#888888", lw=0.9)
ax[1].bar([0, 1, 2, 3], [0.185, 0.170, -0.020, -0.029],
          color=["#c0392b", "#c0392b", "#1f4e79", "#1f4e79"], width=0.6)
ax[1].set_xticks([0, 1, 2, 3])
ax[1].set_xticklabels(["hp0.08\nK=0.6", "hp0.08\nK=1.0",
                       "Kalman\nK=0.6", "Kalman\nK=1.0"], fontsize=8)
ax[1].set_ylabel("selectivity  s = a - b")
ax[1].set_title("injection result (32 quiet windows)", fontsize=9)
ax[1].grid(alpha=0.25, lw=0.5, axis="y")
for x, v in zip([0, 1, 2, 3], [0.185, 0.170, -0.020, -0.029]):
    ax[1].text(x, v + (0.008 if v >= 0 else -0.016), "%+.3f" % v,
               ha="center", fontsize=8)

fig.tight_layout()
p = os.path.join(OUT, "fig_kf.png")
fig.savefig(p, dpi=220)
sys.stdout.write("saved %s\n" % p)
sys.stdout.write("spread KF K=0.6: %.2fx   KF K=1.0: %.2fx   hp: %.2fx\n"
                 % (g06.max() / g06.min(), g10.max() / g10.min(),
                    ghp.max() / ghp.min()))
