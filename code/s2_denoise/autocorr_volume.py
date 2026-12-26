# -*- coding: utf-8 -*-
"""A3: is data volume the remaining limiting factor for the 6.15 s / 10.6 s peaks?

The 30-day run (autocorr_reproduce.py) gave target peaks of amplitude 0.018-0.050
and a near-zero inter-component PCC. Amplitudes that small could simply mean "not
enough stacking". This script tests that directly:

  process ALL available days, and report the signal-to-noise ratio at the two
  target lags as a function of the number of days stacked. If the peaks are real,
  SNR must grow roughly as sqrt(N); if they are noise ripples, it stays flat.

Design choices
--------------
* Instrument response is NOT removed here. It could not be applied
  epoch-correctly anyway (the FDSN metadata carries 175 epochs, none matching
  most days), and peak TIMES are far less sensitive to it than amplitudes.
  Skipping it also makes a 415-day run affordable.
* Only the rotated Z component is band-passed; N and E are not needed for this
  test. Rotation itself is a cheap linear combination.
* Stacking uses the MEAN (incremental), not the median, so the accumulation fits
  in memory. RMS-based window selection already removes the transients that
  would bias a mean.
* SNR at lag t is  ACF(t) / MAD(3-16 s excluding +-1 s around the targets).
  Reporting a ratio avoids the "amplitude looks small" argument entirely.

Usage (run from code/s2_denoise):
    python autocorr_volume.py
"""

import os
import glob
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, "data", "raw", "insight")
OUT = os.path.join(ROOT, "paper")
INV = os.path.join(HERE, "elyse_bh_inv.xml")

FS = 20.0
F_LO, F_HI = 1.2, 8.9
WIN = 600.0
REJECT_Z = 3.0
TARGETS = (6.15, 10.6)
COMPS_IN = ("BHU", "BHV", "BHW")
MIN_NPTS = 20000
CHECKPOINTS = (10, 30, 60, 100, 150, 200, 300, 10 ** 9)
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))


def direction_matrix():
    from obspy import read_inventory
    inv = read_inventory(INV)
    seen = {}
    for net in inv:
        for sta in net:
            for ch in sta.channels:
                if ch.code in COMPS_IN and ch.code not in seen:
                    az, dip = np.deg2rad(ch.azimuth), np.deg2rad(ch.dip)
                    seen[ch.code] = [np.cos(dip) * np.cos(az),
                                     np.cos(dip) * np.sin(az),
                                     np.sin(dip)]
    if len(seen) != 3:
        return None
    return np.array([seen[c] for c in COMPS_IN])


def phase_acf(seg):
    z = hilbert(seg - seg.mean())
    u = z / (np.abs(z) + 1e-12)
    U = np.fft.fft(u)
    return (np.fft.ifft(np.abs(U) ** 2).real / len(u))[:len(u) // 2]


def snr_at(acf, lags, t, half=1.0):
    """ACF at the local maximum near t, divided by the tail MAD."""
    j = int(round(t * FS))
    a, b = max(0, j - int(half * FS)), min(len(acf), j + int(half * FS) + 1)
    if b <= a:
        return 0.0, np.nan
    k = a + int(np.argmax(acf[a:b]))
    m = (lags > 3.0) & (lags < 16.0)
    for tt in TARGETS:
        m &= np.abs(lags - tt) > half
    tail = acf[m]
    mad = float(np.median(np.abs(tail - np.median(tail)))) * 1.4826 + 1e-12
    return float(acf[k]) / mad, float(lags[k])


def main():
    M = direction_matrix()
    if M is None:
        log("direction matrix unavailable (%s)" % INV)
        return 1
    Minv = np.linalg.inv(M)
    log("direction matrix loaded; vertical row of the inverse: %s"
        % np.array2string(Minv[2], precision=4))

    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    tags = [os.path.basename(f).split(".")[4] for f in files]
    log("day files available: %d (%s .. %s)" % (len(tags), tags[0], tags[-1]))

    from obspy import read
    sos = butter(4, [F_LO / (FS / 2.0), F_HI / (FS / 2.0)], btype="band", output="sos")
    w = int(WIN * FS)

    acc = None
    nwin_total = 0
    ndays_used = 0
    rows = []
    ck = list(CHECKPOINTS)
    n_check = 0

    for i, t in enumerate(tags, 1):
        p = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % t)
        if not os.path.exists(p):
            continue
        try:
            st = read(p)
        except Exception:
            continue
        best = {}
        for tr in st:
            c = tr.stats.channel
            if c in COMPS_IN:
                if c not in best or tr.stats.npts > best[c].stats.npts:
                    best[c] = tr
        if any(c not in best or best[c].stats.npts < MIN_NPTS for c in COMPS_IN):
            continue
        n = min(best[c].stats.npts for c in COMPS_IN)
        u = np.vstack([np.asarray(best[c].data[:n], dtype=float) for c in COMPS_IN])
        if not np.all(np.isfinite(u)):
            continue
        z = Minv[2] @ (u - u.mean(axis=1, keepdims=True))
        try:
            zb = sosfiltfilt(sos, z)
        except Exception:
            continue

        segs = [zb[k * w:(k + 1) * w] for k in range(len(zb) // w)]
        segs = [s for s in segs if np.all(np.isfinite(s))]
        if not segs:
            continue
        rms = np.array([float(np.sqrt(np.mean(s ** 2))) for s in segs])
        med = float(np.median(rms))
        mad = float(np.median(np.abs(rms - med))) + 1e-30
        keep = np.abs((rms - med) / (1.4826 * mad)) < REJECT_Z
        used = [s for s, kk in zip(segs, keep) if kk]
        if not used:
            continue

        nn = min(len(used[0]) // 2, int(20 * FS))
        if acc is None:
            acc = np.zeros(nn)
        if nn < len(acc):
            continue
        for s in used:
            acc += phase_acf(s)[:nn]
            nwin_total += 1
        ndays_used += 1

        if ndays_used >= ck[n_check]:
            lags = np.arange(len(acc)) / FS
            mean = acc / max(1, nwin_total)
            vals = []
            for tt in TARGETS:
                r, lk = snr_at(mean, lags, tt)
                vals.append((tt, lk, r))
            rows.append(dict(days=ndays_used, wins=nwin_total,
                             snr6=vals[0][2], lag6=vals[0][1],
                             snr10=vals[1][2], lag10=vals[1][1],
                             acf6=float(mean[int(round(vals[0][1] * FS))]),
                             acf10=float(mean[int(round(vals[1][1] * FS))])))
            log("  days %4d  windows %6d  | 6.15s -> %5.2f s SNR %5.2f | "
                "10.6s -> %5.2f s SNR %5.2f"
                % (ndays_used, nwin_total, vals[0][1], vals[0][2],
                   vals[1][1], vals[1][2]))
            n_check += 1
            if n_check >= len(ck):
                break

    if acc is None:
        log("no data accumulated")
        return 1

    lags = np.arange(len(acc)) / FS
    mean = acc / max(1, nwin_total)
    log("")
    log("=" * 74)
    log("FINAL: %d days, %d windows" % (ndays_used, nwin_total))
    log("=" * 74)
    for tt in TARGETS:
        r, lk = snr_at(mean, lags, tt)
        log("  target %5.2f s : peak at %5.2f s   SNR = %.2f" % (tt, lk, r))
    m = (lags > 3.0) & (lags < 16.0)
    k = int(np.argmax(mean[m]))
    log("  global max 3-16 s : %5.2f s (SNR %.2f)"
        % (lags[m][k], snr_at(mean, lags, lags[m][k], half=0.5)[0]))

    log("")
    log("SCALING TEST (does SNR grow with N?)")
    if len(rows) >= 2:
        for a, b in zip(rows[:-1], rows[1:]):
            dn = b["wins"] - a["wins"]
            if dn <= 0:
                continue
            pred = np.sqrt(b["wins"] / a["wins"])
            log("  %4d -> %4d days : SNR(6.15) %.2f -> %.2f (sqrt law predicts x%.2f)"
                % (a["days"], b["days"], a["snr6"], b["snr6"], pred))
        r0, r1 = rows[0], rows[-1]
        obs = r1["snr6"] / max(r0["snr6"], 1e-9)
        pred = np.sqrt(r1["wins"] / r0["wins"])
        log("")
        log("  overall SNR(6.15) ratio observed = %.2f, sqrt-law = %.2f"
            % (obs, pred))
        if obs < 0.5 * pred:
            log("  -> SNR does NOT grow as expected: the feature is not accumulating")
        else:
            log("  -> SNR grows roughly as the sqrt law: more stacking does help")

    fig, ax = plt.subplots(1, 1, figsize=(7.4, 3.9))
    ax.plot(lags, mean, lw=1.2, color="#1f4e79")
    for tt in TARGETS:
        ax.axvline(tt, color="#c0392b", ls="--", lw=1.0)
    ax.set_xlim(0, 16)
    ax.set_xlabel(r"$\tau$ / s")
    ax.set_ylabel(r"$R(\tau)$")
    ax.set_title("Z component, %.1f-%.1f Hz, %d days / %d windows"
                 % (F_LO, F_HI, ndays_used, nwin_total), fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    p = os.path.join(OUT, "fig_autocorr_volume.png")
    fig.savefig(p, dpi=220)
    log("")
    log("saved %s" % p)

    pc = os.path.join(OUT, "data_autocorr_volume.csv")
    with open(pc, "w", encoding="utf-8", newline="\n") as f:
        wtr = csv.writer(f)
        wtr.writerow(["days", "windows", "lag_6.15", "snr_6.15",
                      "lag_10.6", "snr_10.6", "acf_6.15", "acf_10.6"])
        for r in rows:
            wtr.writerow([r["days"], r["wins"], "%.2f" % r["lag6"], "%.3f" % r["snr6"],
                          "%.2f" % r["lag10"], "%.3f" % r["snr10"],
                          "%.6f" % r["acf6"], "%.6f" % r["acf10"]])
    log("saved %s" % pc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
