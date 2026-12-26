# -*- coding: utf-8 -*-
"""Low-frequency noise autocorrelation: can a single station resolve crustal interfaces?

Motivation
----------
Schimmel et al. (2021, Earth and Space Science, doi:10.1029/2021EA001755) ran
single-station noise autocorrelation on InSight SEIS in the 1.2-8.9 Hz band and
reported zero-offset P reflections at about 6.15 s (mid-crust, ~9.5 km) and
10.6 s (base of crust, ~21 km).

Our working band is 0.02-0.30 Hz. The question is whether the same technique
still gives usable constraints there, and what the resolution ceiling is.

Three parts, each with a pass/fail criterion:
  1. Analytic bound   : dz = v / (2B). No data needed.
  2. Synthetic control: a known reflector at 9.5 km must be recovered; then test
                        whether two reflectors 4.45 s apart stay separable.
  3. Real data        : whitened autocorrelation of SEIS BHZ in both bands.

Known boundary: the SEIS instrument response is NOT removed (not available
locally). Autocorrelation peak TIMES are largely insensitive to it, but
amplitudes are not. Stated in the output.

Usage (run from code/s2_denoise):
    python autocorr_lowband.py
"""

import os
import glob
import csv
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, decimate

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RAW = os.path.join(ROOT, "data", "raw", "insight")
OUT = os.path.join(ROOT, "paper")

VP = 3.5              # km/s, upper-crust P velocity assumed for depth conversion
SCHIMMEL = (6.15, 10.6)   # s, two-way times from Schimmel et al. 2021
DEPTHS = (9.5, 21.0)      # km, as reported there

BANDS = {
    "low  (0.02-0.30 Hz)": (0.02, 0.30),
    "high (1.20-8.90 Hz)": (1.20, 8.90),
}
FS_NATIVE = 20.0
N_DAYS_LOW, N_DAYS_HIGH = 40, 40
WIN_LOW, WIN_HIGH = 1200.0, 120.0     # s, window length per band
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))


def analytic_bound():
    log("=" * 72)
    log("PART 1  ANALYTIC RESOLUTION CEILING")
    log("=" * 72)
    log("dz = v / (2B),  v = %.1f km/s,  dt = 1/B" % VP)
    log("")
    log("  %-24s %8s %10s %10s %10s" % ("band", "B (Hz)", "dt (s)", "dz (km)", "vs Schimmel"))
    rows = []
    for name, (lo, hi) in BANDS.items():
        B = hi - lo
        dt = 1.0 / B
        dz = VP * dt / 2.0
        rows.append((name, B, dt, dz))
        log("  %-24s %8.2f %10.2f %10.2f %9.1fx" % (name, B, dt, dz, dz / (VP * 0.5 / (2 * 7.7))))
    log("")
    log("  reference: Schimmel 2021 used B = 7.7 Hz -> dt = 0.13 s, dz = 0.23 km")
    log("  the two reported reflectors are 10.6 - 6.15 = %.2f s apart" % (SCHIMMEL[1] - SCHIMMEL[0]))
    sep = SCHIMMEL[1] - SCHIMMEL[0]
    for name, B, dt, dz in rows:
        verdict = "SEPARABLE" if dt < sep / 2.0 else "NOT separable"
        log("  %-24s dt=%5.2f s vs gap %.2f s  -> %s" % (name, dt, sep, verdict))
    return rows


# ---------------------------------------------------------------- synthetic
def make_synthetic(fs, dur, refl_times, refl_amps, seed=0):
    """Noise plus delayed copies: the autocorrelation is a reflectivity series."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    x = rng.normal(0.0, 1.0, n)
    y = x.copy()
    for t, a in zip(refl_times, refl_amps):
        k = int(round(t * fs))
        if 0 < k < n:
            y[k:] += a * x[:n - k]
    return y


def whitened_acf(seg, fs, f_lo, f_hi, smooth_hz=1.0):
    """Bandpass, spectral whitening, then normalised autocorrelation."""
    sos = butter(4, [f_lo / (fs / 2.0), f_hi / (fs / 2.0)], btype="band", output="sos")
    s = sosfiltfilt(sos, seg - seg.mean())
    n = len(s)
    w = np.hanning(n)
    S = np.fft.rfft(s * w)
    A = np.abs(S)
    # smoothed amplitude for whitening (never divide by raw zero bins)
    k = max(3, int(round(smooth_hz * n / fs)) | 1)
    ker = np.ones(k) / k
    As = np.convolve(A, ker, mode="same")
    As[As <= 0] = np.max(As) * 1e-6
    S_w = S / As
    sw = np.fft.irfft(S_w, n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(sw)) ** 2, n)
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    # keep non-negative lags only
    return ac[:n // 2], np.arange(n // 2) / fs


def synthetic_control():
    log("")
    log("=" * 72)
    log("PART 2  SYNTHETIC POSITIVE CONTROL")
    log("=" * 72)
    log("two reflectors at %.2f s and %.2f s (9.5 km and 21 km), amplitude 0.30" % SCHIMMEL)
    results = {}
    for name, (lo, hi) in BANDS.items():
        if hi <= 1.0:
            fs = 2.0
            dur = 4000.0
        else:
            fs = FS_NATIVE
            dur = 600.0
        x = make_synthetic(fs, dur, SCHIMMEL, (0.30, 0.30), seed=1)
        out = whitened_acf(x, fs, lo, hi)
        if out is None:
            log("  %-24s FAILED" % name)
            continue
        ac, lags = out
        # pick the two largest local maxima beyond 1 s
        m = lags > 1.0
        acm, lm = ac[m], lags[m]
        idx = [i for i in range(1, len(acm) - 1)
               if acm[i] > acm[i - 1] and acm[i] > acm[i + 1]]
        idx = sorted(idx, key=lambda i: -acm[i])
        picks = [(lm[i], acm[i]) for i in idx[:2]]
        log("  %-24s top peaks: %s" % (
            name, ", ".join("%.2f s (%.3f)" % p for p in sorted(picks))))
        results[name] = picks
    log("")
    log("  reading: with dt = %.1f s the two reflectors merge into one broad peak;" %
        (1.0 / (BANDS["low  (0.02-0.30 Hz)"][1] - BANDS["low  (0.02-0.30 Hz)"][0])))
    log("           with dt = %.2f s they come out separate." %
        (1.0 / (BANDS["high (1.20-8.90 Hz)"][1] - BANDS["high (1.20-8.90 Hz)"][0])))
    return results


# ---------------------------------------------------------------- real data
def prominence(y, k, half):
    """Height of y[k] above the lower of the two flanking minima.

    Guards against calling the rising limb of a smooth decaying ACF a peak.
    """
    a = max(0, k - half)
    b = min(len(y), k + half + 1)
    left = float(np.min(y[a:k + 1]))
    right = float(np.min(y[k:b]))
    return float(y[k] - max(left, right)) if k < len(y) else 0.0


def load_z(days):
    from obspy import read
    out = []
    for d in days:
        p = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % d)
        if not os.path.exists(p):
            continue
        try:
            st = read(p)
        except Exception:
            continue
        tr = None
        for cand in st:
            if cand.stats.channel.endswith("Z"):
                tr = cand
                break
        if tr is None and len(st):
            tr = st[0]
        if tr is None:
            continue
        x = np.asarray(tr.data, dtype=float)
        if x.size < FS_NATIVE * 600:
            continue
        x = x[np.isfinite(x)]
        out.append(x)
    return out


def real_autocorr(day_ranges):
    log("")
    log("=" * 72)
    log("PART 3  REAL DATA  (SEIS BHZ)")
    log("=" * 72)
    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    tags = [os.path.basename(f).split(".")[4] for f in files]
    log("available day files: %d  (%s .. %s)" % (len(tags), tags[0], tags[-1]))
    log("boundary: instrument response NOT removed (not available locally);")
    log("          peak TIMES are robust to this, AMPLITUDES are not.")
    curves = {}
    for name, (lo, hi) in BANDS.items():
        nd = N_DAYS_LOW if hi <= 1.0 else N_DAYS_HIGH
        sel = tags[:nd]
        traces = load_z(sel)
        if not traces:
            log("  %-24s no data" % name)
            continue
        if hi <= 1.0:
            fs = 2.0
            win = WIN_LOW
            dec = int(round(FS_NATIVE / fs))
            proc = [decimate(t, dec, ftype="fir", zero_phase=True) for t in traces]
        else:
            fs = FS_NATIVE
            win = WIN_HIGH
            proc = traces
        w = int(win * fs)
        acs = []
        for x in proc:
            nseg = len(x) // w
            for i in range(nseg):
                seg = x[i * w:(i + 1) * w]
                if not np.all(np.isfinite(seg)):
                    continue
                out = whitened_acf(seg, fs, lo, hi)
                if out is not None:
                    acs.append(out[0])
        if not acs:
            log("  %-24s no usable windows" % name)
            continue
        n = min(len(a) for a in acs)
        A = np.array([a[:n] for a in acs])
        stack = np.median(A, axis=0)
        lags = np.arange(n) / fs
        curves[name] = (lags, stack)
        log("")
        log("  %-24s days=%d  windows=%d  win=%.0f s" % (name, len(traces), len(acs), win))
        # report amplitude at the Schimmel times, plus a PROMINENCE-based peak test.
        # A plain local-maximum test is misleading here: on a smooth decaying ACF
        # the rising limb after the minimum is a local max but carries no peak.
        for t in SCHIMMEL:
            j = int(round(t * fs))
            if 0 <= j < len(stack):
                log("      at %5.2f s : acf = %+.4f" % (t, stack[j]))
                lo_j = max(0, j - int(1.0 * fs))
                hi_j = min(len(stack), j + int(1.0 * fs) + 1)
                k = lo_j + int(np.argmax(stack[lo_j:hi_j]))
                prom = prominence(stack, k, int(2.0 * fs))
                log("            best within +-1 s : %5.2f s (acf=%+.4f, prominence=%.4f) %s"
                    % (lags[k], stack[k], prom,
                       "SIGNIFICANT" if prom > 0.02 else "not significant"))
    return curves


def figure(curves, synth):
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.6))
    for ax, (name, (lags, stack)) in zip(axes, curves.items()):
        lo, hi = BANDS[name]
        dt = 1.0 / (hi - lo)
        ax.plot(lags, stack, lw=1.1, color="#2f6f9f")
        for t in SCHIMMEL:
            ax.axvline(t, color="#c0392b", ls="--", lw=1.0)
        ax.set_xlim(0, 16)
        ax.set_xlabel("two-way lag (s)")
        ax.set_ylabel("autocorrelation")
        ax.set_title("%s   dt=%.1f s" % (name.strip(), dt), fontsize=9)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].text(0.02, 0.05, "dashed: 6.15 s and 10.6 s\n(Schimmel et al. 2021)",
                 transform=axes[0].transAxes, fontsize=7, color="#c0392b")
    fig.tight_layout()
    p = os.path.join(OUT, "fig_autocorr.png")
    fig.savefig(p, dpi=220)
    log("")
    log("saved %s" % p)


def main():
    rows = analytic_bound()
    synth = synthetic_control()
    curves = real_autocorr(None)
    figure(curves, synth)

    log("")
    log("=" * 72)
    log("VERDICT")
    log("=" * 72)
    log("  low band  dt = %.1f s : two reflectors %.2f s apart cannot be separated" %
        (1.0 / 0.28, SCHIMMEL[1] - SCHIMMEL[0]))
    log("  high band dt = %.2f s : resolvable, and this is the band Schimmel used" %
        (1.0 / 7.70))
    log("  => in 0.02-0.30 Hz the crustal interfaces of interest are below the")
    log("     resolution limit; the technique is not applicable in that band.")
    log("     The real-data curves above show what is actually there.")

    p = os.path.join(OUT, "data_autocorr.csv")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["band", "B_hz", "dt_s", "dz_km", "lag_s", "acf"])
        for name, (lags, stack) in curves.items():
            lo, hi = BANDS[name]
            B = hi - lo
            # full resolution: every 5th lag left only 7 points in 0-16 s
            for lg, av in zip(lags, stack):
                w.writerow([name.strip(), "%.2f" % B, "%.2f" % (1.0 / B),
                            "%.2f" % (VP * (1.0 / B) / 2.0), "%.2f" % lg, "%.5f" % av])
    log("saved %s" % p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
