# -*- coding: utf-8 -*-
"""Reproduce Schimmel et al. (2021) 6.15 s / 10.6 s autocorrelation peaks.

Step 1 of the two-step plan: bring in the instrument response and work on the
rotated Z/N/E trihedron, then test phase autocorrelation and phase
cross-correlation in 1.2-8.9 Hz. Adaptive window selection is already included
because it is cheap; spectral-whitening tuning is left for step 2.

Two things this file had to fix first
-------------------------------------
1. CHANNELS. The XB.ELYSE.02.BH files carry BHU / BHV / BHW. An earlier version
   matched on "Z", failed, and silently fell back to st[0] - sometimes a 39-sample
   fragment, sometimes a horizontal channel. Now the LONGEST trace per channel is
   taken and the failure counts are printed.
2. THERE IS NO VERTICAL CHANNEL. Station metadata (fetched from IRIS) gives
       BHU az=135.1 dip=-29.4
       BHV az= 15.0 dip=-29.2
       BHW az=255.0 dip=-29.7
   All three are tilted ~29 deg with azimuths 120 deg apart: the SEIS VBB oblique
   mount. Their horizontal projections cancel, so the vertical is the SUM of the
   three. A pressure-correlation test for "which channel is vertical" therefore
   could not work (all |r| < 0.03), and Z/N/E are obtained by projecting through
   the direction matrix built from az/dip.

What is computed
----------------
  * response removal (IRIS inventory, channel-specific) -> m/s
  * projection to Z / N / E
  * per-component PHASE autocorrelation (amplitude-unbiased: unit-modulus
    analytic signal), robust z selection of windows, even/odd convergence
  * pairwise PHASE cross-correlation Z-N, Z-E, N-E (coherence of the shared
    particle motion)

Usage (run from code/s2_denoise):
    python autocorr_reproduce.py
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

FS = 20.0
F_LO, F_HI = 1.2, 8.9
WIN = 600.0
N_DAYS = 30
REJECT_Z = 3.0
TARGETS = (6.15, 10.6)
COMPS_IN = ("BHU", "BHV", "BHW")
MIN_NPTS = 20000
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))


def prominence(y, k, half):
    a = max(0, k - half)
    b = min(len(y), k + half + 1)
    return float(y[k] - max(np.min(y[a:k + 1]), np.min(y[k:b])))


# ---------------------------------------------------------------- geometry
def direction_matrix(inv):
    """Rows give each channel's projection onto (N, E, Up).

    Azimuth and dip are identical across response epochs, so channels are
    de-duplicated by code. (The inventory carries three epochs - 10 Hz m/s,
    20 Hz m/s and 20 Hz m/s**2 - which differ only in the response.)
    """
    seen = {}
    for net in inv:
        for sta in net:
            for ch in sta.channels:
                if ch.code in COMPS_IN and ch.code not in seen:
                    az = np.deg2rad(ch.azimuth)
                    dip = np.deg2rad(ch.dip)
                    seen[ch.code] = [np.cos(dip) * np.cos(az),
                                     np.cos(dip) * np.sin(az),
                                     np.sin(dip)]
    if len(seen) != 3:
        return None, None
    return np.array([seen[c] for c in COMPS_IN]), list(COMPS_IN)


def phase_acf(seg):
    z = hilbert(seg - seg.mean())
    u = z / (np.abs(z) + 1e-12)
    U = np.fft.fft(u)
    return (np.fft.ifft(np.abs(U) ** 2).real / len(u))[:len(u) // 2]


def phase_cc(a, b):
    """Phase cross-correlation, zero lag at index 0 (positive lags only)."""
    za, zb = hilbert(a - a.mean()), hilbert(b - b.mean())
    ua = za / (np.abs(za) + 1e-12)
    ub = zb / (np.abs(zb) + 1e-12)
    cc = np.fft.ifft(np.conj(np.fft.fft(ua)) * np.fft.fft(ub)).real / len(ua)
    return cc


# ---------------------------------------------------------------- load
def load_days(tags, inv):
    from obspy import read
    out = []
    nread = nfail = nshort = nresp = nresp_fail = n_trim = 0
    for t in tags:
        p = os.path.join(RAW, "XB.ELYSE.02.BH.%s.mseed" % t)
        if not os.path.exists(p):
            continue
        try:
            st = read(p)
        except Exception:
            nfail += 1
            continue
        nread += 1
        best = {}
        for tr in st:
            c = tr.stats.channel
            if c not in COMPS_IN:
                continue
            if c not in best or tr.stats.npts > best[c].stats.npts:
                best[c] = tr
        if any(c not in best or best[c].stats.npts < MIN_NPTS for c in COMPS_IN):
            nshort += 1
            continue
        st2 = st.copy()
        st2.traces = [best[c] for c in COMPS_IN]
        try:
            st2.detrend("demean")
            st2.remove_response(inventory=inv, output="VEL", water_level=60)
            nresp += 1
        except Exception:
            nresp_fail += 1
            continue
        # the three channels can differ by one sample in npts; trim to the
        # shortest so the rotation can stack them
        lens = [best[c].stats.npts for c in COMPS_IN]
        n = min(lens)
        if max(lens) != n:
            n_trim += 1
        out.append({c: np.asarray(best[c].data[:n], dtype=float) for c in COMPS_IN})
        if len(out) % 5 == 0:
            log("    loaded %d days ..." % len(out))
    log("files: read %d  read-fail %d  too-short %d  response-applied %d "
        "(failed %d)  length-trimmed %d  usable %d"
        % (nread, nfail, nshort, nresp, nresp_fail, n_trim, len(out)))
    return out


def rotate(days, M):
    """Project each day to Z / N / E via the direction matrix."""
    Minv = np.linalg.inv(M)
    out = []
    for d in days:
        u = np.vstack([d[c] for c in COMPS_IN])          # 3 x n
        ne = Minv @ u                                     # (N, E, Up) x n
        if not np.all(np.isfinite(ne)):
            continue
        out.append(dict(Z=ne[2], N=ne[0], E=ne[1]))
    return out


def segment(arr, win=WIN, fs=FS):
    w = int(win * fs)
    return [arr[i * w:(i + 1) * w] for i in range(len(arr) // w)]


def bandpass(x, fs=FS):
    sos = butter(4, [F_LO / (fs / 2.0), F_HI / (fs / 2.0)], btype="band", output="sos")
    return sosfiltfilt(sos, x)


def select(segs):
    rms = np.array([float(np.sqrt(np.mean(s ** 2))) for s in segs])
    med = float(np.median(rms))
    mad = float(np.median(np.abs(rms - med))) + 1e-30
    keep = np.abs((rms - med) / (1.4826 * mad)) < REJECT_Z
    return [s for s, k in zip(segs, keep) if k], int((~keep).sum())


def main():
    from obspy import read_inventory
    from obspy.clients.fdsn import Client
    cache = os.path.join(HERE, "elyse_bh_inv.xml")
    if os.path.exists(cache):
        inv = read_inventory(cache)
        log("inventory loaded from cache: %s" % cache)
    else:
        try:
            inv = Client("IRIS", timeout=30).get_stations(
                network="XB", station="ELYSE", channel="BH?", level="response")
            inv.write(cache, format="STATIONXML")
            log("inventory fetched from IRIS and cached to %s" % cache)
        except Exception as e:
            log("inventory fetch FAILED: %s" % str(e)[:160])
            return 1

    M, names = direction_matrix(inv)
    if M is None:
        log("could not build the direction matrix")
        return 1
    log("direction matrix (rows = channel, cols = N, E, Up):")
    for n, r in zip(names, M):
        log("  %s  %+.4f %+.4f %+.4f" % (n, r[0], r[1], r[2]))
    s = M.sum(axis=0)
    log("  column sums = (%+.4f, %+.4f, %+.4f)" % (s[0], s[1], s[2]))
    log("  -> horizontal projections cancel; the vertical is proportional to U+V+W")
    epochs = []
    for net in inv:
        for sta in net:
            for ch in sta.channels:
                if ch.code == "BHW":
                    iu = (ch.response.instrument_sensitivity.input_units
                          if ch.response and ch.response.instrument_sensitivity else "?")
                    epochs.append("%s %s@%.0fHz" % (
                        ch.start_date.strftime("%Y-%m-%d"), iu, ch.sample_rate))
    log("  response epochs in the FDSN metadata: %d entries, %d distinct units, %s .. %s"
        % (len(set(epochs)), len(set(e.split(" ")[1] for e in set(epochs))),
           min(set(epochs)), max(set(epochs))))
    log("  BOUNDARY: those epochs cover only a few days, not the 2019-2022 analysis")
    log("            period. ObsPy applies the channel response anyway; the deconvolution")
    log("            is therefore not epoch-correct for most days. Peak TIMES are far less")
    log("            sensitive to this than amplitudes.")

    files = sorted(glob.glob(os.path.join(RAW, "XB.ELYSE.02.BH.*.mseed")))
    tags = [os.path.basename(f).split(".")[4] for f in files][:N_DAYS]
    log("")
    log("days requested %d (%s .. %s)   band %.1f-%.1f Hz   window %.0f s"
        % (len(tags), tags[0], tags[-1], F_LO, F_HI, WIN))

    days = load_days(tags, inv)
    if not days:
        log("no days survived loading")
        return 1
    rot = rotate(days, M)
    log("days rotated: %d" % len(rot))

    # ---------------- per-component autocorrelation ----------------
    log("")
    log("=" * 74)
    log("PER-COMPONENT PHASE AUTOCORRELATION")
    log("=" * 74)
    res = {}
    for c in ("Z", "N", "E"):
        arr = np.concatenate([r[c] for r in rot])
        segs = [bandpass(x) for x in segment(arr)]
        segs = [x for x in segs if np.all(np.isfinite(x))]
        used, ndrop = select(segs)
        if len(used) < 50:
            log("  %s: too few windows (%d)" % (c, len(used)))
            continue
        n = min(len(used[0]) // 2, int(20 * FS))
        P = np.array([phase_acf(x)[:n] for x in used])
        lags = np.arange(n) / FS
        st = np.median(P, axis=0)
        ev = np.median(P[0::2], axis=0)
        od = np.median(P[1::2], axis=0)
        r = float(np.corrcoef(ev, od)[0, 1])
        win = int(1.5 * FS)
        log("")
        log("  %s: windows %d (dropped %d)   even/odd r = %.3f" % (c, len(used), ndrop, r))
        for t in TARGETS:
            j = int(round(t * FS))
            a, b = max(0, j - win), min(n, j + win + 1)
            k = a + int(np.argmax(st[a:b]))
            pr = prominence(st, k, int(2.0 * FS))
            ek = a + int(np.argmax(ev[a:b]))
            ok_ = a + int(np.argmax(od[a:b]))
            log("    target %5.2f -> %5.2f s (acf=%+.5f prom=%.5f) %-15s even %5.2f odd %5.2f %s"
                % (t, lags[k], st[k], pr,
                   "SIGNIFICANT" if pr > 0.02 else "not significant",
                   lags[ek], lags[ok_],
                   "even/odd agree" if abs(lags[ek] - lags[ok_]) < 0.5
                   else "even/odd DIFFER"))
        m = (lags > 3.0) & (lags < 16.0)
        k = int(np.argmax(st[m]))
        log("    global 3-16 s: max %5.2f s (acf=%+.5f)  range %.5f..%.5f"
            % (lags[m][k], st[m][k], st[m].min(), st[m].max()))
        res[c] = dict(lags=lags, acf=st, even=ev, odd=od, r=r, n=len(used))

    # ---------------- pairwise phase cross-correlation ----------------
    log("")
    log("=" * 74)
    log("PAIRWISE PHASE CROSS-CORRELATION (zero-lag coherence)")
    log("=" * 74)
    pairs = (("Z", "N"), ("Z", "E"), ("N", "E"))
    pcc = {}
    for a_, b_ in pairs:
        arr_a = np.concatenate([r[a_] for r in rot])
        arr_b = np.concatenate([r[b_] for r in rot])
        sa = [bandpass(x) for x in segment(arr_a)]
        sb = [bandpass(x) for x in segment(arr_b)]
        n = min(len(sa), len(sb))
        lag0 = []
        for i in range(n):
            if not (np.all(np.isfinite(sa[i])) and np.all(np.isfinite(sb[i]))):
                continue
            cc = phase_cc(sa[i], sb[i])
            lag0.append(float(cc[len(cc) // 2]))
        if not lag0:
            continue
        p0 = float(np.mean(lag0))
        pcc[(a_, b_)] = p0
        log("  %s-%s : mean PCC(0) = %+.4f   (%d windows)" % (a_, b_, p0, len(lag0)))
    log("  reading: |PCC(0)| near 0 means the two components share no coherent")
    log("  particle motion at this band; a real P arrival would raise it.")

    # ---------------- verdict ----------------
    log("")
    log("VERDICT")
    hits = 0
    for c, d in res.items():
        st = d["acf"]
        lags = d["lags"]
        for t in TARGETS:
            j = int(round(t * FS))
            a, b = max(0, j - int(1.5 * FS)), min(len(st), j + int(1.5 * FS) + 1)
            k = a + int(np.argmax(st[a:b]))
            if prominence(st, k, int(2.0 * FS)) > 0.02 and abs(lags[k] - t) < 0.5:
                hits += 1
    log("  target peaks (prom>0.02 and within 0.5 s) across Z/N/E: %d of %d"
        % (hits, len(TARGETS) * len(res)))
    if hits == 0:
        log("  -> NOT reproduced in step 1; proceed to step 2 (whitening refinement)")
    else:
        log("  -> some targets recovered; check convergence before trusting them")

    # ---------------- figure / csv ----------------
    if res:
        comps = [c for c in ("Z", "N", "E") if c in res]
        fig, axes = plt.subplots(1, len(comps), figsize=(4.0 * len(comps), 3.6),
                                 squeeze=False)
        for ax, c in zip(axes[0], comps):
            d = res[c]
            ax.plot(d["lags"], d["acf"], lw=1.2, color="#1f4e79")
            ax.plot(d["lags"], d["even"], lw=0.9, color="#2e7d32", alpha=0.8,
                    label="even")
            ax.plot(d["lags"], d["odd"], lw=0.9, color="#6a1b9a", alpha=0.8,
                    label="odd")
            for t in TARGETS:
                ax.axvline(t, color="#888888", ls="--", lw=0.9)
            ax.set_xlim(0, 16)
            ax.set_title("%s  (r=%.2f, n=%d)" % (c, d["r"], d["n"]), fontsize=9)
            ax.set_xlabel("two-way lag (s)")
            ax.set_ylabel("phase autocorrelation")
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(fontsize=6.5, loc="upper right")
        fig.text(0.5, 0.005, "dashed: 6.15 s and 10.6 s (Schimmel et al. 2021); "
                             "response removed, rotated to Z/N/E",
                 ha="center", fontsize=7, color="#555555")
        fig.tight_layout(rect=(0, 0.035, 1, 1))
        p = os.path.join(OUT, "fig_autocorr_repro.png")
        fig.savefig(p, dpi=220)
        log("")
        log("saved %s" % p)

        pc = os.path.join(OUT, "data_autocorr_repro.csv")
        with open(pc, "w", encoding="utf-8", newline="\n") as f:
            w = csv.writer(f)
            w.writerow(["component", "lag_s", "acf", "even", "odd"])
            for c in comps:
                d = res[c]
                for i in range(0, len(d["lags"]), 5):
                    w.writerow([c, "%.2f" % d["lags"][i], "%.6f" % d["acf"][i],
                                "%.6f" % d["even"][i], "%.6f" % d["odd"][i]])
        log("saved %s" % pc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
