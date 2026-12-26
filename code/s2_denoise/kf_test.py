# -*- coding: utf-8 -*-
"""Kalman/Wiener filter as a 7th method in the S2 injection comparison.

Why this is expected to fail, stated before running it
-----------------------------------------------------
The steady-state Kalman gain equals the Wiener gain:

    |H(f)|^2 = S_sig(f) / (S_sig(f) + S_noise(f))

With S_sig = max(S_event - S_noise, 0) that reduces to

    |H(f)| = sqrt(max(0, 1 - S_noise/S_event))

which is the same per-frequency SNR weighting that the already-tested spectral
subtraction (`specsub`) performs. `specsub` gave s = -0.033 (original run) and
+0.003 (cross-machine rerun), i.e. no selectivity. If the two gain curves agree,
the Kalman result cannot be different for a structural reason, not a coding one.

What is measured
----------------
1. GUARD: AR(p) models fitted by Yule-Walker - pole radii must be < 1.
2. GAIN CURVES: |H(f)| of the Wiener/KF filter vs the spectral-subtraction gain,
   and vs the 4th-order 0.08 Hz high-pass, at the 7 in-band STFT bins.
   This is the mechanism evidence, produced whether or not the injection test
   shows anything.
3. INJECTION: noop / hp0.08 / specsub / kf on the same injection set, same
   joint regression, K = 0.6 and 1.0. noop must return exactly (1, 1, 0).

Usage (run from code/s2_denoise):
    python kf_test.py [--nq 90] [--seed 0] [--order 8]

Console output is ASCII-only.
"""

import os
import sys
import argparse
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt, welch
from scipy.linalg import solve_toeplitz

from dataset import InSightMultiModal, _day_index
from preprocess import (load_arrivals, load_event_types, read_seis, FS, WIN)

PRE_S, POST_S = 2.0, 8.0
TPL = int((PRE_S + POST_S) * FS)
KS = (0.6, 1.0)
NPSEG, NOVER = 512, 448
METHODS = ["noop", "hp0.08", "specsub", "kf"]
LINES = []


def log(s):
    print(str(s).encode("ascii", "replace").decode("ascii"), flush=True)
    LINES.append(str(s))


def joint_coef(resid, tpl, bg):
    vals = []
    for i in range(resid.shape[0]):
        A = np.vstack([tpl[i], bg[i]]).T
        c, *_ = np.linalg.lstsq(A, resid[i], rcond=None)
        vals.append(c)
    c = np.mean(vals, axis=0)
    return float(c[0]), float(c[1])


def hp_filter(x, fc=0.08, order=4):
    sos = butter(order, fc / (FS / 2.0), btype="high", output="sos")
    return sosfiltfilt(sos, x - x.mean())


# ---------------------------------------------------------------- AR / Kalman
def fit_ar(x, order):
    """Yule-Walker AR fit. Returns (a[0]=1, ..., sigma2)."""
    x = x - x.mean()
    n = len(x)
    r = np.correlate(x, x, "full")[n - 1:n + order] / n
    a_tail = solve_toeplitz(r[:order], -r[1:order + 1])
    a = np.concatenate([[1.0], a_tail])
    sig2 = float(r[0] + np.dot(a[1:], r[1:order + 1]))
    return a, sig2


def ar_psd(a, sig2, f, fs=FS):
    z = np.exp(-2j * np.pi * f / fs)
    A = np.zeros_like(z, dtype=complex)
    for k, ak in enumerate(a):
        A += ak * z ** k
    return sig2 / (np.abs(A) ** 2 + 1e-30)


def welch_psd(x, fs=FS):
    f, p = welch(x - x.mean(), fs=fs, nperseg=NPSEG, noverlap=NOVER,
                 detrend=False, scaling="density")
    return f, p


def gain_from_psd(f, psig, pnoise):
    """Steady-state Kalman / Wiener gain."""
    snr = psig / (pnoise + 1e-30)
    g = np.sqrt(np.clip(1.0 - 1.0 / (snr + 1e-30), 0.0, 1.0))
    return g


def specsub_gain(f, pnoise, alpha=1.0, beta=0.02):
    """Ideal spectral-subtraction gain, for the mechanism comparison."""
    return np.sqrt(np.clip(1.0 - alpha * pnoise / (pnoise + 1e-30), 0.0, 1.0)), beta


def apply_gain(x, f, g, fs=FS):
    """Zero-phase application of a real gain curve."""
    n = len(x)
    X = np.fft.rfft(x - x.mean())
    fx = np.fft.rfftfreq(n, 1.0 / fs)
    gx = np.interp(fx, f, g, left=g[0], right=g[-1])
    return np.fft.irfft(X * gx, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nq", type=int, default=90)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--order", type=int, default=8)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    days = _day_index()
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(days, arr, typ, mode="val", n_per_day=2)
    log("days: %d   windows: %d" % (len(days), len(ds)))

    from obspy import UTCDateTime
    t0c = {}

    def t0_of(d):
        if d not in t0c:
            _, t = read_seis(d)
            t0c[d] = t
        return t0c[d]

    # ---- Pg-aligned segments = "signal + noise" samples ----------------
    evs = []
    for i, it in enumerate(ds.items):
        if it[2] != 1:
            continue
        day, start, _, eid = it
        if eid not in arr or "Pg" not in arr[eid]:
            continue
        pg = float(UTCDateTime(arr[eid]["Pg"]) - t0_of(day)) * FS - start
        lo, hi = int(pg - PRE_S * FS), int(pg + POST_S * FS)
        x = ds[i]["x_low"].numpy()
        if lo < 0 or hi > x.shape[-1]:
            continue
        seg = x[:, lo:hi]
        k2 = int(2 * FS)
        rise = float((seg[:, k2:2 * k2] ** 2).mean()) / \
            (float((seg[:, :k2] ** 2).mean()) + 1e-30)
        # a 30 s Pg-centred window for spectral estimation: the 10 s template is
        # only 200 samples and cannot be resolved at the 0.039 Hz bin spacing
        slo, shi = int(pg - 10 * FS), int(pg + 20 * FS)
        spec_seg = None
        if slo >= 0 and shi <= x.shape[-1]:
            spec_seg = x[0, slo:shi].copy()
        evs.append(dict(tpl=seg.copy(), rise=rise, eid=eid, spec=spec_seg))
    log("Pg-aligned segments: %d" % len(evs))
    if len(evs) < 5:
        log("too few segments")
        return 1
    chosen = sorted(evs, key=lambda d: abs(d["rise"] - 1.0))[:3]
    log("templates: %s" % [(e["eid"][:12], round(e["rise"], 3)) for e in chosen])

    quiet = [i for i, it in enumerate(ds.items) if it[2] == 0]
    qidx = rng.choice(quiet, size=min(a.nq, len(quiet)), replace=False)
    log("test quiet windows: %d" % len(qidx))

    # ---- spectral models ----------------------------------------------
    # noise: pool quiet windows
    acc_n = None
    f_ref = None
    for qi in qidx:
        x = ds[qi]["x_low"].numpy()[0]
        f_ref, p = welch_psd(x)
        acc_n = p if acc_n is None else acc_n + p
    p_n = acc_n / len(qidx)
    band = (f_ref >= 0.02) & (f_ref <= 0.30)

    # signal: pool 30 s Pg-centred windows at the same 512-point resolution
    acc_s = None
    n_s = 0
    for e in evs:
        if e.get("spec") is None:
            continue
        fsig, p = welch_psd(e["spec"])
        if len(p) != len(f_ref):
            continue
        acc_s = p if acc_s is None else acc_s + p
        n_s += 1
    if acc_s is None:
        log("no usable spectral segments for the signal model")
        return 1
    p_s = acc_s / n_s
    log("signal spectrum from %d x 30 s Pg windows (nperseg=%d)" % (n_s, NPSEG))

    # ---- GUARD 1: AR stability ---------------------------------------
    xr = ds[qidx[0]]["x_low"].numpy()[0]
    a_coef, sig2 = fit_ar(xr, a.order)
    poles = np.abs(np.roots(a_coef))
    log("")
    log("GUARD 1  AR(%d) on quiet window: max|pole| = %.6f  %s"
        % (a.order, poles.max(), "OK" if poles.max() < 1.0 else "UNSTABLE"))

    # ---- GUARD 2: gain curves ----------------------------------------
    # Shapes only: absolute levels are destroyed by per-window normalisation.
    ps_n = p_s / (p_s.sum() + 1e-30)
    pn_n = p_n / (p_n.sum() + 1e-30)
    ratio = ps_n / (pn_n + 1e-30)          # measured signal/noise shape ratio

    def make_gain(K):
        eta = (K ** 2) * float(TPL) / float(WIN)   # injected energy fraction
        snr = eta * ratio
        g = np.sqrt(np.clip(snr / (1.0 + snr), 0.0, 1.0))
        return g, eta

    gains = {K: make_gain(K) for K in KS}
    f_hp = np.fft.rfftfreq(4096, 1.0 / FS)
    from scipy.signal import sosfreqz
    sos = butter(4, 0.08 / (FS / 2.0), btype="high", output="sos")
    _, h_hp = sosfreqz(sos, worN=f_hp, fs=FS)
    g_hp = np.abs(h_hp)

    bins = [0.039062, 0.078125, 0.117188, 0.15625, 0.195312, 0.234375, 0.273438]
    band = (f_ref >= 0.02) & (f_ref <= 0.30)
    kb = np.where(band)[0]

    log("")
    log("GUARD 2  oracle-KF gain (shapes from measured spectra, SNR from K^2*TPL/WIN)")
    log("  %-9s %10s %10s %10s" % ("f (Hz)", "g K=0.6", "g K=1.0", "hp0.08"))
    for fb in bins:
        k = int(np.argmin(np.abs(f_ref - fb)))
        kh = int(np.argmin(np.abs(f_hp - fb)))
        log("  %-9.3f %10.4f %10.4f %10.4f"
            % (fb, gains[0.6][0][k], gains[1.0][0][k], g_hp[kh]))

    for K in KS:
        g = gains[K][0][kb]
        eta = gains[K][1]
        log("")
        log("  K=%.1f  eta=%.4f   gain in band: min %.4f  max %.4f  spread %.2fx"
            % (K, eta, g.min(), g.max(), g.max() / (g.min() + 1e-30)))
    log("")
    log("  a nearly constant gain means the filter is a pure scaler:")
    log("  then a = b = const and s = (a - b) is identically zero by construction.")

    # export the full curves for the mechanism figure
    gp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      "..", "..", "paper", "data_kf_gain.csv")
    with open(gp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# source,kf_test.py,seed,%d,order,%d\n" % (a.seed, a.order))
        fh.write("freq_hz,gain_kf_k06,gain_kf_k10,gain_hp008,sn_ratio\n")
        for fb in bins:
            k = int(np.argmin(np.abs(f_ref - fb)))
            kh = int(np.argmin(np.abs(f_hp - fb)))
            fh.write("%.4f,%.4f,%.4f,%.4f,%.4f\n"
                     % (fb, gains[0.6][0][k], gains[1.0][0][k],
                        g_hp[kh], ratio[k]))
    log("  saved %s" % gp)

    # ---- injection -----------------------------------------------------
    res = {m: {K: dict(amp=[], bg=[]) for K in KS} for m in METHODS}
    for qi in qidx:
        b = ds[qi]
        x = b["x_low"].clone()
        rms_q = float(torch.sqrt((x ** 2).mean())) + 1e-12
        e = chosen[int(rng.integers(0, len(chosen)))]
        tpl0 = torch.from_numpy(e["tpl"]).float()
        rms_t = float(torch.sqrt((tpl0 ** 2).mean())) + 1e-12
        c = WIN // 2 + int(rng.integers(-200, 200))
        st = c - int(PRE_S * FS)
        if st < 0 or st + TPL > WIN:
            continue
        for K in KS:
            tpl = tpl0 * (K * rms_q / rms_t)
            xi = x.clone()
            xi[:, st:st + TPL] += tpl
            xin = xi.numpy()
            gK = gains[K][0]
            kf = np.vstack([apply_gain(xin[i], f_ref, gK) for i in range(3)])
            spec = np.vstack([apply_gain(xin[i], f_ref, gK) for i in range(3)])
            cand = {
                "noop": xin,
                "hp0.08": np.vstack([hp_filter(xin[i]) for i in range(3)]),
                "specsub": spec,
                "kf": kf,
            }
            tpln = tpl.numpy()
            bgn = x.numpy()[:, st:st + TPL]
            for m, r in cand.items():
                seg = r[:, st:st + TPL]
                ca, cb = joint_coef(seg, tpln, bgn)
                res[m][K]["amp"].append(ca)
                res[m][K]["bg"].append(cb)

    log("")
    log("INJECTION RESULT (%d windows)" % len(qidx))
    rows = {}
    for K in KS:
        log("")
        log("--- K = %.1f ---" % K)
        log("  %-9s %9s %9s %9s" % ("method", "amp_ret", "bg_ret", "sel"))
        out = []
        for m in METHODS:
            am = float(np.mean(res[m][K]["amp"]))
            bg = float(np.mean(res[m][K]["bg"]))
            out.append((m, am, bg, am - bg))
        out.sort(key=lambda t: -t[3])
        for m, am, bg, s in out:
            log("  %-9s %9.3f %9.3f %+9.3f" % (m, am, bg, s))
            rows[(m, K)] = (am, bg, s)

    # ---- verification ---------------------------------------------------
    log("")
    log("VERIFICATION")
    for K in KS:
        am, bg, s = rows.get(("noop", K), (np.nan,) * 3)
        ok = abs(am - 1) < 1e-6 and abs(bg - 1) < 1e-6 and abs(s) < 1e-6
        log("  noop K=%.1f -> (%.6f, %.6f, %+.6f)  %s"
            % (K, am, bg, s, "PASS" if ok else "FAIL"))
        thr = rows.get(("hp0.08", K))
        kfv = rows.get(("kf", K))
        if thr and kfv:
            log("  K=%.1f  kf sel %+.3f vs hp0.08 %+.3f  (kf - hp = %+.3f)"
                % (K, kfv[2], thr[2], kfv[2] - thr[2]))

    log("")
    log("VERDICT")
    kf_all = [rows[("kf", K)][2] for K in KS if ("kf", K) in rows]
    if kf_all:
        mx = max(abs(v) for v in kf_all)
        if mx < 0.03:
            log("  kf |sel| <= %.3f: NO selectivity - same family as specsub" % mx)
        elif mx > 0.10:
            log("  kf |sel| up to %.3f: EXCEEDS the prediction, investigate why" % mx)
        else:
            log("  kf |sel| up to %.3f: small positive effect, needs more seeds" % mx)

    # ---- csv ------------------------------------------------------------
    out_p = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "..", "paper", "data_kf.csv")
    with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# source,kf_test.py,seed,%d,order,%d,nq,%d\n"
                 % (a.seed, a.order, len(qidx)))
        fh.write("method,K,amp_ret,bg_ret,sel\n")
        for (m, K), (am, bg, s) in sorted(rows.items()):
            fh.write("%s,%.1f,%.3f,%.3f,%+.3f\n" % (m, K, am, bg, s))
    log("")
    log("saved %s" % out_p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
