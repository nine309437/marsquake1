# -*- coding: utf-8 -*-
"""APSS 气压按字节区间取窗（Range + 时间校正），自动发现 sol 目录与文件名。

修正点（相对上一版）：
  1. sol 目录不写死：运行时列一次父目录，解析 sol_XXXX_YYYY；
  2. 每个 sol 目录列一次文件名，取 ps_calib_<sol>_*.csv（_01 优先）；
  3. 先 HEAD 取文件大小，偏移夹在 [91, size-4000]，避免 416；
  4. 定位循环最多 6 次，读回的行按时间过滤。
"""

import re
import ssl
import urllib.request
from datetime import datetime, timezone

BASE_URL = ("https://pds-atmospheres.nmsu.edu/PDS/data/PDS4/InSight/ps_bundle/"
            "data_calibrated/")
CTX = ssl._create_unverified_context()
T235 = datetime(2019, 7, 25, 16, 13, 52, 687000, tzinfo=timezone.utc).timestamp()
SOL_LEN = 88775.244
ROW_AVG = 101.5
HDR = 91

_DIRS = None
_FILES = {}
_SIZE = {}


def _listing(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
        return r.read().decode("utf-8", "replace")


def dirs():
    global _DIRS
    if _DIRS is None:
        html = _listing(BASE_URL)
        pairs = re.findall(r'sol_(\d{4})_(\d{4})/', html)
        _DIRS = sorted((int(a), int(b)) for a, b in pairs)
    return _DIRS


def sol_dir(sol):
    for a, b in dirs():
        if a <= sol <= b:
            return "sol_%04d_%04d" % (a, b)
    return None


def file_of(sol):
    if sol in _FILES:
        return _FILES[sol]
    d = sol_dir(sol)
    if d is None:
        _FILES[sol] = None
        return None
    try:
        html = _listing(BASE_URL + d + "/")
    except Exception:
        _FILES[sol] = None
        return None
    names = [n for n in re.findall(r'href="([^"]+\.csv)"', html)
             if n.startswith("ps_calib_%04d_" % sol)]
    if not names:
        _FILES[sol] = None
        return None
    names.sort()
    url = BASE_URL + d + "/" + names[0]
    try:
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
            _SIZE[sol] = int(r.headers.get("Content-Length", 0))
    except Exception:
        _SIZE[sol] = 0
    _FILES[sol] = url
    return url


def sol_of(ts):
    return int(235 + (ts - T235) // SOL_LEN)


def sol_start(sol):
    return T235 + (sol - 235) * SOL_LEN


def _get(url, lo, hi):
    req = urllib.request.Request(url, headers={"Range": "bytes=%d-%d" % (lo, hi),
                                                "User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30, context=CTX) as r:
        return r.read()


def _parse(blob):
    out = []
    for line in blob.decode("ascii", "replace").split("\r\n"):
        p = line.split(",")
        if len(p) < 6 or not p[4].endswith("Z"):
            continue
        try:
            t = datetime.strptime(p[4][:24].rstrip("Z"), "%Y-%jT%H:%M:%S.%f") \
                .replace(tzinfo=timezone.utc).timestamp()
            v = float(p[5])
        except Exception:
            continue
        out.append((t, v))
    return out


def _bisect(url, size, t_target):
    """按字节二分定位到首个 t >= t_target 的行（时间在文件内单调）。"""
    lo, hi = HDR, max(HDR + 1, size - 400)
    for _ in range(24):
        if lo >= hi - 1:
            break
        mid = (lo + hi) // 2
        try:
            blob = _get(url, mid, min(mid + 400, size - 1))
        except Exception:
            return None
        rows = _parse(blob)
        if not rows:
            lo = mid + 400
            continue
        if rows[0][0] < t_target:
            lo = mid + 1
        else:
            hi = mid
    return lo


def fetch_rows(sol, t_lo, t_hi):
    url = file_of(sol)
    if url is None:
        return None
    size = _SIZE.get(sol, 0)
    base = sol_start(sol)
    est = int(HDR + (t_lo - base) * 10 * ROW_AVG)
    hi_cap = max(HDR, size - 4000) if size else est
    off = max(HDR, min(est, hi_cap))
    rows, bpr = [], ROW_AVG
    for _ in range(6):
        try:
            blob = _get(url, off, off + 4000)
        except Exception:
            return None
        rows = _parse(blob)
        if not rows:
            return None
        bpr = 4000.0 / max(len(rows), 1)
        dt = t_lo - rows[0][0]
        if abs(dt) < 1.0:
            break
        step = int(dt * 10 * bpr)
        if step == 0:
            break
        off = max(HDR, min(off + step, hi_cap))
    want = int(off + (t_lo - rows[0][0]) * 10 * bpr)
    off2 = max(HDR, min(want, hi_cap) if size else want)
    try:
        blob = _get(url, off2, off2 + int((t_hi - t_lo + 4) * 10 * ROW_AVG) + 3000)
    except Exception:
        return None
    got = [(t, v) for t, v in _parse(blob) if t_lo - 2 <= t <= t_hi + 2]
    if len(got) > 100:
        return got
    # 估计法失败 → 二分兜底
    if size:
        pos = _bisect(url, size, t_lo)
        if pos:
            try:
                blob = _get(url, max(HDR, pos - 600),
                            min(size - 1, pos + int((t_hi - t_lo + 4) * 10 * ROW_AVG) + 3000))
            except Exception:
                return None
            got = [(t, v) for t, v in _parse(blob) if t_lo - 2 <= t <= t_hi + 2]
    return got if len(got) > 100 else None


if __name__ == "__main__":
    import time
    for sol, t0 in [(235, 1564143585.0), (436, 1572000000.0), (1100, 1608000000.0)]:
        t = time.time()
        r = fetch_rows(sol, t0, t0 + 62)
        print("sol %d -> %s rows, %.1fs" % (sol, None if r is None else len(r), time.time() - t))
        if r:
            print("   覆盖 %.1f s" % (r[-1][0] - r[0][0]))
