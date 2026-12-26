# -*- coding: utf-8 -*-
"""极简 miniSEED 读取器（纯 numpy）：本机 InSight XB 文件，Steim2 为主。

为什么自己写：本机所有 Python 环境都没有 obspy，pip 装包被沙箱拒写（Errno 13），
IRIS/EarthScope 对 XB 波形一律 204（无数据），因此必须直接解析
data/raw/insight/*.mseed。

结构：48 字节定长头 + Blockette 1000（8 字节）+ 数据区。
Steim2：数据区首字 = 首样本；其后每 64 字节为一帧 = 1 个 nibble 字 + 15 个数据字。
自检：每帧解码不得跨帧取数，最终样本数必须等于头里的 nsamp，否则抛错。
"""

import struct
import numpy as np
from datetime import datetime, timedelta, timezone

SUB3 = "6x5"          # Steim2 的 11 类第 4 个子编码：本机数据按 6×5 位解析（可用 7x4 覆写）


def _btime(b):
    yr, dy, hr, mn, sc, _un, frac = struct.unpack(">HHBBBBH", b[20:30])
    return datetime(yr, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=dy - 1, hours=hr, minutes=mn, seconds=sc, microseconds=frac * 100)


def _steim2(words, npts):
    frames = (len(words) - 1) // 16
    x = int(words[0])
    out = [x]
    k = 1
    for f in range(frames):
        if k >= npts:
            break
        base = 1 + 16 * f
        nib = int(words[base])
        p = base + 1
        stop = base + 16
        i = 0
        while i < 16 and k < npts:
            code = (nib >> (30 - 2 * i)) & 0x3
            i += 1
            if p >= stop:
                break
            if code == 1:
                d = int(words[p]) & 0x3FFFFFFF
                p += 1
                if d & 0x20000000:
                    d -= 0x40000000
                x += d
                out.append(x); k += 1
            elif code == 2:
                v = int(words[p]); p += 1
                for sh in (15, 0):
                    d = (v >> sh) & 0x7FFF
                    if d & 0x4000:
                        d -= 0x8000
                    x += d
                    out.append(x); k += 1
                    if k >= npts:
                        break
            elif code == 3:
                sub = (nib >> (30 - 2 * i)) & 0x3 if i < 16 else 0
                i += 1
                v = int(words[p]); p += 1
                if sub == 0:
                    width, shs = 10, (20, 10, 0)
                elif sub == 1:
                    width, shs = 8, (24, 16, 8, 0)
                elif sub == 2:
                    width, shs = 6, (24, 18, 12, 6, 0)
                else:
                    if SUB3 == "7x4":
                        width, shs = 4, (28, 24, 20, 16, 12, 8, 4, 0)
                    else:
                        width, shs = 5, (25, 20, 15, 10, 5, 0)
                m = (1 << width) - 1
                sgn = 1 << (width - 1)
                for sh in shs:
                    d = (v >> sh) & m
                    if d & sgn:
                        d -= (1 << width)
                    x += d
                    out.append(x); k += 1
                    if k >= npts:
                        break
            else:
                if p + 1 >= stop:
                    break
                cnt = int(words[p]); val = int(words[p + 1]); p += 2
                if cnt == 0:
                    continue          # 空标志：不产生样本，继续下一 nibble
                if cnt > npts - k + 8:
                    continue          # 异常计数（多为填充），跳过
                for _ in range(cnt):
                    if k >= npts:
                        break
                    out.append(val); k += 1
                x = val
    if k != npts:
        raise ValueError("Steim2 样本数不符：%d != %d" % (k, npts))
    return np.array(out, dtype=np.int64)


def read_mseed(path, max_records=None):
    """返回 {loc.cha: dict(t0s=np.array, fs=float, segs=[np.array])}。"""
    raw = open(path, "rb").read()
    pos, nrec = 0, 0
    chans = {}
    while pos + 64 <= len(raw):
        h = raw[pos:pos + 64]
        if h[:6] == b"\x00" * 6:
            break
        cha = h[15:18].decode("ascii", "replace")
        if not cha.strip():
            pos += 512
            continue
        loc = h[13:15].decode("ascii", "replace").strip()
        t0 = _btime(h).timestamp()
        ns = struct.unpack(">H", h[30:32])[0]
        srf = struct.unpack(">h", h[32:34])[0]
        srm = struct.unpack(">h", h[34:36])[0]
        fs = float(srf) * srm if srm > 0 else (float(srf) / abs(srm) if srm < 0 else float(srf))
        doff = struct.unpack(">H", h[44:46])[0]
        boff = struct.unpack(">H", h[46:48])[0]
        enc, recpow = 3, 12
        if boff and boff + 8 <= len(h):
            if struct.unpack(">H", h[boff:boff + 2])[0] == 1000:
                enc, recpow = h[boff + 4], h[boff + 6]
        reclen = 2 ** recpow
        rec = raw[pos:pos + reclen]
        dat = rec[doff:]
        if enc == 11:
            words = np.frombuffer(dat[:len(dat) // 4 * 4], dtype=">u4")
            y = _steim2(words, ns).astype(np.float64)
        elif enc == 1:
            y = np.frombuffer(dat[:ns * 4], dtype=">i4").astype(np.float64)
        elif enc == 0:
            y = np.frombuffer(dat[:ns * 2], dtype=">i2").astype(np.float64)
        elif enc == 3:
            y = np.frombuffer(dat[:ns * 4], dtype=">f4").astype(np.float64)
        else:
            raise ValueError("不支持的编码 %d（%s）" % (enc, path))
        key = "%s.%s" % (loc, cha)
        d = chans.setdefault(key, dict(t0s=[], fs=fs, segs=[]))
        d["t0s"].append(t0)
        d["segs"].append(y)
        nrec += 1
        pos += reclen
        if max_records and nrec >= max_records:
            break
    out = {}
    for k, v in chans.items():
        order = np.argsort(np.array(v["t0s"]))
        out[k] = dict(t0s=np.array(v["t0s"])[order],
                      fs=v["fs"], segs=[v["segs"][i] for i in order])
    return out


if __name__ == "__main__":
    import sys
    p = sys.argv[1]
    d = read_mseed(p, max_records=int(sys.argv[2]) if len(sys.argv) > 2 else 200)
    for k, v in d.items():
        a = np.concatenate(v["segs"])
        print("%-8s fs=%.1f recs=%d samples=%d t0=%s" %
              (k, v["fs"], len(v["t0s"]), len(a),
               datetime.fromtimestamp(v["t0s"][0], timezone.utc)))
        print("   min %.0f  max %.0f  rms %.0f" % (a.min(), a.max(), np.sqrt((a ** 2).mean())))
