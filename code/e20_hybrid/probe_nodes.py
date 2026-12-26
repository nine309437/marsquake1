# -*- coding: utf-8 -*-
"""E20 诊断 2：在已知有数据的日期/节点上试探各通道是否可取。

已知事实：
  - data/raw/insight/XB.ELYSE.02.BH.YYYYMMDD.mseed 有 415 天，说明 02.BH? 可取
  - data/raw/apss/XB.ELYSE.50.VDO.20190326/0407/0411/0501/0502 可取，说明 50.VDO 可取

策略：
  1. 在这些已知日期上试探 loc=02/12 的 BDO、loc=10 的 VWS/VWD
  2. 同时试 IRIS 与 EARTHSCOPE 两个节点
  3. 统计每个 (节点, loc, cha, 日期) 的成功与否

控制台只输出 ASCII。
"""

import os
import glob

HERE = os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))


def local_dates():
    ins = sorted(glob.glob(os.path.join(HERE, "data", "raw", "insight",
                                        "XB.ELYSE.02.BH.*.mseed")))
    out = []
    for p in ins[:3] + ins[len(ins) // 2: len(ins) // 2 + 2]:
        out.append(os.path.basename(p).split(".")[4])
    ap = sorted(glob.glob(os.path.join(HERE, "data", "raw", "apss", "*.mseed")))
    for p in ap[:2]:
        out.append(os.path.basename(p).split(".")[4])
    return out


def main():
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client

    dates = local_dates()
    print("test dates:", dates)

    targets = [("02", "BDO"), ("12", "BDO"), ("10", "VWS"), ("10", "VWD"),
               ("50", "VDO"), ("02", "BH?"), ("10", "VDO"), ("10", "LWS")]

    for node in ("IRIS", "EARTHSCOPE"):
        try:
            cli = Client(node, timeout=90)
        except Exception as e:
            print("\n[%s] client failed: %s" % (node, e))
            continue
        print("\n=== node %s ===" % node)
        for loc, cha in targets:
            hits = []
            for d in dates:
                try:
                    t0 = UTCDateTime(d + "T00:00:00")
                    st = cli.get_waveforms("XB", "ELYSE", loc, cha,
                                           t0, t0 + 600)
                    if len(st):
                        tr = st[0]
                        hits.append("%s(npts=%d,fs=%.2f)"
                                    % (d, tr.stats.npts,
                                       tr.stats.sampling_rate))
                except Exception:
                    pass
            mark = "OK  " if hits else "--  "
            print("  %s %s.%-4s  %s"
                  % (mark, loc, cha, "; ".join(hits[:3]) if hits else "all 204"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
