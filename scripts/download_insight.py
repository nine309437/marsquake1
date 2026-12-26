# -*- coding: utf-8 -*-
"""从 EarthScope（原 IRIS）拉取 InSight SEIS 波形。

默认参数来自 EarthScope 的 InSight 数据发布说明：
  网络代码 XB，科学数据台站 ELYSE（另有状态数据 ELYHK、部署前数据 ELYS0/ELYH0）。

用法：
  python scripts/download_insight.py --days 3
  python scripts/download_insight.py --start 2019-07-26 --days 7
  python scripts/download_insight.py --days 1 --chan "EH?"     # 短周期通道

产出：
  data/raw/insight/XB.ELYSE.<日期>.mseed
  figs/insight_preview.png（首日三分量波形）

引用要求（写进报告与 README，勿省）：
  DOI  10.18715/SEIS.INSIGHT.XB_2016
  Lognonne et al., 2019, Space Science Reviews, 215: 12
  以及 EarthScope 数据发布说明中的指定致谢句（逐字照抄，不得改写）

控制台输出使用英文，避免 GBK 代码页乱码。
"""

import argparse
import os
import sys

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

try:
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
except ImportError:
    sys.exit("ObsPy is missing. Run: pip install obspy")

CITATION = """
------------------------------------------------------------
Citations required in any report or README (do not omit):
  1) SEIS data DOI: 10.18715/SEIS.INSIGHT.XB_2016
  2) Lognonne, P., Banerdt, W.B., Giardini, D. et al.,
     Space Science Reviews, 215: 12 (2019)
  3) Acknowledgement: copy verbatim from the EarthScope
     data release note; do not reword.
------------------------------------------------------------
"""


def get_client():
    """优先走 IRIS 别名，失败则直连 EarthScope 新域名。"""
    for kwargs in ({"service": "IRIS"}, {"base_url": "https://service.earthscope.org"}):
        try:
            c = Client(**kwargs)
            c.get_stations(network="XB", station="ELYSE", level="station")
            return c
        except Exception as e:
            print(f"  connection attempt failed ({kwargs}): {e}")
    raise RuntimeError("Cannot reach EarthScope / IRIS. Check network or proxy.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-07-26", help="start date YYYY-MM-DD")
    ap.add_argument("--days", type=int, default=3, help="number of days, default 3")
    ap.add_argument("--net", default="XB")
    ap.add_argument("--sta", default="ELYSE")
    ap.add_argument("--loc", default="*")
    ap.add_argument("--chan", default="HH?", help="HH?=VBB 20 Hz, EH?=short period")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    outdir = args.outdir or os.path.join(root, "data", "raw", "insight")
    figdir = os.path.join(root, "figs")
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(figdir, exist_ok=True)

    t0 = UTCDateTime(args.start)
    print(f"target: {args.net}.{args.sta} loc={args.loc} cha={args.chan}, {args.days} day(s)")
    client = get_client()

    streams = []
    for d in range(args.days):
        s = t0 + d * 86400
        e = s + 86400
        tag = s.strftime("%Y%m%d")
        print(f"  fetching {s.date} ...", end="", flush=True)
        try:
            st = client.get_waveforms(args.net, args.sta, args.loc, args.chan, s, e)
        except Exception as ex:
            print(f" failed ({ex})")
            continue
        if len(st) == 0:
            print(" empty")
            continue
        path = os.path.join(outdir, f"{args.net}.{args.sta}.{tag}.mseed")
        st.write(path, format="MSEED")
        streams.append(st)
        print(f" {len(st)} traces, {os.path.getsize(path)/1e6:.1f} MB -> {os.path.basename(path)}")

    if not streams:
        print("No data retrieved.")
        print("Likely causes: date outside the mission window (2018-11 to 2022-12),")
        print("or wrong channel code. Try --chan HH? first, then EH?,")
        print("and keep the default start date 2019-07-26.")
        return 1

    st = streams[0].copy()
    print(f"\ntotal files: {len(streams)}. first day has {len(st)} traces:")
    for tr in st:
        print(f"  {tr.id}  {tr.stats.sampling_rate:g} Hz  {tr.stats.npts} samples  "
              f"{tr.stats.starttime} ~ {tr.stats.endtime}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        st_plot = streams[0].copy()
        st_plot.merge(method=1, fill_value=0)
        n = min(3, len(st_plot))
        fig, axes = plt.subplots(n, 1, figsize=(11, 2.2 * n), sharex=True)
        if n == 1:
            axes = [axes]
        for ax, tr in zip(axes, st_plot[:n]):
            ax.plot(tr.times(), tr.data, lw=0.4, color="k")
            ax.set_ylabel(tr.stats.channel)
            ax.set_title(f"{tr.id}  {tr.stats.starttime.date}", fontsize=9)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("seconds since start")
        fig.tight_layout()
        fpath = os.path.join(figdir, "insight_preview.png")
        fig.savefig(fpath, dpi=130)
        print(f"\npreview figure: {fpath}")
    except Exception as e:
        print(f"\nplotting skipped: {e}")

    print(CITATION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
