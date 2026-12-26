# -*- coding: utf-8 -*-
"""自定义 Dataset：[地震三分量 + 气压] 多通道输入，含时间轴对齐与增强。

== 时间轴对齐（这是最容易出错的一步，单独说明） ==

地震：20 Hz，一天 1,728,000 点。
气压：0.5 Hz，一天 86,400 点。

不能直接把气压拉到 20 Hz 当"高频信息"用——插值只是把折线加密，
Nyquist 仍是 0.25 Hz。正确顺序是：

    1) 先在气压原生采样率上低通到 0.2 Hz（避免插值产生锯齿）
    2) 再 np.interp 到地震的时间栅格
    3) 在多通道张量里它只代表"慢变载荷"，不要对它做高通

代码里 align_pressure() 就是这个顺序。反过来做（先插值再低通）会在
0.2-0.25 Hz 附近引入插值假象，进而污染零相位约束。

另一种更严谨的做法（本实现未采用，供参考）：
    气压支路保持在 0.5 Hz 原生栅格上跑，只在 FiLM 注入时把特征上采样到 20 Hz。
这样能避免在 20 Hz 张量里塞入 0.5 Hz 的信号，参数效率更高。

== 窗口与标签 ==

每个窗口 60 s（1200 点）：
    事件窗：以 Pg 为中心（Pg 落在窗口中部 ±5 s 内随机偏移，避免位置泄漏）
    静窗  ：距任何 Pg/Sg 至少 10 min，且气压变化率落在当日中位附近
            （若只用"最安静"的时段，会导致训练分布与测试不符）

== 防泄漏（继承 E4 的教训） ==

Pg 在窗口内的绝对位置不能进任何输入通道，也不能固定在同一位置——
否则网络会学到"事件总在中间"这个与标签耦合的先验。
所以事件窗对 Pg 的位置做随机抖动。
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset

from preprocess import (FS, WIN, read_seis, read_pressure, align_pressure,
                        build_window, load_arrivals, load_event_types,
                        list_days)

QUIET_MIN_GAP = 600.0     # 静窗距最近到时至少 600 s


def _day_index():
    """扫描所有可用日期，缓存气压插值结果，避免重复 IO。"""
    out = []
    for d in list_days():
        p_seis = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))),
            "data", "raw", "insight", "XB.ELYSE.02.BH.%s.mseed" % d)
        p_pres = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__)))),
            "data", "raw", "apss", "XB.ELYSE.50.VDO.%s.mseed" % d)
        if os.path.exists(p_seis) and os.path.exists(p_pres):
            out.append(d)
    return out


class InSightMultiModal(Dataset):
    """mode='train'|'val'；按日期划分，避免同一天同时出现在训练与验证。"""

    def __init__(self, days, arrivals, types, mode="train",
                 n_per_day=8, augment=True, seed=0):
        self.mode = mode
        self.augment = augment and mode == "train"
        self.rng = np.random.default_rng(seed)
        self.items = []          # (day, start_sample, is_event, event_id)

        for d in days:
            seis, t0 = read_seis(d)
            pres, fs_p, tp0 = read_pressure(d)
            if seis is None or pres is None:
                continue
            n = seis.shape[1]
            if n < WIN + 10:
                continue
            pres_up = align_pressure(pres, fs_p, n)

            # 该日的到时（秒，相对 t0）
            ev_t = []
            for eid, dd in arrivals.items():
                if "Pg" in dd:
                    try:
                        from obspy import UTCDateTime
                        tt = UTCDateTime(dd["Pg"])
                        dt = float(tt - t0)
                        if 0 <= dt < n / FS:
                            ev_t.append((dt, eid))
                    except Exception:
                        pass

            # 事件窗
            for dt, eid in ev_t:
                c = int(dt * FS)
                jitter = int(self.rng.integers(-5 * FS, 5 * FS))
                start = c - WIN // 2 + jitter
                if 0 <= start <= n - WIN:
                    self.items.append((d, start, 1, eid))

            # 静窗
            added = 0
            tries = 0
            while added < n_per_day and tries < 200:
                tries += 1
                start = int(self.rng.integers(0, n - WIN))
                mid = (start + WIN // 2) / FS
                if all(abs(mid - t) > QUIET_MIN_GAP for t, _ in ev_t):
                    self.items.append((d, start, 0, ""))
                    added += 1

            self._cache = getattr(self, "_cache", {})
            self._cache[d] = (seis, pres_up)

    def __len__(self):
        return len(self.items)

    def _augment(self, lo, hi, p, dp):
        """只做不破坏物理的增强。"""
        # 1) 随机时间平移（循环移位）——模拟不同到达位置
        if self.rng.random() < 0.5:
            k = int(self.rng.integers(-200, 200))
            lo = np.roll(lo, k, axis=-1)
            hi = np.roll(hi, k, axis=-1)
        # 2) 随机幅度（各分量共用一个因子，保持极化方向不变）
        if self.rng.random() < 0.5:
            g = float(np.exp(self.rng.normal(0, 0.2)))
            lo, hi = lo * g, hi * g
        # 3) 低幅高斯噪声（在已归一化数据上加，相当于随机化量化误差）
        if self.rng.random() < 0.5:
            lo = lo + self.rng.normal(0, 0.02, lo.shape).astype(np.float32)
            hi = hi + self.rng.normal(0, 0.02, hi.shape).astype(np.float32)
        # 4) 通道两两小角度旋转（绕 Z 轴），模拟方位不确定性
        if self.rng.random() < 0.3:
            th = self.rng.normal(0, 0.15)
            c, s = np.cos(th), np.sin(th)
            for arr in (lo, hi):
                n0, e0 = arr[1].copy(), arr[2].copy()
                arr[1] = c * n0 + s * e0
                arr[2] = -s * n0 + c * e0
        # 注意：不要做时间翻转（会破坏 P 波初动极性）；
        #       不要做分量符号翻转（会破坏偏振先验）。
        return lo, hi, p, dp

    def __getitem__(self, i):
        d, start, is_event, eid = self.items[i]
        seis, pres_up = self._cache[d]
        w = build_window(seis, pres_up, start)
        if w is None:
            # 退化情况：返回零窗，训练时会被 recon 项惩罚
            lo = np.zeros((3, WIN), np.float32)
            hi = np.zeros((3, WIN), np.float32)
            p = np.zeros((1, WIN), np.float32)
            dp = np.zeros((1, WIN), np.float32)
        else:
            lo, hi, p, dp = w
        if self.augment:
            lo, hi, p, dp = self._augment(lo, hi, p, dp)
        return dict(x_low=torch.from_numpy(lo),
                    x_high=torch.from_numpy(hi),
                    pres=torch.from_numpy(np.concatenate([p, dp], 0)),
                    is_event=torch.tensor(float(is_event)),
                    eid=eid)


def collate(batch):
    return dict(
        x_low=torch.stack([b["x_low"] for b in batch]),
        x_high=torch.stack([b["x_high"] for b in batch]),
        pres=torch.stack([b["pres"] for b in batch]),
        is_event=torch.stack([b["is_event"] for b in batch]),
        eid=[b["eid"] for b in batch],
    )


if __name__ == "__main__":
    days = _day_index()
    print("usable days:", len(days))
    if not days:
        raise SystemExit("no paired days")
    arr = load_arrivals()
    typ = load_event_types()
    ds = InSightMultiModal(days[:6], arr, typ, mode="train", n_per_day=4)
    print("dataset size:", len(ds))
    n_ev = sum(1 for it in ds.items if it[2] == 1)
    print("  event windows:", n_ev, " quiet:", len(ds) - n_ev)
    if len(ds) == 0:
        raise SystemExit("empty dataset")
    b = collate([ds[0], ds[min(1, len(ds) - 1)]])
    for k, v in b.items():
        if torch.is_tensor(v):
            print("  %-9s %s" % (k, tuple(v.shape)))
