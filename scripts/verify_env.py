# -*- coding: utf-8 -*-
"""阶段一自检：Python / 加速器 / 科学栈是否就绪。

用法：
  python scripts/verify_env.py                 # 允许纯 CPU 通过（无 NVIDIA 的开发机）
  python scripts/verify_env.py --require-gpu   # 必须有加速器才通过（目标算力机用）

退出码 0 表示通过，1 表示硬性失败。

控制台输出使用英文：Windows 默认代码页 936 下中文会乱码。
"""

import argparse
import sys
import platform

FAIL = []
INFO = []


def line(tag, msg):
    print(f"[{tag}] {msg}")


def matmul(torch, device, label):
    """在指定设备上跑一次最小矩阵乘，验证内核能真正执行。"""
    try:
        a = torch.randn(512, 512, device=device)
        b = a @ a
        if device != "cpu":
            torch_accel_sync(torch, device)
        line("OK", f"{label} matmul passed (mean {b.mean().item():.4f})")
        return True
    except RuntimeError as e:
        msg = str(e)
        if "kernel image" in msg:
            FAIL.append(f"{label}: device visible but no usable kernel "
                        f"(wheel lacks this GPU architecture)")
        else:
            FAIL.append(f"{label} matmul error: {e}")
        return False


def torch_accel_sync(torch, device):
    try:
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elif device.startswith("xpu"):
            torch.xpu.synchronize()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-gpu", action="store_true",
                    help="fail when no CUDA/XPU accelerator is usable")
    args = ap.parse_args()

    line("OK", f"Python {sys.version.split()[0]}  ({platform.system()} {platform.machine()})")

    # ---------- NumPy ----------
    try:
        import numpy as np
        line("OK", f"numpy {np.__version__}")
    except Exception as e:
        FAIL.append(f"numpy import failed: {e}")

    # ---------- PyTorch ----------
    torch = None
    try:
        import torch
        line("OK", f"torch {torch.__version__}")
    except Exception as e:
        FAIL.append(f"torch import failed: {e}")

    accelerator = None
    if torch is not None:
        # CPU 永远可用，先跑一次基准
        matmul(torch, "cpu", "CPU")

        if torch.cuda.is_available():
            i = torch.cuda.current_device()
            cap = torch.cuda.get_device_capability(i)
            line("OK", f"CUDA: {torch.cuda.get_device_name(i)}   sm_{cap[0]}{cap[1]}")
            if cap == (12, 0):
                line("OK", "sm_120 (Blackwell) detected as expected")
            if matmul(torch, "cuda", "CUDA"):
                accelerator = "cuda"
        else:
            INFO.append("no CUDA device (normal on machines without an NVIDIA GPU)")

        if accelerator is None and hasattr(torch, "xpu"):
            try:
                if torch.xpu.is_available():
                    line("OK", f"XPU: {torch.xpu.get_device_name(0)}")
                    if matmul(torch, "xpu", "XPU"):
                        accelerator = "xpu"
                else:
                    INFO.append("torch has XPU support but no Intel GPU is visible "
                                "(driver or Level Zero runtime missing)")
            except Exception as e:
                INFO.append(f"XPU probe failed: {e}")

    if accelerator is None:
        INFO.append("running in CPU-only mode")
        if args.require_gpu:
            FAIL.append("--require-gpu was set but no usable CUDA/XPU accelerator was found")

    # ---------- 地震学栈 ----------
    for mod, label in (("obspy", "ObsPy"), ("seisbench", "SeisBench")):
        try:
            m = __import__(mod)
            line("OK", f"{label} {getattr(m, '__version__', 'unknown')}")
        except Exception as e:
            FAIL.append(f"{label} import failed: {e}")

    # ---------- 汇总 ----------
    print("-" * 60)
    for i in INFO:
        print(f"[INFO] {i}")
    if FAIL:
        for f in FAIL:
            print(f"[FAIL] {f}")
        print(f"\nRESULT: NOT PASSED ({len(FAIL)} failures)")
        return 1

    mode = accelerator.upper() if accelerator else "CPU"
    print(f"\nRESULT: PASSED  (compute mode: {mode})")
    if accelerator is None:
        print("Note: CPU mode is fine for E1 inference. Use --require-gpu on the GPU box.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
