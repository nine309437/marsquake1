# -*- coding: utf-8 -*-
"""GPU 探针：判断当前 PyTorch 能否真正在显卡上跑起来。

被 setup_env_5060.ps1 调用，用于在多个 CUDA 轮子源之间做自动降级。

输出约定（供脚本 grep）：
  GPU_PROBE_RESULT: OK          可用
  GPU_PROBE_RESULT: NO_CUDA     装了 torch，但看不到 CUDA 设备（多为驱动未装）
  GPU_PROBE_RESULT: NO_KERNEL   看得到设备，但没有对应架构的内核（轮子不含 sm_120）
  GPU_PROBE_RESULT: ERROR       其他错误

退出码：0 可用 / 2 无设备 / 3 内核缺失 / 9 其他
"""

import sys

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def result(tag, detail=""):
    print(f"GPU_PROBE_RESULT: {tag}")
    if detail:
        print(detail)
    sys.exit({"OK": 0, "NO_CUDA": 2, "NO_KERNEL": 3}.get(tag, 9))


try:
    import torch
except Exception as e:
    print(f"torch import failed: {e}")
    result("ERROR", str(e))

print(f"torch         : {torch.__version__}")

if not torch.cuda.is_available():
    print("torch.cuda.is_available() = False")
    print("Hint: NVIDIA driver missing, or the wheel has no CUDA support.")
    result("NO_CUDA")

i = torch.cuda.current_device()
name = torch.cuda.get_device_name(i)
cap = torch.cuda.get_device_capability(i)
vram = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
print(f"device        : {name}")
print(f"capability    : sm_{cap[0]}{cap[1]}")
print(f"vram          : {vram:.1f} GB")

if cap != (12, 0):
    print(f"WARN: expected (12, 0) for RTX 5060 (Blackwell), got {cap}")
    print("      If this is a different GPU, the check below still decides.")
else:
    print("OK: Blackwell sm_120 detected")

try:
    a = torch.randn(1024, 1024, device="cuda")
    b = a @ a
    torch.cuda.synchronize()
    print(f"matmul        : passed (mean {b.mean().item():.4f})")
except RuntimeError as e:
    msg = str(e)
    print(f"matmul        : FAILED -> {msg[:200]}")
    if "kernel image" in msg:
        print("Cause: this wheel does not contain kernels for this GPU architecture.")
        result("NO_KERNEL", msg[:200])
    result("ERROR", msg[:200])

result("OK")
