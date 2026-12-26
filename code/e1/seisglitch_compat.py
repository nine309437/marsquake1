# -*- coding: utf-8 -*-
"""SEISglitch 兼容层：在 ObsPy 1.5.x 上引入老版本符号。

背景：
  SEISglitch 1.0.1（2020 年）依赖三处老接口：
    1. numpy.distutils（numpy 2.x 已移除）—— 因此不能用 pip 安装，
       改为手动拷贝 seisglitch/ 到 site-packages
    2. pyyaml / statsmodels —— 已单独安装
    3. obspy.io.mseed.core.ObsPyMSEEDFilesizeTooLargeError ——
       ObsPy 1.5 已改名，这里补一个同名占位异常

用法：
    from seisglitch_compat import detect, remove
    # 若成功，detect.detector(...) 可用
"""

import warnings

warnings.filterwarnings("ignore")

import obspy.io.mseed.core as _mseed_core

# --- 补 ObsPy 1.5 里已改名的异常类
if not hasattr(_mseed_core, "ObsPyMSEEDFilesizeTooLargeError"):
    class ObsPyMSEEDFilesizeTooLargeError(Exception):
        pass

    _mseed_core.ObsPyMSEEDFilesizeTooLargeError = ObsPyMSEEDFilesizeTooLargeError

# --- 顺带补上 ObsPy 1.5 可能移动的表
try:
    import obspy.io.mseed.util as _mseed_util  # noqa: F401
except Exception:
    pass


def _try_import():
    try:
        from seisglitch import detect, remove  # noqa: F401
        return detect, remove, None
    except Exception as e:
        return None, None, e


detect, remove, error = _try_import()


if __name__ == "__main__":
    if error is None:
        print("SEISglitch 导入成功")
        import inspect
        for mod, name in ((detect, "detect"), (remove, "remove")):
            fns = [n for n, f in inspect.getmembers(mod, inspect.isfunction)
                   if not n.startswith("_")]
            print(f"  {name}: {fns[:12]}")
    else:
        print("SEISglitch 导入失败:", type(error).__name__, str(error)[:160])
