"""Programs that end when the one that started them ends, however that happens: closed, crashed or killed."""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from functools import lru_cache


def _job():
    """A Windows job: every program in it, and all they start, is ended when the last hold on it is gone. Windows lets go of it for a program that ends."""
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", wintypes.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", wintypes.DWORD), ("f", ctypes.c_size_t), ("g", wintypes.DWORD), ("h", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_uint64 * 6), ("more", ctypes.c_size_t * 4)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype, k.CreateJobObjectW.argtypes = wintypes.HANDLE, [ctypes.c_void_p, wintypes.LPCWSTR]
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.AssignProcessToJobObject.argtypes, k.CloseHandle.argtypes = [wintypes.HANDLE, wintypes.HANDLE], [wintypes.HANDLE]
    job, limits = k.CreateJobObjectW(None, None), Extended()
    limits.basic.flags = 0x2000        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    return k, job


_mine = lru_cache(1)(_job)


def to_me(process: subprocess.Popen) -> subprocess.Popen:
    """End this program, and all it starts, when the one that calls this ends."""
    if os.name == "nt":
        k, job = _mine()
        k.AssignProcessToJobObject(job, int(process._handle))
    return process


def alone(process: subprocess.Popen):
    """The same, but it can also be ended earlier with all it started, by calling what this returns. None where there are no jobs."""
    if os.name != "nt":
        return None
    k, job = _job()
    k.AssignProcessToJobObject(job, int(process._handle))
    return lambda: k.CloseHandle(job)


def end_with(pid: int):
    """End this program when that one ends. For a program that was started by another one in between."""
    import psutil

    def wait():
        try:
            psutil.Process(pid).wait()
        except psutil.NoSuchProcess:
            pass
        os._exit(0)
    threading.Thread(target=wait, daemon=True).start()
