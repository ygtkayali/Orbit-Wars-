"""Lazy ctypes binding for the optional native first_hit_turn kernel.

Editable local checkouts can build ``_geomkernel.c`` for faster aim checks. If
compilation or loading fails, KERNEL is None and geometry falls back to Python.
Bundled single-file submissions do not carry the C source, so this must fail
closed without changing behavior.
"""
import ctypes
import os
import subprocess
import sysconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "_geomkernel.c")
_SO = os.path.join(_HERE, "_geomkernel_native.so")

_DBL = ctypes.POINTER(ctypes.c_double)
_INT = ctypes.POINTER(ctypes.c_int)


def _needs_build():
    return (
        os.path.exists(_SRC)
        and (not os.path.exists(_SO)
             or os.path.getmtime(_SO) < os.path.getmtime(_SRC))
    )


def _build():
    cc = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    cc = cc.split()[0]
    tmp = f"{_SO}.{os.getpid()}.tmp"
    cmd = [cc, "-O3", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"]
    subprocess.run(cmd, check=True, capture_output=True)
    os.replace(tmp, _SO)


def _load():
    try:
        if _needs_build():
            _build()
        if not os.path.exists(_SO):
            return None
        lib = ctypes.CDLL(_SO)
    except Exception:
        return None
    fn = lib.first_hit_turn_c
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        _DBL, _DBL, _DBL,
        _INT, _DBL, _DBL,
        _INT, _INT, _DBL, _DBL, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
    ]
    return fn


KERNEL = _load()
