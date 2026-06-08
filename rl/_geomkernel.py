"""Lazy build + ctypes binding for the native first_hit_turn kernel.

The kernel (`_geomkernel.c`) is bit-identical to the Python geometry path (same
libm calls), so it is gated by the exact-equality equivalence tests. It is
training-only (rl/ is not the Kaggle submission), so a local `cc -O3 -shared`
build is all that is needed. If compilation is unavailable, `KERNEL` is None and
geometry.py transparently falls back to the pure-Python loop.
"""
import ctypes
import os
import subprocess
import sysconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "_geomkernel.c")
# NB: stem must differ from this module's name, else Python's importer picks the
# .so up as an extension module (no PyInit) and shadows this loader.
_SO = os.path.join(_HERE, "_geomkernel_native.so")

_DBL = ctypes.POINTER(ctypes.c_double)
_INT = ctypes.POINTER(ctypes.c_int)


def _needs_build():
    return (not os.path.exists(_SO)
            or os.path.getmtime(_SO) < os.path.getmtime(_SRC))


def _build():
    cc = os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc"
    cc = cc.split()[0]                       # strip any default flags
    # Build to a pid-unique temp then atomically rename, so concurrent spawn
    # workers racing the first build can't observe a half-written .so.
    tmp = f"{_SO}.{os.getpid()}.tmp"
    cmd = [cc, "-O3", "-shared", "-fPIC", "-o", tmp, _SRC, "-lm"]
    subprocess.run(cmd, check=True, capture_output=True)
    os.replace(tmp, _SO)


def _load():
    try:
        if _needs_build():
            _build()
        lib = ctypes.CDLL(_SO)
    except Exception:
        return None
    fn = lib.first_hit_turn_c
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_double, ctypes.c_double, ctypes.c_double,   # from_x, from_y, source_radius
        ctypes.c_int, ctypes.c_int,                          # target_idx, n_planets
        _DBL, _DBL, _DBL,                                    # px, py, pradius
        _INT, _DBL, _DBL,                                    # is_orbiting, orb_r, base_theta
        _INT, _INT, _DBL, _DBL, ctypes.c_int,                # is_comet, comet_len, comet_x, comet_y, max_phase
        ctypes.c_double, ctypes.c_double, ctypes.c_double,   # av, speed, angle
        ctypes.c_int, ctypes.c_int,                          # max_turns, phase_offset
        ctypes.c_double, ctypes.c_double, ctypes.c_double,   # sun_x, sun_y, sun_radius
        ctypes.c_double,                                     # launch_clearance
    ]
    return fn


KERNEL = _load()
