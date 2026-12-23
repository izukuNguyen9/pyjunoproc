"""SPICE access (spiceypy). Kernel selection/download lives in kernels.py; this module only loads them."""
from ._log import stderr_log
import os
import numpy as np

try:
    import spiceypy as sp
except ImportError:  # pragma: no cover
    sp = None

from .geometry import FRAMELETS

JUNOCAM_FRAME = "JUNO_JUNOCAM"
FILTER_IDS = {"blue": -61501, "green": -61502, "red": -61503, "methane": -61504, "clear": -61500}


def _require():
    if sp is None:
        raise ImportError("spiceypy not installed: pip install spiceypy")


def check_ik(log=stderr_log):
    """Compare the hard-coded framelet model (from IK v03 via kmgill) with whatever IK is loaded."""
    bad = []
    for name, fid in FILTER_IDS.items():
        fr = FRAMELETS[name]
        for key, mine in (("DISTORTION_X", fr.cx), ("DISTORTION_Y", fr.cy), ("DISTORTION_K1", fr.k1),
                          ("DISTORTION_K2", fr.k2), ("FOCAL_LENGTH", fr.focal_length), ("PIXEL_SIZE", fr.pixel_size)):
            try:
                v = sp.gdpool(f"INS{fid}_{key}", 0, 1)[0]
            except Exception:
                log(f"IK check: INS{fid}_{key} not found in the kernel pool (skipped)")
                return bad
            if not np.isclose(v, mine, rtol=1e-9, atol=0):
                bad.append((name, key, mine, float(v)))
    if bad:
        for b in bad:
            log(f"WARNING IK differs from built-in framelet model: {b[0]} {b[1]}: code={b[2]!r} IK={b[3]!r}")
    else:
        log("IK check: framelet model matches the loaded IK")
    return bad


class SpicePointing:
    """Callable: pointing(et) -> 3x3 matrix M with v_J2000 = M @ v_JUNO_JUNOCAM."""

    def __init__(self, plan, log=stderr_log):
        _require()
        sp.kclear()
        for p in plan.base:
            sp.furnsh(p)
        for p in plan.cks:                      # later kernels take precedence
            sp.furnsh(p)
        self.plan = plan
        log(f"Kernels: {len(plan.base)} base, {len(plan.cks)} CK ({plan.ck_kind}): "
            + ", ".join(os.path.basename(c) for c in plan.cks))
        for n in plan.notes:
            log("NOTE: " + n)
        self.ik_diffs = check_ik(log)

    def ik_timing(self):
        """(START_TIME_BIAS, INTERFRAME_DELTA) in seconds from the loaded IK, or None if absent."""
        try:
            return (float(sp.gdpool("INS-61500_START_TIME_BIAS", 0, 1)[0]),
                    float(sp.gdpool("INS-61500_INTERFRAME_DELTA", 0, 1)[0]))
        except Exception:
            return None

    def geometry(self, ets, target=None):
        """Spacecraft-to-body vectors (J2000, km), body-fixed->J2000 rotations and the radii of the target body (Jupiter if none is given) at
        the given times: what a map projection or a grid needs (ray / ellipsoid intersection). A moon needs a satellite ephemeris
        (jup*.bsp from NAIF's generic_kernels/spk/satellites) in the spk/ folder of the kernel directory."""
        name = (target or "JUPITER").strip().upper()
        if name.endswith("*"):
            name = name[:-1]
        name = name or "JUPITER"
        try:
            vc = np.array([sp.spkpos(name, e, "J2000", "NONE", "JUNO")[0] for e in ets], np.float64)
            rbf = np.array([sp.pxform("IAU_" + name, "J2000", e) for e in ets], np.float64)
            radii = np.array(sp.bodvrd(name, "RADII", 3)[1], np.float64)
        except Exception as e:
            hint = ("" if name == "JUPITER" else f" For {name} a satellite ephemeris is needed: put a jup*.bsp from NAIF's "
                    f"generic_kernels/spk/satellites in the spk/ folder of the kernel directory.")
            raise RuntimeError(f"No spacecraft position / {name} orientation from the loaded kernels ({e}). This needs a Juno trajectory SPK "
                               f"that links JUNO to {name} (spk_rec_*.bsp) and the PCK.{hint}") from e
        return vc, rbf, radii

    def __call__(self, et):
        try:
            return np.array(sp.pxform(JUNOCAM_FRAME, "J2000", et))
        except Exception as e:
            raise RuntimeError(f"No pointing for ET={et}: {e}") from e


def str2et(iso):
    _require()
    return sp.str2et(iso)
