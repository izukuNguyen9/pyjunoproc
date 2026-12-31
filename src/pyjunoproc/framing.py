"""Field of view of the fisheye output.

kmgill's process.rs builds `FisheyeEquisolidLens(width, height, 13.0, fov)`: a frame covering `fov` degrees, pointed along the camera boresight
at the middle of the image. The view is not moved to the planet. This module only chooses the field of view when none is given: a probe render
along the boresight (fisheye 170 deg, a few hundred pixels) finds the bright objects (the planet, and moons next to it) and `fov` is twice the
largest angle of any of them from the optical axis, plus 4%; without a probe result the planet's apparent diameter from the metadata is used."""
import math
import numpy as np
import cv2

from ._log import stderr_log

R_EQ, R_POL = 71492.0, 66854.0           # Jupiter equatorial / polar radius at the 1-bar level, km (IAU)
R_FIT = 0.5 * (R_EQ + R_POL)             # radius used for the limb circle (the oblate limb is within ~3% of this)


def local_radius(lat_deg):
    """Radius of the 1-bar ellipsoid at (planetocentric-ish) latitude, km."""
    la = math.radians(lat_deg)
    return R_EQ * R_POL / math.hypot(R_POL * math.cos(la), R_EQ * math.sin(la))


MOON_RADII_KM = {"IO": 1821.6, "EUROPA": 1560.8, "GANYMEDE": 2631.2, "CALLISTO": 2410.3}      # mean radii, km


def body_radius(raw):
    """Equatorial radius (km) of the imaged body from TARGET_NAME: Jupiter (also when the name is missing) or a Galilean moon;
    None for any other target, whose disc size is then taken from the image alone."""
    name = str(raw.get("TARGET_NAME", "") or "").strip().upper()
    if name in ("", "JUPITER", "JUPITER*"):
        return R_EQ
    return MOON_RADII_KM.get(name)


def distance_from_metadata(raw):
    """Distance spacecraft -> centre of the body, km, or None if the metadata has no altitude or the target is not known."""
    from .metadata import _num
    radius = body_radius(raw)
    if radius is None:
        return None
    try:
        alt = _num(raw["SPACECRAFT_ALTITUDE"])
    except (KeyError, ValueError, TypeError):
        return None
    if radius != R_EQ:                                       # a moon: altitude above its (spherical) surface
        return alt + radius
    try:
        lat = _num(raw["SUB_SPACECRAFT_LATITUDE"])
    except (KeyError, ValueError, TypeError):
        lat = 0.0
    return alt + local_radius(lat)


def disc_fov_deg(dist_km, margin=1.04, max_fov=170.0, radius=R_EQ):
    """Full angle that holds the whole body (equatorial radius, so also the oblate limb of Jupiter)."""
    return min(max_fov, math.degrees(2.0 * math.asin(min(1.0, radius / dist_km))) * margin)


def object_mask(lin, cov, kernel=3):
    """(mask of the bright object, validity mask) of a render; mask is None if there is almost no data.
    The object is what is brighter than 2% of the peak. When the sky of the imaged footprint is itself brighter than that
    (sky glow and scattered light, typical next to a small, dim moon: more than about 1%), the threshold moves to the log-midpoint between the sky
    level and the peak, so that the object is the body and not the whole footprint of the camera. With a black sky, as around
    Jupiter (about 0.5%), nothing changes."""
    ok = (cov.min(axis=0) if cov.ndim == 3 else cov) > 0
    if ok.sum() < 50:
        return None, ok
    M = lin.max(axis=0).astype(np.float32)
    Ms = cv2.GaussianBlur(M, (0, 0), 1.5)                          # smoothed copy: used only to estimate the peak and the sky level
    peak = max(float(np.percentile(M[ok], 99.5)), float(np.percentile(Ms[ok], 99.95))) + 1e-12      # the second term sees a small body
    thr = 0.02 * peak
    sky = float(np.percentile(Ms[ok], 20))                         # the dimmest fifth of the footprint is sky, not planet
    if 0.008 * peak < sky < 0.12 * peak:                           # Jupiter's own sky is ~0.5%; a moon's is several %
        thr = min(0.2 * peak, max(thr, math.sqrt(sky * peak)))
    obj = cv2.morphologyEx(((M > thr) & ok).astype(np.uint8), cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8)) > 0
    return obj, ok


def auto_frame(strips, ets, pointing, r_out, cfg, render, lens_cls, log, md_raw, step=3):
    """Field of view (deg) that holds everything bright in view around the optical axis, and the framing info. The view direction is not changed."""
    from dataclasses import replace
    info = {}
    dist = distance_from_metadata(md_raw)
    radius = body_radius(md_raw)
    fov_disc = None
    if dist is not None:
        fov_disc = disc_fov_deg(dist, radius=radius)
        info["distance_km"] = dist
        info["disc_fov_deg"] = fov_disc
    shifts0 = {"blue": (0.0, 0.0), "green": (0.0, 0.0), "red": (0.0, 0.0)}
    kw = {"step": max(step, 2)} if cfg.render == "splat" else {}
    small = radius != R_EQ or (fov_disc is not None and fov_disc < 20.0)         # a moon or a distant planet: look finer
    P, probe_fov = (640 if small else 320), 170.0
    lens_p = lens_cls(P, P, probe_fov)
    lin, cv = render(strips, ets, pointing, r_out, lens_p, replace(cfg, width=P, height=P, fov=probe_fov), P, P, lambda *a, **k: None,
                     shifts0, **kw)
    obj, _ = object_mask(lin, cv, 3)
    fov = None
    if obj is not None and obj.sum() >= 30:
        ys, xs = np.nonzero(obj)
        dirs, ok = lens_p.inverse(xs.astype(np.float64), ys.astype(np.float64))
        dirs = dirs[ok]
        if len(dirs) >= 30:
            ang = float(np.arccos(np.clip(dirs[:, 0], -1, 1)).max())              # largest angle from the optical axis (+x)
            px_deg = probe_fov / P
            fov = min(170.0, math.degrees(2.0 * ang) * 1.04 + 2.0 * px_deg)
            info["object_extent_deg"] = math.degrees(2.0 * ang)
    if fov is None:
        fov = fov_disc if fov_disc is not None else 120.0
        log("framing: no bright object found in the probe -> " + (f"fov from the planet's apparent size ({fov:.1f} deg)" if fov_disc else "fov 120"))
    info["fov_deg"] = fov
    log(f"framing: fov {fov:.1f} deg" + (f" (planet disc {fov_disc / 1.04:.1f} deg)" if fov_disc else ""))
    return fov, info


def channel_masks(weights, weight_min=0.3):
    """(3,H,W) bool: where each channel on its own has real data (accumulated weight above `weight_min` x its normal weight)."""
    w = np.asarray(weights, np.float32)
    out = np.zeros(w.shape, bool)
    for c in range(3):
        pos = w[c][w[c] > 0]
        out[c] = w[c] > weight_min * (float(np.median(pos)) if pos.size else 1.0)
    return out


def all_channel_mask(weights, weight_min=0.3, trim_px=1):
    """All-channel mask: a pixel is kept only where ALL THREE channels have real data (accumulated weight above
    `weight_min` x that channel's normal weight). Pixels where one channel is missing/weak (swath edge, limb, framelet ends) show a coloured
    fringe or dashes when shown; here they are set to black. `trim_px` additionally erodes the kept area to hide the one-pixel
    colour rim of the partially covered edge. Returns (bool mask, number of pixels blanked among those with any data)."""
    w = np.asarray(weights, np.float32)
    ok = channel_masks(w, weight_min).all(axis=0)
    anyd = (w > 0).any(axis=0)
    if trim_px > 0:
        ok = cv2.erode(ok.astype(np.uint8), np.ones((2 * trim_px + 1, 2 * trim_px + 1), np.uint8)) > 0
    return ok, int((anyd & ~ok).sum())


EDGE_HOLE_BAND = 14     # holes in the data this close to the edge (px) make the edge retreat past them
EDGE_HOLE_MAX_AREA = 200       # an uncovered patch larger than this is not a lone hole
EDGE_HOLE_REACH = 14    # ... over this distance along the edge


def tidy_outline(cov, keep_all=False):
    """Clean a coverage mask without rounding it: cut back a speckled rim, retreat past lone holes next to the edge, drop loose islands.
    Corners stay sharp (the outline is where the data of the images end). `keep_all` keeps every island that is more than a speck.
    Used for a single map and for a mosaic."""
    cov = cov.astype(bool)
    dens = cv2.GaussianBlur(cov.astype(np.float32), (0, 0), 1.2)      # a speckled rim is cut back instead of kept with holes
    cov = cov & (dens > 0.75)
    for _ in range(6):                                                # a lone hole is dense enough to survive: retreat the edge past it
        n, lab, st, _c = cv2.connectedComponentsWithStats((~cov).astype(np.uint8), connectivity=4)
        small = np.isin(lab, np.flatnonzero(st[:, cv2.CC_STAT_AREA] <= EDGE_HOLE_MAX_AREA)) & ~cov     # real holes, not the outside
        if not small.any():
            break
        outside = cv2.distanceTransform((cov | small).astype(np.uint8), cv2.DIST_L2, 3)      # distance to the background
        holes = small & (outside < EDGE_HOLE_BAND)
        if not holes.any():
            break
        reach = cv2.dilate(np.where(holes, outside + 2.0, 0.0).astype(np.float32), np.ones((2 * EDGE_HOLE_REACH + 1,) * 2, np.uint8))
        cov = cov & ~(outside <= reach)
    n, lab, st, _c = cv2.connectedComponentsWithStats(cv2.dilate(cov.astype(np.uint8), np.ones((5, 5), np.uint8)), connectivity=8)
    if n < 2:
        return cov
    floor = 100 if keep_all else 0.05 * st[1:, cv2.CC_STAT_AREA].max()
    return cov & np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= floor])


def subtract_sky(linear, weights=None, log=None):
    """Take the sky level out of every colour channel. The dark / bias residual of a channel is not zero (a few percent of the planet's
    brightness in blue after the strong blue weighting), so the black sky of a small body shows as a coloured haze that fills the whole swath
    and confuses the limb, moon and flow stages. The level is the median of the data pixels that are far from anything bright; it is only
    taken out when such a flat sky exists (a frame filled by the planet has none). Returns (linear, offsets (3,), info)."""
    C, H, W = linear.shape
    valid = [(np.asarray(weights[c]) > 0) if weights is not None else (linear[c] > 0) for c in range(C)]
    anyv = valid[0] | valid[1] | valid[2]
    off = np.zeros(C, np.float64)
    info = dict(applied=False, offsets=(0.0, 0.0, 0.0), note="")
    if not anyv.any():
        return linear, off, info
    M = linear.max(axis=0)
    p = float(np.percentile(M[anyv], 99.5)) + 1e-12
    bright = (M > 0.30 * p).astype(np.uint8)
    if not bright.any():
        info["note"] = "no bright object"
        if log:
            log("sky: nothing to take out (no bright object)")
        return linear, off, info
    far = cv2.distanceTransform(1 - bright, cv2.DIST_L2, 5) >= max(20.0, 0.015 * max(H, W))
    for c in range(C):
        cand = valid[c] & far
        if cand.sum() < max(2000, 0.02 * valid[c].sum()):
            continue
        v = linear[c][cand].astype(np.float64)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        if med <= 0.002 * p:
            continue                                            # already black
        if mad > 1.0 * med + 0.002 * p:
            med = float(np.percentile(v, 25))                   # not flat (texture, a dark side of the planet): the lower quartile is the safer level
        off[c] = min(med, 0.25 * p)
    if not off.any():
        info["note"] = "sky already black or no flat sky found"
        if log:
            log("sky: nothing to take out (" + info["note"] + ")")
        return linear, off, info
    out = linear.copy()
    for c in range(C):
        if off[c] > 0:
            out[c] = np.where(valid[c], np.maximum(linear[c] - off[c], 0.0), 0.0)
    info.update(applied=True, offsets=tuple(float(v / p) for v in off), note="")
    if log:
        log("sky: level taken out of the channels (R, G, B), as a fraction of the brightest 0.5%: "
            + ", ".join(f"{v / p * 100:.2f}%" for v in off))
    return out, off, info


def object_box(linear, margin_frac=0.03, min_margin=16):
    """(y0, y1, x0, x1) of everything that is lit (the planet and the moons) plus a margin; None if nothing is found."""
    M = linear.max(axis=0)
    pos = M[M > 0]
    if pos.size == 0:
        return None
    p = float(np.percentile(pos, 99.5))
    thr = 0.02 * p
    bright = (M > 0.30 * p).astype(np.uint8)
    if bright.any():                                            # a haze that is still there (not taken out) must not make the whole swath an "object"
        far = (cv2.distanceTransform(1 - bright, cv2.DIST_L2, 5) >= max(20.0, 0.015 * max(M.shape))) & (M > 0)
        if far.sum() > 2000:
            thr = max(thr, 1.6 * float(np.median(M[far])))
    mask = cv2.morphologyEx((M > thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    if not mask.any():
        return None
    n, lab, st, _c = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    area = st[:, cv2.CC_STAT_AREA]
    keep = [i for i in range(1, n) if area[i] >= max(200, 0.002 * area[1:].max())                       # noise specks far from the
            or (area[i] >= 12 and np.median(M[lab == i]) > 0.15 * p)]                                   # objects must not widen the box
    if keep:
        mask = np.isin(lab, keep)
    ys, xs = np.nonzero(mask)
    m = max(int(min_margin), int(round(margin_frac * max(ys.max() - ys.min(), xs.max() - xs.min()))))
    H, W = M.shape
    return int(max(0, ys.min() - m)), int(min(H, ys.max() + 1 + m)), int(max(0, xs.min() - m)), int(min(W, xs.max() + 1 + m))


def disc_box(pointing, et, target, r_out, lens, cov, margin_frac=0.25, step=4):
    """(y0, y1, x0, x1) of the whole disc of `target` as far as the images cover it (night side included), with a margin of
    `margin_frac` x its size; None if the geometry is not available."""
    from .bodygrid import view_geometry
    from .geometry import SWAP_YZ
    try:
        geom = view_geometry(pointing, et, target)
    except Exception as e:                                        # e.g. no ephemeris for this body: keep the box of the lit pixels
        stderr_log(f"view: no disc geometry for {target} ({e}); framed on the lit pixels")
        return None
    o, radii, rbf = geom["o_bf"], geom["radii"], geom["rbf"]
    H, W = cov.shape
    Y, X = np.meshgrid(np.arange(0, H, step), np.arange(0, W, step), indexing="ij")
    d, ok = lens.inverse(X.ravel().astype(float), Y.ravel().astype(float))
    db = d @ (SWAP_YZ @ r_out) @ rbf
    cdir = -o / np.linalg.norm(o)
    radius = np.arcsin(min(1.0, float(radii.mean()) / np.linalg.norm(o)))
    disc = (ok & (db @ cdir > np.cos(radius))).reshape(Y.shape) & cov[::step, ::step]
    ys, xs = np.nonzero(disc)
    if len(ys) < 20:
        return None
    y0, y1, x0, x1 = ys.min() * step, ys.max() * step + 1, xs.min() * step, xs.max() * step + 1
    m = int(round(margin_frac * max(y1 - y0, x1 - x0)))
    return int(max(0, y0 - m)), int(min(H, y1 + m)), int(max(0, x0 - m)), int(min(W, x1 + m))
