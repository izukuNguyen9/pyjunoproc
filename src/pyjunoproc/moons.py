"""Moons (and any other compact object that is NOT part of the planet) need their own channel registration.

The channel shifts found by align.py are measured on the planet, which dominates. They contain the planet's
parallax (the spacecraft moves tens of km/s, so the near planet shifts between the B, G and R exposures, a far
moon does not) and so they are wrong for a moon: applying them gives colour-fringed moons. Here every compact
object that is separate from the planet is measured on its own, in a render WITHOUT the planet-derived channel
shifts, and pasted over the planet-aligned image with its own sub-pixel per-channel correction.

Measurement: intensity-weighted centroid of the background-subtracted object in each channel (robust for small
objects where phase correlation has no structure to use); R and B are moved onto G."""
from ._log import stderr_log
import numpy as np
import cv2
from scipy import ndimage as ndi


MAX_MOONS = 24
BODY_GAP_PX = 20           # a large second body must be at least this far from the largest one
SMALL_AREA = 200           # px: below this an object must also be detached and clearly bright, or it is noise / a terminator crumb
SMALL_MIN_LEVEL = 0.12     # ... its median brightness, as a fraction of the brightest 0.1% of the image
REFINE_MIN_AREA = 2500     # px: from this size a body has enough surface for a local (optical flow) registration after the shift


def surface_shift(patch, obj, max_shift=12.0):
    """Offsets of R and B to G of a resolved body from its surface detail (translation ECC on gradient images, inside `obj`).
    Unlike the brightness centroid this is not fooled by a sensor edge or by colours that differ across the body.
    Returns ({"R": (dx, dy), "B": (dx, dy)}, mean correlation), or (None, 0.0) when it cannot be measured."""
    keep = obj.astype(np.uint8)
    if int(keep.sum()) < REFINE_MIN_AREA // 2:
        return None, 0.0
    def grad(a):
        f = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.2)
        g = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
        return g / (float(g[keep > 0].mean()) + 1e-9)
    ref, shifts, score = grad(patch[1]), {}, []
    for c, key in ((0, "R"), (2, "B")):
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cc, warp = cv2.findTransformECC(ref, grad(patch[c]), warp, cv2.MOTION_TRANSLATION,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), keep, 3)
        except cv2.error:
            return None, 0.0
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        if not (np.isfinite(cc) and cc > 0.6 and max(abs(dx), abs(dy)) <= max_shift):
            return None, 0.0
        shifts[key] = (dx, dy)
        score.append(float(cc))
    return shifts, float(np.mean(score))


def body_surface(sky_lin, weights, lab, moon, pad=16):
    """surface_shift of one large body in a separate render, on the pixels that carry all three channels."""
    sl = moon["slice"]
    y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, lab.shape[0])
    x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, lab.shape[1])
    obj = lab[y0:y1, x0:x1] == moon["label"]
    if weights is not None:
        obj &= complete_mask(weights, {"R": (0.0, 0.0), "B": (0.0, 0.0)}, (y0, y1, x0, x1))
    return surface_shift(sky_lin[:, y0:y1, x0:x1], obj)


def refine_shift(patch, obj, max_step=1.5):
    """Correct what is left of the offset of R and B after the centroid shift from the surface detail: the centroid is biased when the
    colours differ across the body. A step is taken only if it raises the correlation of the detail with G's. In place; returns the steps."""
    keep = ndi.binary_erosion(obj, iterations=2).astype(np.uint8)          # inside the outline: the edge is already what the centroid saw
    if int(keep.sum()) < 150:
        return {}
    def grad(a):
        f = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
        g = cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))
        return g / (float(g[keep > 0].mean()) + 1e-9)
    ref, steps = grad(patch[1]), {}
    for c, key in ((0, "R"), (2, "B")):
        cur = grad(patch[c])
        warp = np.eye(2, 3, dtype=np.float32)
        try:
            cv2.findTransformECC(ref, cur, warp, cv2.MOTION_TRANSLATION, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-5), keep, 1)
        except cv2.error:
            continue
        dx, dy = float(warp[0, 2]), float(warp[1, 2])
        if not 0.1 < np.hypot(dx, dy) <= max_step:
            continue
        moved = cv2.warpAffine(patch[c].astype(np.float32), warp, patch[c].shape[::-1],
                               flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        inside = keep > 0
        if np.corrcoef(ref[inside], grad(moved)[inside])[0, 1] > np.corrcoef(ref[inside], cur[inside])[0, 1] + 0.01:
            patch[c] = moved
            steps[key] = (round(dx, 3), round(dy, 3))
    return steps


def refine_body(patch, obj, log):
    """Local registration of R and B onto G inside one body: `patch` (3,h,w) already shifted as a whole, `obj` its mask.
    Uses the same dense flow as for the planet, with its independent check; returns (patch, applied)."""
    from .kflow import kflow_align
    keep = ndi.binary_dilation(obj, iterations=6)
    try:
        out, info = kflow_align((patch * keep[None]).astype(np.float32), log, half=False, min_full=REFINE_MIN_AREA // 2)
    except RuntimeError:
        return patch, False
    if not info["applied"]:
        return patch, False
    return np.where(keep[None], out, patch), True


def refine_edge(patch, log):
    """The edge of a second body, treated as the planet's is: per-channel registration of the limb, then repair of what colour is
    left in the limb ring. `patch` (3,h,w) must hold this body only. Returns (patch, keep)."""
    from .limb import limb_align, limb_finish
    aligned, _, _info = limb_align(patch.astype(np.float32), None, log, max_px=4.0, reach=14.0)
    done, keep, _fin = limb_finish(aligned.astype(np.float32), None, 0.3, 1, None, True, log)
    return done, keep


def find_moons(linear, coverage, rel_thr=0.05, min_area=6):
    """Bright objects separate from the largest one (moons, or a second body such as Io beside Jupiter, of any size).
    Returns list of dicts {label, area, slice}."""
    lum = linear.mean(axis=0)
    valid = coverage & (lum > 0)
    if not valid.any():
        return [], None
    top = float(np.percentile(lum[valid], 99.9))
    thr = rel_thr * top
    lab, n = ndi.label(valid & (lum > thr))
    if n == 0:
        return [], lab
    areas = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    big = areas.max()
    main = lab == (1 + int(np.argmax(areas)))
    gap = cv2.distanceTransform((~main).astype(np.uint8), cv2.DIST_L2, 3)          # distance to the largest object
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        a = int(areas[i - 1])
        if a < min_area or a == big:
            continue
        if (a > 40000 or a > 0.2 * big) and gap[sl][lab[sl] == i].min() < BODY_GAP_PX:
            continue                         # a large piece right next to the planet is a part of it (a dark belt or a gap split it off)
        if a < SMALL_AREA:
            here = lab[sl] == i
            if gap[sl][here].min() < BODY_GAP_PX or np.median(lum[sl][here]) < SMALL_MIN_LEVEL * top:
                continue
        out.append({"label": i, "area": a, "slice": sl})
    return out, lab


def _centroid(ch, mask, bg):
    w = np.clip(ch - bg, 0, None) * mask
    s = w.sum()
    if s <= 0:
        return None, 0.0
    yy, xx = np.mgrid[0:ch.shape[0], 0:ch.shape[1]]
    return ((w * xx).sum() / s, (w * yy).sum() / s), float(s)


def measure_moon(linear, lab, i, sl, pad=10):
    """Shifts (dx, dy) of R and B relative to G for one object (output px), with flux ratios; None if unreliable."""
    h, w = lab.shape
    y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, h)
    x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, w)
    obj = (lab[y0:y1, x0:x1] == i)
    near = ndi.binary_dilation(obj, iterations=3)               # a little halo so the wings count
    other = (lab[y0:y1, x0:x1] > 0) & ~obj                       # never let another object leak into the centroid
    near &= ~other
    ring = ndi.binary_dilation(obj, iterations=6) & ~ndi.binary_dilation(obj, iterations=4) & ~other
    res = {}
    cg = None
    for name, c in (("G", 1), ("R", 0), ("B", 2)):
        ch = linear[c][y0:y1, x0:x1]
        bg = float(np.median(ch[ring])) if ring.any() else 0.0
        cen, flux = _centroid(ch, near, bg)
        res[name] = (cen, flux)
    if any(res[k][0] is None for k in res) or res["G"][1] <= 0:
        return None
    gx, gy = res["G"][0]
    out = {}
    for name in ("R", "B"):
        (cx, cy), fl = res[name]
        if fl < 0.15 * res["G"][1]:                              # channel (almost) empty: not measurable
            return None
        out[name] = (cx - gx, cy - gy)
    out["flux_ratio"] = {"R": res["R"][1] / res["G"][1], "B": res["B"][1] / res["G"][1]}
    out["box"] = (y0, y1, x0, x1)
    return out


def complete_mask(weights, shifts, box, weight_min=0.3):
    """Where all three channels carry real data after R and B have been shifted onto G (a body cut by the sensor edge ends at a
    different place in each channel, which would show as a coloured strip)."""
    y0, y1, x0, x1 = box
    ok = np.ones((y1 - y0, x1 - x0), np.uint8)
    for c, key in ((0, "R"), (1, None), (2, "B")):
        w = weights[c]
        pos = w[w > 0]
        have = (w[y0:y1, x0:x1] > weight_min * (float(np.median(pos)) if pos.size else 1.0)).astype(np.uint8)
        if key:
            dx, dy = shifts[key]
            have = cv2.warpAffine(have, np.float32([[1, 0, -dx], [0, 1, -dy]]), have.shape[::-1], flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_REPLICATE)
        ok &= have
    return cv2.erode(ok, np.ones((5, 5), np.uint8)) > 0


def fix_moons(final_lin, final_cov, sky_lin, sky_cov, max_shift=12.0, log=stderr_log, weights=None, **detect):
    """Paste moons from the render without planet-derived channel shifts (sky_lin), each corrected by its own
    measured R/B-to-G shift, over the planet-aligned image. Returns (linear, coverage, list of per-moon info)."""
    moons, lab = find_moons(sky_lin, sky_cov, **detect)
    if len(moons) > MAX_MOONS:                    # a real scene has a handful of moons; hundreds of 'objects' are fragments of the planet
        log(f"moons: {len(moons)} separate objects found - far more than real moons (the planet is fragmented); moon registration skipped")
        return final_lin, final_cov, []
    if not moons:
        return final_lin, final_cov, []
    lin = final_lin.copy(); cov = final_cov.copy()
    infos = []
    for m in moons:
        meas = measure_moon(sky_lin, lab, m["label"], m["slice"])
        sl = m["slice"]
        rec = {"area": m["area"], "centre_xy": (int((sl[1].start + sl[1].stop) // 2), int((sl[0].start + sl[0].stop) // 2)),
               "applied": False}
        rec["minor"] = m["area"] < SMALL_AREA
        if m["area"] >= REFINE_MIN_AREA:
            shifts, _cc = body_surface(sky_lin, weights, lab, m)
            if shifts is not None:
                if meas is None:
                    meas = {"box": (max(sl[0].start - 10, 0), min(sl[0].stop + 10, lab.shape[0]),
                                    max(sl[1].start - 10, 0), min(sl[1].stop + 10, lab.shape[1]))}
                meas.update(shifts)
        if meas is None:
            rec["note"] = "not measurable (a channel is empty/faint)"; infos.append(rec); continue
        rec["R"], rec["B"] = tuple(round(float(v), 3) for v in meas["R"]), tuple(round(float(v), 3) for v in meas["B"])
        if max(abs(v) for c in ("R", "B") for v in meas[c]) > max_shift:
            rec["note"] = f"shift > {max_shift} px, refused"; infos.append(rec); continue
        y0, y1, x0, x1 = meas["box"]
        obj = (lab[y0:y1, x0:x1] == m["label"])
        alpha = cv2.GaussianBlur(ndi.binary_dilation(obj, iterations=5).astype(np.float32), (0, 0), 2.0)
        alpha = np.clip(alpha * 1.5, 0, 1)
        for c, key in ((0, "R"), (2, "B")):
            dx, dy = meas[key]
            patch = sky_lin[c][y0:y1, x0:x1].astype(np.float32)
            M = np.float32([[1, 0, -dx], [0, 1, -dy]])            # move the channel so that its centroid lands on G's
            patch = cv2.warpAffine(patch, M, (patch.shape[1], patch.shape[0]), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
            lin[c][y0:y1, x0:x1] = (1 - alpha) * lin[c][y0:y1, x0:x1] + alpha * patch
        lin[1][y0:y1, x0:x1] = (1 - alpha) * lin[1][y0:y1, x0:x1] + alpha * sky_lin[1][y0:y1, x0:x1]
        cov[y0:y1, x0:x1] |= (alpha > 0.5) & sky_cov[y0:y1, x0:x1]
        cut = None
        if weights is not None:
            cut = (alpha > 0) & ~complete_mask(weights, meas, meas["box"])
        rec["applied"] = True
        if m["area"] >= REFINE_MIN_AREA:               # one shift cannot follow what differs across a resolved body
            pad = 24
            Y0, Y1 = max(y0 - pad, 0), min(y1 + pad, lab.shape[0]); X0, X1 = max(x0 - pad, 0), min(x1 + pad, lab.shape[1])
            body = lab[Y0:Y1, X0:X1] == m["label"]
            fixed, rec["local"] = refine_body(lin[:, Y0:Y1, X0:X1], body, log)
            if rec["local"]:
                lin[:, Y0:Y1, X0:X1] = fixed
            from .localreg import local_register
            own = ndi.binary_dilation(body, iterations=6)
            tight, linfo = local_register(lin[:, Y0:Y1, X0:X1] * own[None], log)
            if linfo["applied"]:
                lin[:, Y0:Y1, X0:X1] = np.where(own[None], tight, lin[:, Y0:Y1, X0:X1])
            pad = 40
            Y0, Y1 = max(y0 - pad, 0), min(y1 + pad, lab.shape[0]); X0, X1 = max(x0 - pad, 0), min(x1 + pad, lab.shape[1])
            body = lab[Y0:Y1, X0:X1] == m["label"]
            others = ndi.binary_dilation((lab[Y0:Y1, X0:X1] > 0) & ~body, iterations=6) & ~ndi.binary_dilation(body, iterations=6)
            edged, keep = refine_edge(lin[:, Y0:Y1, X0:X1] * ~others[None], log)
            own = ~others
            lin[:, Y0:Y1, X0:X1] = np.where(own[None], edged, lin[:, Y0:Y1, X0:X1])
            cov[Y0:Y1, X0:X1] &= keep | ~own
        else:
            rec["detail_step"] = refine_shift(lin[:, y0:y1, x0:x1], obj)
        if cut is not None and cut.any():                        # after the registration, so that nothing moves data back into the cut
            lin[:, y0:y1, x0:x1][:, cut] = 0.0
            cov[y0:y1, x0:x1][cut] = False
        infos.append(rec)
        log(f"moon at {rec['centre_xy']} (area {rec['area']} px): R-G ({rec['R'][0]:+.2f},{rec['R'][1]:+.2f}) "
            f"B-G ({rec['B'][0]:+.2f},{rec['B'][1]:+.2f}) px corrected on its own")
    return lin, cov, infos
