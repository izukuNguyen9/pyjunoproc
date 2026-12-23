"""Channel registration for colour fringes (moons, planet limb, stars).

Measured on the projected, unweighted-by-geometry channel images: for every bright object the shift of R and B
relative to G is found by phase correlation of band-passed crops (edges, not brightness, drive the result, so the
different colour of the object does not bias it). The per-object shifts are combined (weight = area x correlation
response) and fed back into the projection as sub-pixel coordinate offsets, so nothing is resampled afterwards.
Safeguards: weak correlations are ignored and implausibly large shifts are refused (PDS: start-time jitter is
~20 ms = ~6 framelet pixels), in which case nothing is applied and the reason is returned."""
import numpy as np
import cv2
from scipy import ndimage as ndi


def find_objects(linear, coverage, min_area=12, margin=10, rel_thr=0.12):
    """Bright blobs in the luminance of the projected image -> list of (y0, y1, x0, x1, area), largest first."""
    lum = linear.mean(axis=0)
    valid = coverage & (lum > 0)
    if not valid.any():
        return []
    thr = rel_thr * np.percentile(lum[valid], 99.9)
    lab, n = ndi.label(valid & (lum > thr))
    objs = []
    h, w = lum.shape
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        area = int((lab[sl] == i).sum())
        if area < min_area:
            continue
        y0, y1 = max(sl[0].start - margin, 0), min(sl[0].stop + margin, h)
        x0, x1 = max(sl[1].start - margin, 0), min(sl[1].stop + margin, w)
        objs.append((y0, y1, x0, x1, area))
    return sorted(objs, key=lambda o: -o[4])


def _bandpass(a):
    s_hi = max(1.0, min(6.0, min(a.shape) / 8.0))
    a = a.astype(np.float32)
    return ndi.gaussian_filter(a, 0.8) - ndi.gaussian_filter(a, s_hi)


def measure_object(linear, box):
    """Shift (dx, dy, response) of R and B relative to G inside one box, in output pixels."""
    y0, y1, x0, x1, _ = box
    r, g, b = (linear[c][y0:y1, x0:x1] for c in range(3))
    win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
    out = {}
    for name, ch in (("R", r), ("B", b)):
        (dx, dy), resp = cv2.phaseCorrelate(_bandpass(g), _bandpass(ch), win)
        out[name] = (float(dx), float(dy), float(resp))
    return out


def measure_all(linear, coverage, **kw):
    return [dict(box=o, shifts=measure_object(linear, o)) for o in find_objects(linear, coverage, **kw)]


def combine(measurements, min_response=0.15, max_shift=8.0):
    """Weighted mean shift per channel over reliable objects. Returns (shifts, info); shifts is None if refused."""
    info = {"objects": len(measurements), "used": 0, "refused": ""}
    acc = {"R": np.zeros(2), "B": np.zeros(2)}
    wsum = 0.0
    for m in measurements:
        area = m["box"][4]
        ok = all(m["shifts"][c][2] >= min_response for c in "RB")
        if not ok:
            continue
        w = area * min(m["shifts"]["R"][2], m["shifts"]["B"][2])
        for c in "RB":
            acc[c] += w * np.array(m["shifts"][c][:2])
        wsum += w
        info["used"] += 1
    if wsum == 0:
        info["refused"] = "no object with a reliable correlation"
        return None, info
    shifts = {c: tuple(acc[c] / wsum) for c in "RB"}
    if max(abs(v) for c in "RB" for v in shifts[c]) > max_shift:
        info["refused"] = f"shift larger than {max_shift} px: {shifts}"
        return None, info
    return shifts, info
