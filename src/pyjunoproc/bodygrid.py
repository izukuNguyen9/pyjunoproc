"""Longitude / latitude grid drawn on the body in a fisheye view (`-g` with `-l fisheye`, and for `mosaic -l fisheye`), in the style of
the published JunoCam pictures of the moons: thin light lines that follow the surface of the body, small labels written on them.

Every pixel of the view is a ray; the ray is intersected with the ellipsoid of the target (spacecraft position and body orientation at the
time of the strip that saw that pixel), the hit gives west longitude (System III for Jupiter, west-positive for the moons too, 0..360) and planetographic
latitude, and a pixel is on a line where its neighbour lies in another step of longitude or latitude. Lines are anti-aliased by drawing at
twice the resolution (small images). Where the lines of one kind would be closer than a few pixels (near a pole) they are left out."""
import math

import cv2
import numpy as np

from ._log import stderr_log
from .geometry import FRAMELETS, SWAP_YZ, ray_ellipsoid
from .grid import _text

STEPS = (1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 90.0)     # no 20 or 45: the published pictures of the moons use 30 degrees
MIN_SPACING_PX = 14.0       # neighbouring lines closer than this (final pixels) are not drawn
POLE_SPACING_PX = 3.0        # meridians run on towards a pole (as in the published pictures) until they would be this close to each other
LINE_ALPHA = 0.6
LABEL_COS = 0.28            # labels sit where the surface is seen under about this cosine of the emission angle (near the limb)
CHUNK_PX = 3_000_000


TRACK_STEP = 12             # lens pixels between the nodes of the "which strip saw this pixel" map


def scan_track(pointing, ets, target, r_out, lens):
    """The spacecraft moves by hundreds of km between the first and the last strip of an image, so each part of the view was seen from
    its own place. Returns the position and body orientation at every strip time and a coarse map, over the lens frame, of the strip index
    (fractional) that saw each pixel."""
    vc, rbf, _radii = pointing.geometry(list(ets), target)
    vc, rbf = np.asarray(vc, float), np.asarray(rbf, float)
    o = -np.einsum("ti,tij->tj", vc, rbf)                       # rbf[t].T @ (-vc[t])
    gy = np.arange(0, lens.h + TRACK_STEP, TRACK_STEP, dtype=float)
    gx = np.arange(0, lens.w + TRACK_STEP, TRACK_STEP, dtype=float)
    Y, X = np.meshgrid(gy, gx, indexing="ij")
    d, ok = lens.inverse(X.ravel(), Y.ravel())
    dj = d @ (SWAP_YZ @ r_out)
    green = FRAMELETS["green"]
    total = np.zeros(len(dj)); weight = np.zeros(len(dj))
    for i, et in enumerate(ets):
        v = dj @ np.asarray(pointing(et))                       # J2000 -> camera
        front = ok & (v[:, 2] > 0.2 * np.linalg.norm(v, axis=1))
        x, y = green.vector_to_xy(v[front])
        with np.errstate(invalid="ignore"):
            inside = (x >= 0) & (x <= 1647) & (y >= -2) & (y <= 129)
        k = np.nonzero(front)[0][inside]
        w = 1.0 - np.abs(y[inside] - 63.5) / 80.0
        total[k] += w * i; weight[k] += w
    seen = (weight > 0).reshape(Y.shape)
    if not seen.any():
        return None
    index = np.where(seen, (total / np.maximum(weight, 1e-12)).reshape(Y.shape), 0.0).astype(np.float32)
    _, near = cv2.distanceTransformWithLabels((~seen).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(near.max() + 1, np.float32); lut[near[seen]] = index[seen]
    index = cv2.GaussianBlur(np.where(seen, index, lut[near]).astype(np.float32), (0, 0), 1.0)
    return dict(index=index, o=o, rbf=rbf)


def _at_pixels(track, X, Y):
    """Spacecraft position (N,3, body-fixed) and body orientation (N,3,3) for the lens pixels X, Y."""
    a = track["index"]
    gx = np.clip(X / TRACK_STEP, 0, a.shape[1] - 1.001); gy = np.clip(Y / TRACK_STEP, 0, a.shape[0] - 1.001)
    x0, y0 = gx.astype(int), gy.astype(int); fx, fy = gx - x0, gy - y0
    idx = (a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx) * (1 - fy) + (a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx) * fy
    n = len(track["o"])
    idx = np.clip(idx, 0, n - 1)
    lo = np.minimum(idx.astype(int), max(n - 2, 0)); hi = np.minimum(lo + 1, n - 1)
    f = (idx - lo)[:, None]
    return (track["o"][lo] * (1 - f) + track["o"][hi] * f,
            track["rbf"][lo] * (1 - f[..., None]) + track["rbf"][hi] * f[..., None])


def view_geometry(pointing, et, target):
    """Spacecraft position in the body-fixed frame, body-fixed->J2000 rotation and radii of `target` at time et."""
    vc, rbf, radii = pointing.geometry([et], target)
    vc, rbf = np.asarray(vc[0], float), np.asarray(rbf[0], float)
    return dict(o_bf=rbf.T @ (-vc), rbf=rbf, radii=np.asarray(radii, float))


def _lonlat(P, radii):
    a, c = radii[0], radii[2]
    west = (-np.degrees(np.arctan2(P[:, 1], P[:, 0]))) % 360.0
    lat = np.degrees(np.arctan2((a * a) / (c * c) * P[:, 2], np.hypot(P[:, 0], P[:, 1])))
    return west, lat


def _wrap180(d):
    return (d + 180.0) % 360.0 - 180.0


def _fields(lens, r_out, geom, W, H, ss, to_view, bbox=None):
    """west longitude, latitude, cosine of the emission angle and hit mask of the (H*ss, W*ss) sub-pixels of the final image
    (restricted to bbox = (y0, y1, x0, x1) in final pixels). to_view = (x0, y0, sx, sy) maps final pixels to pixels of the lens frame."""
    vx0, vy0, sx, sy = to_view
    o, radii, rbf = geom["o_bf"], geom["radii"], geom["rbf"]
    m = SWAP_YZ @ r_out                                         # out = m @ v_J2000 (lens axes); the inverse for row vectors is out @ m
    cdir = -o / np.linalg.norm(o)
    cos_lim = math.cos(min(math.pi / 2, math.asin(min(1.0, float(radii.max()) / np.linalg.norm(o))) * 1.08 + 0.01))
    y0, y1, x0, x1 = bbox if bbox is not None else (0, H, 0, W)
    xs = (np.arange(x0 * ss, x1 * ss) + 0.5) / ss - 0.5
    ys = (np.arange(y0 * ss, y1 * ss) + 0.5) / ss - 0.5
    nh, nw = len(ys), len(xs)
    west = np.full((nh, nw), np.nan, np.float32)
    lat = np.full((nh, nw), np.nan, np.float32)
    cose = np.zeros((nh, nw), np.float32)
    hit_all = np.zeros((nh, nw), bool)
    rows = max(1, CHUNK_PX // max(nw, 1))
    a2, c2 = radii[0] ** 2, radii[2] ** 2
    for r in range(0, nh, rows):
        Y, X = np.meshgrid(vy0 + (ys[r:r + rows] + 0.5) / sy - 0.5, vx0 + (xs + 0.5) / sx - 0.5, indexing="ij")
        d, ok = lens.inverse(X.ravel(), Y.ravel())
        dj = d @ m
        if geom.get("track") is None:
            os_ = np.broadcast_to(o, dj.shape)
            db = dj @ rbf
        else:
            os_, rbfs = _at_pixels(geom["track"], X.ravel(), Y.ravel())
            db = np.einsum("ni,nij->nj", dj, rbfs)
        cand = ok & (db @ cdir > cos_lim)
        if not cand.any():
            continue
        P, hit = ray_ellipsoid(os_[cand], db[cand], radii)
        idx = np.nonzero(cand)[0][hit]
        if len(idx) == 0:
            continue
        P = P[hit]
        w, la = _lonlat(P, radii)
        n = np.stack([P[:, 0] / a2, P[:, 1] / a2, P[:, 2] / c2], axis=1)
        v = os_[cand][hit] - P
        ce = np.einsum("ij,ij->i", n, v) / np.maximum(np.linalg.norm(n, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
        sl = slice(r, r + len(ys[r:r + rows]))                 # these row slices are contiguous: the reshaped views write into the arrays
        sub_w, sub_l, sub_c, sub_h = (a_[sl].reshape(-1) for a_ in (west, lat, cose, hit_all))
        sub_w[idx], sub_l[idx], sub_c[idx], sub_h[idx] = w, la, ce, True
    return west, lat, cose, hit_all


def _crossings(k, hit, g, step, ss):
    """Pixels that lie next to a change of `k` (the step index of longitude or latitude), drawn where `hit` allows it. Returns (mask, value of the line)."""
    mask = np.zeros(k.shape, bool); val = np.full(k.shape, np.nan, np.float32)
    K = int(round(360.0 / step))
    for axis in (0, 1):
        a = [slice(None), slice(None)]; b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        ch = (k[a] != k[b]) & hit[a] & hit[b] & (g[a] * ss > 0)
        lv = np.where(np.abs(k[a] - k[b]) > K / 2, 0.0, np.maximum(k[a], k[b]) * step)
        mask[a] |= ch
        val[a] = np.where(ch, lv, val[a])
    return mask, val


def add_body_grid(img, lens, r_out, geom, to_view=(0.0, 0.0, 1.0, 1.0), log=stderr_log, valid=None):
    """img: (H, W, 3) uint16 view of the body; lens: the output lens of the frame it was rendered in; r_out: its view rotation;
    geom: view_geometry(); to_view: (x0, y0, sx, sy), pixel of the image = (pixel of the lens frame - (x0, y0)) * (sx, sy).
    valid: optional (H, W) mask of the pixels that hold image data; lines and labels are kept to it (a little widened), so nothing is
    drawn in the empty sky where the fitted body outline is a pixel or two larger than the picture.
    Returns a copy of img with the grid and the labels."""
    H, W = img.shape[:2]
    long_px = max(H, W)
    ss = 2 if long_px <= 2600 else 1
    # a coarse pass finds where the body is and how much of it is in view
    cs = 8
    cw = int(math.ceil(W / cs)); ch = int(math.ceil(H / cs))
    w_, l_, _, h_ = _fields(lens, r_out, geom, cw, ch, 1, (to_view[0], to_view[1], to_view[2] / cs, to_view[3] / cs))   # a coarse pass
    if not h_.any():
        log("grid: the body is not in the view: no grid drawn")
        return img
    ysn, xsn = np.nonzero(h_)
    pad = 2 * cs
    bbox = (max(0, int(ysn.min() * cs - pad)), min(H, int(ysn.max() * cs + cs + pad)),
            max(0, int(xsn.min() * cs - pad)), min(W, int(xsn.max() * cs + cs + pad)))
    lat_span = float(np.nanmax(l_[h_]) - np.nanmin(l_[h_]))
    ww = w_[h_]
    cm = math.atan2(np.sin(np.radians(ww)).mean(), np.cos(np.radians(ww)).mean())
    d = _wrap180(ww - math.degrees(cm))
    west_span = float(d.max() - d.min())
    span = max(lat_span, min(west_span, 2.0 * lat_span))     # near a pole every longitude is in view: the latitude range sets the density
    step = next((v for v in STEPS if span / v <= 9), STEPS[-1])

    west, lat, cose, hit = _fields(lens, r_out, geom, W, H, ss, to_view, bbox)
    hit = hit & (cose > 0.12)                               # lines stop short of the limb: seen edge-on they curl into it and break into dots
    y0, y1, x0, x1 = bbox
    gw = np.zeros(west.shape, np.float32); gl = np.zeros(west.shape, np.float32)
    dwx = np.abs(_wrap180(west[:, 1:] - west[:, :-1])); dwy = np.abs(_wrap180(west[1:] - west[:-1]))
    dlx = np.abs(lat[:, 1:] - lat[:, :-1]); dly = np.abs(lat[1:] - lat[:-1])
    gw[:, :-1] = np.nan_to_num(dwx); gw[:-1] = np.maximum(gw[:-1], np.nan_to_num(dwy))
    gl[:, :-1] = np.nan_to_num(dlx); gl[:-1] = np.maximum(gl[:-1], np.nan_to_num(dly))
    kw = np.floor(np.nan_to_num(west) / step).astype(np.int32)
    kl = np.floor((np.nan_to_num(lat) + 90.0) / step).astype(np.int32)
    # Meridians run together towards a pole. They are ended on one clean circle of latitude, where neighbouring ones are still POLE_SPACING_PX apart
    # (the spacing of the meridians is step * px-per-degree * cos(latitude)), instead of fading out raggedly where the local gradient crosses a limit.
    gl_ok = gl[hit & (gl > 0)]
    ppd = ss / float(np.median(gl_ok)) / ss if gl_ok.size else 0.0         # pixels per degree of latitude (final pixels) over the visible body
    cap = 89.5
    if ppd > 0 and step * ppd > POLE_SPACING_PX:
        cap = float(np.degrees(np.arccos(min(1.0, POLE_SPACING_PX / (step * ppd)))))
    cap = float(np.clip(cap, 30.0, 89.5))
    hit_w = hit & (np.abs(lat) <= cap)
    mw, vw = _crossings(kw, hit_w, gw, step, ss)
    ml, vl_ = _crossings(kl, hit, gl, step, ss)
    vl = np.where(ml, vl_ - 90.0, np.nan)                    # the latitude of a line: k * step - 90 (k counts from -90)
    lw = max(1, int(round(long_px / 1800.0)))
    lines = (mw | ml).astype(np.uint8)
    if lw * ss > 1:
        lines = cv2.dilate(lines, np.ones((lw * ss, lw * ss), np.uint8))
    lines = lines.astype(np.float32)
    if ss > 1:
        lines = lines.reshape(lines.shape[0] // ss, ss, lines.shape[1] // ss, ss).mean(axis=(1, 3))
    alpha = np.zeros((H, W), np.float32)
    alpha[y0:y1, x0:x1] = LINE_ALPHA * np.clip(lines, 0.0, 1.0)
    if valid is not None:
        k = max(3, 2 * int(round(long_px / 400.0)) + 1)
        near = cv2.dilate(np.asarray(valid).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        alpha *= near

    # labels on the lines
    em = max(10, int(round(long_px / 190.0)))
    scale = em / 21.0
    text = np.zeros((H, W, 3), np.uint16)
    placed = []
    items = []
    for kind, mask, val in (("w", mw, vw), ("l", ml, vl)):
        ys_, xs_ = np.nonzero(mask)
        if len(ys_) == 0:
            continue
        v = val[ys_, xs_]
        for value in np.unique(v[np.isfinite(v)]):
            sel = np.nonzero(v == value)[0]
            if len(sel) < 12 * ss:
                continue
            c = cose[ys_[sel], xs_[sel]]
            fx = (xs_[sel] / ss + x0); fy = (ys_[sel] / ss + y0)
            inside = (fx > 3 * em) & (fx < W - 5 * em) & (fy > 3 * em) & (fy < H - 3 * em) & (c > 0.10)
            if valid is not None:
                inside &= near[np.clip(fy.astype(int), 0, H - 1), np.clip(fx.astype(int), 0, W - 1)]
            if not inside.any():
                continue
            sel2 = np.nonzero(inside)[0]
            j = sel2[np.argmin(np.abs(c[sel2] - LABEL_COS))]
            items.append((kind, float(value), float(fx[j]), float(fy[j]), float(c[j])))
    items.sort(key=lambda t: abs(t[4] - LABEL_COS))
    for kind, value, fx, fy, _c in items:
        if any(abs(fx - px) < 4.0 * em and abs(fy - py) < 1.6 * em for px, py in placed):
            continue
        s = ("0" if value == 0 else f"{value % 360.0:g}") + "\u00b0" if kind == "w" else ("0\u00b0" if value == 0 else f"{value:+g}\u00b0")
        _text(text, s, int(fx) + 4, int(fy) - 4, scale, lw, "left")
        placed.append((fx, fy))
    tm = text[..., 0].astype(np.float32) / 65535.0
    tm[tm < 0.05] = 0.0
    halo = cv2.dilate(tm, np.ones((3, 3), np.uint8)) * (1.0 - tm)       # a dark rim keeps the labels readable on bright cloud
    base = img.astype(np.float32) * (1.0 - 0.75 * halo)[..., None]
    a = np.maximum(alpha, tm)[..., None]
    out = base * (1.0 - a) + 65535.0 * a
    log(f"grid: lines every {step:g} deg on the body, {len(placed)} labels (west longitude, planetographic latitude)")
    return np.clip(out + 0.5, 0, 65535).astype(np.uint16)
