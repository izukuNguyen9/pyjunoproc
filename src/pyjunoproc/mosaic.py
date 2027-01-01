"""Mosaic of several JunoCam images of one perijove on a single flat longitude/latitude map (or polar stereographic map), or, with the fisheye
lens, in one sky-fixed view that needs no map projection (see `build_mosaic`).

Every image is first processed on its own with the full map pipeline (channel alignment, KFLOW, edge clean-up), but projected onto one shared
grid. The images are then brought to the same brightness from their overlaps, checked for a leftover shift, and blended with weights that favour
data seen close to the local vertical and fade out towards the edge of each image."""
from __future__ import annotations

import numpy as np
import cv2
from dataclasses import dataclass, replace as _replace

from ._log import stderr_log
from .config import Config
from .geometry import ALL_MIN_COS, map_aspect, MAP_MIN_COS_EMISSION, POLAR_LAT, POLAR_LON_REF, POLAR_SHARE, polar_lonlat
from .framing import tidy_outline
from ._blur import extend_valid, enlarge
from .pipeline import process_image, stretch

OVERLAP_MIN_PX = 1500          # smallest overlap used to match brightness
EMISSION_ROWS = 256
SHIFT_MIN_PX = 4000            # smallest overlap used to measure a shift
SHIFT_APPLY_PX = 0.4           # a shift smaller than this (map pixels) is left alone
SHIFT_WARN_PX = 6.0            # images that disagree by more than this probably have a pointing or kernel problem
SIGNAL_FLOOR = 0.03            # read-noise level, as a fraction of the 99th percentile of the signal, in the noise model of signal_weight


@dataclass
class MosaicResult:
    image: np.ndarray          # (H,W,3) uint16 RGB, stretched
    linear: np.ndarray         # (3,H,W) float
    coverage: np.ndarray       # (H,W) bool
    info: dict


def _wrap(d):
    return (d + 180.0) % 360.0 - 180.0


def cos_emission_grid(view):
    """Cosine of the emission angle at every pixel of the grid, seen from the spacecraft position the image was taken from."""
    w, h = view["w"], view["h"]
    pj = view.get("proj") or {}
    polar = pj.get("kind") == "polar"
    if polar:
        xs = view["lon_c"] + (np.arange(w) - 0.5 * w) * view["deg_px"]
        ys = view["lat_c"] - (np.arange(h) - 0.5 * h) * view["deg_px"]
    else:
        xs = np.radians(view["lon_c"] + (np.arange(w) - 0.5 * w) * view["deg_px"] / pj.get("kx", 1.0))
        ys = np.radians(view["lat_c"] - (np.arange(h) - 0.5 * h) * view["deg_px"])
    a, _, c = view["radii"]; e2 = 1.0 - (c / a) ** 2
    o = np.asarray(view["o_bf"])[:, None, None]
    out = np.empty((h, w), np.float32)
    for y0 in range(0, h, EMISSION_ROWS):                              # a band of rows at a time: the vectors need ~200 bytes per pixel
        X, Y = np.meshgrid(xs, ys[y0:y0 + EMISSION_ROWS])
        LON, LAT = (np.radians(v) for v in polar_lonlat(X, Y, pj["pole"], pj["lon0"])) if polar else (X, Y)
        cl, sl = np.cos(LAT), np.sin(LAT)
        N = a / np.sqrt(1.0 - e2 * sl ** 2)
        n = np.stack([cl * np.cos(LON), cl * np.sin(LON), sl])                        # geodetic normal
        P = np.stack([N * n[0], N * n[1], (1.0 - e2) * N * n[2]])
        v = o - P
        out[y0:y0 + EMISSION_ROWS] = (n * v).sum(0) / np.maximum(np.sqrt((v * v).sum(0)), 1e-9)
    return out


def _lon_union(plans):
    """(lo, hi, centre): the longitudes all the plans cover together, as offsets from their mean centre."""
    cs = np.radians([p["lon_c"] for p in plans])
    C = float(np.degrees(np.arctan2(np.sin(cs).mean(), np.cos(cs).mean())))
    lo, hi = [], []
    for p in plans:
        off = _wrap(p["lon_c"] - C)
        lo.append(off + p["dlon"][0]); hi.append(off + p["dlon"][1])
    lo, hi = min(lo), max(hi)
    return lo, hi, C


def decide_projection(plans):
    """One projection for all the images: polar stereographic when most of the usable data of all the images lie poleward of
    POLAR_LAT in one hemisphere, else the flat map. For the polar one the reference meridian is the mean longitude of the data."""
    n = np.array([p["stats"]["n"] for p in plans], float)
    if n.sum() <= 0:
        return dict(kind="cyl")
    north = float((n * [p["stats"]["north"] for p in plans]).sum() / n.sum())
    south = float((n * [p["stats"]["south"] for p in plans]).sum() / n.sum())
    if max(north, south) < POLAR_SHARE:
        lo, hi, _ = _lon_union(plans)
        return dict(kind="cyl", kx=map_aspect(min(p["lat"][0] for p in plans), max(p["lat"][1] for p in plans), hi - lo))
    return dict(kind="polar", pole=1 if north >= south else -1, lon0=POLAR_LON_REF)


MAP_AUTO_MAX_PX = 6000      # longest side of a mosaic whose size follows the data (memory and time grow with its area)


# Measured peak memory of a map mosaic, in bytes per grid pixel: a fixed part for the image being processed and the final blend, plus what
# is kept of every image. The size that follows the data is limited so that the total stays within MAP_MEMORY_BYTES.
BYTES_PER_PX = 150
BYTES_PER_PX_IMAGE = 75
MAP_MEMORY_BYTES = 8e9          # fits the free Google Colab machine (12.7 GB)
MAP_MEMORY_SHARE = 0.7          # of the memory that is free right now, when that is less


def _available_memory():
    """Free memory in bytes (Linux), or None where it cannot be read."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) * 1024.0
    except (OSError, ValueError, IndexError):
        pass
    return None


def _max_pixels(n_images):
    """Most grid pixels a mosaic of `n_images` images gets when its size follows the data."""
    free = _available_memory()
    budget = MAP_MEMORY_BYTES if free is None else min(MAP_MEMORY_BYTES, MAP_MEMORY_SHARE * free)
    return budget / (BYTES_PER_PX + BYTES_PER_PX_IMAGE * n_images)


def _grid_scale(plans, auto):
    """Degrees per pixel before the size limit: the median natural (finest) scale of the images; with `auto` no finer than what their data
    typically resolve, so the size of the map follows the data."""
    deg = float(np.median([p["deg_px"] for p in plans]))
    if auto:
        res = [p["res_deg"] for p in plans if p.get("res_deg")]
        deg = max(deg, float(np.median(res))) if res else deg
    return deg


def plan_grid(plans, long_px, auto=False, kx=1.0, max_px=None):
    """Common grid of the mosaic from the per-image plans: the union of the usable data, at the median natural scale of the images
    (or coarser if the union does not fit into `long_px`, or into `max_px` pixels in all). The plans share one projection (see
    decide_projection)."""
    if plans[0]["kind"] == "polar":
        r = max(max(abs(p["x"][0]), p["x"][1], abs(p["y"][0]), p["y"][1]) for p in plans)          # a square canvas centred on the pole
        x0, x1, y0, y1 = -r, r, -r, r
        deg = _grid_scale(plans, auto)
        pad = 1.12
        deg = max(deg, max(x1 - x0, y1 - y0) * pad / long_px)
        if max_px:
            deg = max(deg, max(x1 - x0, y1 - y0) * pad / np.sqrt(max_px))
        w = max(64, int(np.ceil((x1 - x0) * pad / deg))); h = max(64, int(np.ceil((y1 - y0) * pad / deg)))
        return dict(lon_c=0.5 * (x0 + x1), lat_c=0.5 * (y0 + y1), deg_px=deg, w=w, h=h, proj="polar", pole=plans[0]["pole"],
                    lon_ref=plans[0]["lon0"]), None
    lo, hi, C = _lon_union(plans)
    la0, la1 = min(p["lat"][0] for p in plans), max(p["lat"][1] for p in plans)
    note = None
    if hi - lo > 360.0:
        mid = 0.5 * (hi + lo); lo, hi = mid - 180.0, mid + 180.0
        note = "the images together cover all longitudes: the map is cut at 360 degrees"
    deg = _grid_scale(plans, auto)
    pad = 1.12
    deg = max(deg, max((hi - lo) * kx, la1 - la0) * pad / long_px)
    if max_px:
        deg = max(deg, float(np.sqrt((hi - lo) * kx * (la1 - la0) / max_px)) * pad)
    w = max(64, int(np.ceil((hi - lo) * kx * pad / deg))); h = max(64, int(np.ceil((la1 - la0) * pad / deg)))
    return dict(lon_c=C + 0.5 * (lo + hi), lat_c=0.5 * (la0 + la1), deg_px=deg, w=w, h=h, kx=kx), note


def _weights(cov, cosem, lo=MAP_MIN_COS_EMISSION):
    """Blend weight of one image: zero outside its data, fading in over the first pixels from its edge, higher for data seen from above.
    Data seen more obliquely than the standard limit (only there with a lower `lo`, mosaic -a) get a very small weight: they fill what no
    better view covers."""
    feather_px = float(np.clip(0.02 * min(cov.shape), 6.0, 30.0))
    dist = cv2.distanceTransform(cov.astype(np.uint8), cv2.DIST_L2, 3)
    feather = np.clip(dist / feather_px, 0.0, 1.0)
    std = max(lo, MAP_MIN_COS_EMISSION)
    q = np.clip((cosem - std) / (0.65 - std), 0.0, 1.0)
    w = np.where(cosem >= std, 0.15 + 0.85 * q, 0.02 + 0.13 * np.clip((cosem - lo) / max(std - lo, 1e-6), 0.0, 1.0) ** 2)
    return (feather * w * cov).astype(np.float32)


def signal_weight(level, ref, scale=1.0):
    """Inverse-variance weight of one image from its signal `level` (before the brightness matching; exposure normalised, `scale` = the factor
    that was applied for that). Shot noise grows with the signal and read noise does not, so the variance of the matched image is
    proportional to s * (L + F * s) / L^2 (F = read noise in units of signal): where two images see the same place, the one that
    collected more light weighs more, and the dark side of a terminator does not bring its colour noise into the mosaic."""
    L = np.maximum(level, 0.0).astype(np.float64)
    F = SIGNAL_FLOOR * ref
    w = L * L / (scale * (L + F * scale))
    w0 = ref * ref / (scale * (ref + F * scale))
    return np.clip(w / w0, 0.02, 1.0).astype(np.float32)


def _lum(lin):
    return cv2.GaussianBlur(lin.mean(0).astype(np.float32), (0, 0), 2.0)


def match_gains(lums, covs, cosems, log):
    """Brightness factor of every image from the overlaps (median ratio over well-seen pixels, least squares over all pairs)."""
    n = len(lums); pairs = []
    ref = max(float(np.percentile(l[c], 99)) if c.any() else 0.0 for l, c in zip(lums, covs))
    for i in range(n):
        for j in range(i + 1, n):
            m = covs[i] & covs[j] & (cosems[i] > 0.5) & (cosems[j] > 0.5) & (lums[i] > 0.03 * ref) & (lums[j] > 0.03 * ref)
            m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            k = int(m.sum())
            if k >= OVERLAP_MIN_PX:
                pairs.append((i, j, k, float(np.median(lums[i][m] / lums[j][m]))))
    a = np.zeros(n)
    if pairs:
        # g_i * L_i = g_j * L_j with L_i / L_j = r  ->  log g_i - log g_j = -log r ; a weak pull towards 0 fixes the free overall scale
        A = np.zeros((len(pairs) + n, n)); b = np.zeros(len(pairs) + n)
        for k_, (i, j, k, r) in enumerate(pairs):
            A[k_, i], A[k_, j] = np.sqrt(k), -np.sqrt(k)
            b[k_] = -np.log(r) * np.sqrt(k)
        A[len(pairs):] = np.eye(n)
        a = np.linalg.lstsq(A, b, rcond=None)[0]
    g = np.exp(a - a.mean())
    for (i, j, k, r) in pairs:
        log(f"mosaic: overlap {i + 1}-{j + 1}: {k} px, brightness ratio {r:.3f}")
    return g, pairs


def match_gains_rgb(lins, covs, cosems, log):
    """Brightness factor of every image for each colour channel separately (a tint between two images is as visible as a brightness step)."""
    quiet = lambda *a: None
    cols = []
    for c in range(3):
        lc = [cv2.GaussianBlur(l[c], (0, 0), 2.0) for l in lins]
        cols.append(match_gains(lc, covs, cosems, quiet)[0])
    return np.stack(cols, axis=1)                               # (n, 3)


def gain_fields(lins, covs, cosems, log, order=2, points=60000):
    """A smooth multiplicative correction per image (a polynomial of its map position, the same for the three channels) that makes the images
    agree in their overlaps beyond the single factor: the illumination differs between images (sun and spacecraft move), so a pair differs
    by a slow gradient, not only by a constant. Ridge terms keep the corrections small and flat away from the overlaps."""
    n = len(lins)
    if n < 2:
        return [None] * n
    H, W = covs[0].shape
    u = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    v = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    terms = [lambda u, v: np.ones_like(u + v), lambda u, v: u + 0 * v, lambda u, v: v + 0 * u]
    if order >= 2:
        terms += [lambda u, v: u * u + 0 * v, lambda u, v: u * v, lambda u, v: v * v + 0 * u]
    nb = len(terms)
    lums = [cv2.GaussianBlur(l.mean(0).astype(np.float32), (0, 0), 3.0) for l in lins]
    ref = max(float(np.percentile(l[c], 99)) if c.any() else 0.0 for l, c in zip(lums, covs))
    rows, rhs, wts = [], [], []
    rng = np.random.default_rng(1)
    pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            m = covs[i] & covs[j] & (cosems[i] > 0.35) & (cosems[j] > 0.35) & (lums[i] > 0.03 * ref) & (lums[j] > 0.03 * ref)
            m = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            k = int(m.sum())
            if k < OVERLAP_MIN_PX:
                continue
            ys, xs = np.nonzero(m)
            sel = rng.choice(k, size=min(k, points // max(1, n)), replace=False)
            ys, xs = ys[sel], xs[sel]
            r = np.clip(np.log(lums[i][ys, xs] / lums[j][ys, xs]), -0.5, 0.5)
            B = np.stack([t(u[0, xs], v[ys, 0]) for t in terms], axis=1).astype(np.float64)
            row = np.zeros((len(ys), n * nb)); row[:, i * nb:(i + 1) * nb] = B; row[:, j * nb:(j + 1) * nb] = -B
            rows.append(row); rhs.append(-r); wts.append(np.full(len(ys), np.sqrt(k / len(ys))))
            pairs += 1
    if not pairs:
        return [None] * n
    A = np.concatenate(rows) * np.concatenate(wts)[:, None]; b = np.concatenate(rhs) * np.concatenate(wts)
    ridge = np.tile(np.array([1.0, 6.0, 6.0, 12.0, 12.0, 12.0][:nb]), n) * np.sqrt(np.concatenate(wts).sum() / n) * 0.05
    A = np.concatenate([A, np.diag(ridge)]); b = np.concatenate([b, np.zeros(n * nb)])
    coef = np.linalg.lstsq(A, b, rcond=None)[0].reshape(n, nb)
    fields = []
    for i in range(n):
        f = sum(coef[i, t] * terms[t](u, v) for t in range(nb)).astype(np.float32)
        fields.append(np.exp(np.clip(f - f[covs[i]].mean(), -0.35, 0.35)))     # the mean stays with the factors of match_gains_rgb
    spread = [float(np.ptp(np.log(f[c]))) if c.any() else 0.0 for f, c in zip(fields, covs)]
    log("mosaic: smooth brightness correction, range per image (%): " + ", ".join(f"{100 * (np.exp(x) - 1):.1f}" for x in spread))
    return fields


def multiband_blend(lins, covs, ws, levels=None):
    """Blend the images band by band (Laplacian pyramid): the fine detail changes from one image to the next over a few pixels, the coarse
    brightness over a wide zone, so a leftover difference in brightness or tint does not show as a seam. Returns (linear (3,H,W), coverage).
    The pyramid of one image is built, added to the sum and dropped before the next one, so the memory does not grow with the number of
    images. `lins` may also hold a single channel each, (1,H,W)."""
    n = len(lins)
    H, W = covs[0].shape
    C = lins[0].shape[0]

    def down(x):
        y = cv2.pyrDown(x)
        return y.reshape(y.shape[0], y.shape[1], C)                  # OpenCV drops the last axis of a single channel

    def up(x, w, h):
        return cv2.pyrUp(x, dstsize=(w, h)).reshape(h, w, C)
    L = int(levels or np.clip(np.floor(np.log2(min(H, W) / 24.0)), 1, 7))

    def weights_of(i):
        cs, wp = [covs[i].astype(np.float32)], [ws[i].astype(np.float32)]
        for _ in range(L):
            cs.append(cv2.pyrDown(cs[-1])); wp.append(cv2.pyrDown(wp[-1]))
        return cs, [w_ * (c > 0.02).astype(np.float32) for w_, c in zip(wp, cs)]

    tot = None
    for i in range(n):
        wp = weights_of(i)[1]
        tot = wp if tot is None else [t + w_ for t, w_ in zip(tot, wp)]
    acc = [np.zeros(t.shape + (C,), np.float32) for t in tot]
    for i in range(n):
        cs, wp = weights_of(i)
        nums = [np.ascontiguousarray(np.moveaxis(lins[i] * cs[0][None], 0, -1), np.float32)]
        for _ in range(L):
            nums.append(down(nums[-1]))
        for k in range(L + 1):                                      # in place: weighted sum -> value, zero where there is none
            nums[k] /= np.maximum(cs[k], 1e-3)[..., None]
            nums[k] *= (cs[k] > 0.02)[..., None]
        for k in range(L + 1):
            h, w = nums[k].shape[:2]
            band = nums[k] if k == L else nums[k] - up(nums[k + 1], w, h)
            band *= (wp[k] / np.maximum(tot[k], 1e-9))[..., None]
            acc[k] += band
    out = None
    for k in range(L, -1, -1):
        h, w = tot[k].shape
        acc[k] *= (tot[k] > 1e-9)[..., None]
        out = acc[k] if out is None else up(out, w, h) + acc[k]
        acc[k] = None
    cov = sum(ws) > 0
    out *= cov[..., None]
    return np.ascontiguousarray(np.moveaxis(out, -1, 0), np.float32), cov


def blend_bands(bands, scales, shifts, fields, cosems, escale, min_cos):
    """Blend each colour channel over the images that hold it, whether or not they hold the other two, then keep the pixels where all
    three channels were found. `bands` = per image (linear (3,H,W), coverage (3,H,W)), before the brightness factors and the shift."""
    n = len(bands)
    out, cov = [], None
    for c in range(3):
        lins, covs, ws = [], [], []
        for i in range(n):
            lin, own = bands[i][0][c] * scales[i][c], bands[i][1][c]
            if np.abs(shifts[i]).max() > 1e-3:
                lin = _shift_linear(lin[None], own, shifts[i])[0]
                own = _shift_image(own.astype(np.uint8), shifts[i], cv2.INTER_NEAREST) > 0
            if fields[i] is not None:
                lin = lin * fields[i]
            lins.append((lin * own)[None].astype(np.float32)); covs.append(own)
        levels = [cv2.GaussianBlur(l[0], (0, 0), 3.0) / (scales[i][c] * (fields[i] if fields[i] is not None else 1.0))
                  for i, l in enumerate(lins)]
        ref = max(float(np.percentile(l[k], 99)) if k.any() else 0.0 for l, k in zip(levels, covs))
        for i in range(n):
            w = _weights(covs[i], cosems[i], min_cos)
            ws.append(w * signal_weight(levels[i], ref, float(escale[i])) if ref > 0 else w)
        lin, got = multiband_blend(lins, covs, ws)
        out.append(lin[0])
        cov = got if cov is None else cov & got
    return np.stack(out) * cov[None], cov


def _highpass(lum):
    return (cv2.GaussianBlur(lum, (0, 0), 1.5) - cv2.GaussianBlur(lum, (0, 0), 10.0)).astype(np.float32)


def measure_shifts(lums, covs):
    """Pairwise shifts (map pixels) between images in their overlaps, by phase correlation of the high-pass luminance."""
    out = []
    n = len(lums)
    for i in range(n):
        for j in range(i + 1, n):
            m = cv2.erode((covs[i] & covs[j]).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            if m.sum() < SHIFT_MIN_PX:
                continue
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            if min(y1 - y0, x1 - x0) < 48:
                continue
            a = _highpass(lums[i])[y0:y1, x0:x1] * m[y0:y1, x0:x1]
            b = _highpass(lums[j])[y0:y1, x0:x1] * m[y0:y1, x0:x1]
            win = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
            (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
            if resp > 0.2:
                out.append((i, j, float(dx), float(dy), float(resp), int(m.sum())))
    return out


def solve_shifts(meas, n):
    """Per-image shift t_i from pairwise measurements t_j - t_i = s_ij (least squares, weak pull to zero)."""
    t = np.zeros((n, 2))
    if not meas:
        return t
    A = np.zeros((len(meas) + n, n)); b = np.zeros((len(meas) + n, 2))
    for k, (i, j, dx, dy, resp, npx) in enumerate(meas):
        w = np.sqrt(npx) * resp * resp
        A[k, i], A[k, j] = -w, w; b[k] = (dx * w, dy * w)
    A[len(meas):] = np.eye(n) * 0.5
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return sol - sol.mean(0)


def _shift_image(arr, t, interp):
    """arr(x) -> arr(x + t): moves the content by -t."""
    M = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]]])
    h, w = arr.shape[-2:]
    flags = interp | cv2.WARP_INVERSE_MAP
    if arr.ndim == 2:
        return cv2.warpAffine(arr, M, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.stack([cv2.warpAffine(c, M, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for c in arr])


def _shift_linear(lin, cov, t):
    """_shift_image for a linear image whose data end at the mask `cov`: the data are extended past their edge before the shift,
    so that the rim is not darkened by the zeros outside (a coloured line where images are blended); the mask is not shifted here."""
    ext = np.stack([extend_valid(c.astype(np.float32), cov, 8) for c in lin])
    return _shift_image(ext, t, cv2.INTER_CUBIC) * np.maximum(_shift_image(cov.astype(np.float32), t, cv2.INTER_LINEAR), 0)[None].round()


def _seam(lins, ws, g, covs):
    """Median relative difference between the brightness-matched images where they overlap (0 = invisible seams)."""
    vals = []
    for i in range(len(lins)):
        for j in range(i + 1, len(lins)):
            m = cv2.erode((covs[i] & covs[j]).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            if m.sum() < OVERLAP_MIN_PX:
                continue
            a, b = g[i] * _lum(lins[i]), g[j] * _lum(lins[j])
            ref = np.maximum(0.5 * (a + b), 1e-9)
            ok = m & (ref > 0.03 * ref[m].max())
            vals.append(np.abs(a[ok] - b[ok]) / ref[ok])
    return float(np.median(np.concatenate(vals))) if vals else None


def build_mosaic(jobs, cfg, log=stderr_log, pointings=None, view=False):
    """jobs: list of (raw png, metadata json) of one perijove. Returns a MosaicResult.
    view=False: a map of Jupiter (flat, or polar stereographic near a pole). view=True: no map projection: every image is rendered with the
    fisheye lens in ONE common sky-fixed view (the view rotation of the middle image, one field of view, one frame size), for any target
    (Jupiter, a moon, the Earth). That is right when the spacecraft hardly moves between the images compared with its distance to the target.
    pointings: optional list of pointing callables (one per job) used instead of SPICE (for tests)."""
    from .color import parse_pj
    cfg = _replace(cfg, lens="fisheye" if view else "cylindrical", render="splat").validate()
    quiet = _replace(cfg, verbose=False, grid=False)
    warnings = []

    def warn(msg):
        log(f"WARNING: {msg}")
        warnings.append(msg)
    log(f"mosaic: {len(jobs)} image(s)")
    plans, used, used_k = [], [], []
    for k, (raw, meta) in enumerate(jobs):
        try:
            p = process_image(raw, meta, _replace(quiet, grid=cfg.grid) if view else quiet, pointing=pointings[k] if pointings else None, plan_only=True)
        except Exception as e:                                    # an unreadable file or missing kernels must not silently shrink the mosaic
            raise RuntimeError(f"{raw}: {e}") from e
        if not view and p["deg_px"] is None:
            warn(f"{raw}: skipped (no usable data on the planet)")
            continue
        plans.append(p); used.append((raw, meta)); used_k.append(k)
    if not plans:
        raise RuntimeError("none of the images has usable data on the planet")
    pjs = {parse_pj(p["pj"]) if p["pj"] else None for p in plans}
    if len(pjs) > 1:
        raise ValueError("the images belong to different perijoves (%s): a mosaic needs one perijove" % ", ".join(
            sorted("PJ" + str(x) if x is not None else "PJ?" for x in pjs)))
    if view:
        targets = {str(p["target"]).strip().upper() for p in plans}
        if len(targets) > 1:
            raise ValueError("the images show different targets (%s): a mosaic is made of images of one body" % ", ".join(sorted(targets)))
        order = sorted(range(len(plans)), key=lambda i: plans[i]["et"])
        r_ref = plans[order[len(order) // 2]]["r_out"]                 # the view of the middle image (in time) is the common view
        width, height = cfg.width, cfg.height
        cfg_v = _replace(cfg, width=width, height=height)
        quiet_v = _replace(quiet, width=width, height=height)
        fov = cfg.fov
        if fov is None:                                              # the field of view that holds what every image shows around the common view
            fovs = []
            for k, (raw, meta) in enumerate(used):
                pv = process_image(raw, meta, quiet_v, pointing=pointings[used_k[k]] if pointings else None, plan_only=True, view=dict(r_out=r_ref))
                fovs.append(pv["fov"])
            fov = float(max(fovs))
        cfg = _replace(cfg_v, fov=fov)
        log(f"mosaic: no map projection: one sky-fixed view, fisheye {width}x{height} px, field of view {fov:.1f} deg (middle image: "
            f"{used[order[len(order) // 2]][0]})")
        grid, note = None, None
        vw = dict(r_out=r_ref)
    else:
        if any(str(p["target"]).upper() not in ("JUPITER", "JUPITER*", "") for p in plans):
            raise ValueError("a map mosaic is made of images of Jupiter only (see the TARGET_NAME of the metadata); "
                             "use -l fisheye to combine images of another body without a map")
        common = decide_projection(plans)
        for i, p in enumerate(plans):                 # every image is planned in the common projection (polar: one reference meridian)
            if p["kind"] != common["kind"] or (common["kind"] == "polar" and (p["pole"] != common["pole"] or abs(_wrap(p["lon0"] - common["lon0"])) > 1e-6)):
                plans[i] = process_image(used[i][0], used[i][1], quiet, pointing=pointings[used_k[i]] if pointings else None, plan_only=True, proj=common)
                if plans[i]["deg_px"] is None:
                    raise RuntimeError(f"{used[i][0]}: no usable data in the projection of the mosaic")
        if common["kind"] == "polar":
            log(f"mosaic: polar stereographic projection, {'north' if common['pole'] > 0 else 'south'} pole (most of the data lie poleward of "
                f"{POLAR_LAT:.0f} deg), reference longitude {common['lon0']:.1f} deg")
        auto = not cfg.map_size_given and (cfg.width, cfg.height) == (Config.width, Config.height)
        long_px = MAP_AUTO_MAX_PX if auto else max(cfg.width, cfg.height)
        max_px = _max_pixels(len(plans))
        grid, note = plan_grid(plans, long_px, auto, common.get("kx", 1.0), max_px if auto else None)
        if note:
            warn(note)
        log(f"mosaic: grid {grid['w']}x{grid['h']} px, {grid['deg_px']:.4f} deg/px")
        if auto:
            full = plan_grid(plans, long_px, auto, common.get("kx", 1.0))[0]
            if full["w"] * full["h"] > 1.01 * grid["w"] * grid["h"]:
                log(f"mosaic: grid reduced from {full['w']}x{full['h']} px to fit the memory of this machine (-w sets the size)")
        elif grid["w"] * grid["h"] > 1.2 * max_px:
            warn(f"a {grid['w']}x{grid['h']} px mosaic of {len(plans)} images may run out of memory: use a smaller -w")
        vw = None

    lins, covs, cosems, exposures, views, infos, bands = [], [], [], [], [], [], []
    for k, (raw, meta) in enumerate(used):
        log(f"mosaic: image {k + 1}/{len(used)}: {raw}")
        res = process_image(raw, meta, _replace(cfg, grid=False), pointing=pointings[used_k[k]] if pointings else None, grid=grid, view=vw)
        lins.append(res.linear.astype(np.float32)); covs.append(res.coverage.copy()); infos.append(res.info); bands.append(res.bands)
        if view:
            # a fisheye frame marks as covered also the ends of the scan, where only one or two colour channels exist (the three colours are
            # exposed at different times); those pixels are one third as bright or empty and would show as steps in the overlaps. As for a map,
            # only pixels with data in all three channels count.
            nz = cv2.morphologyEx((res.linear > 0).all(0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            covs[-1] = cv2.erode((covs[-1] & nz).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            lins[-1] = lins[-1] * covs[-1][None]
            cosems.append(np.ones(res.coverage.shape, np.float32))          # no body geometry: every sample counts the same
        else:
            views.append(res.info["view"])
            cosems.append(cos_emission_grid(res.info["view"]))
        exposures.append(plans[k]["exposure_ms"])
        warnings += [f"image {k + 1}: {w_}" for w_ in res.info.get("warnings", [])]
    n = len(lins)
    # the images were taken with different exposure times: bring them to one exposure first
    ex = np.array([e if e and e > 0 else np.nan for e in exposures], dtype=float)
    escale = np.ones(n)
    if np.isfinite(ex).all() and len(set(np.round(ex, 6))) > 1:
        ref = float(np.exp(np.log(ex).mean()))
        escale = ref / ex
        for i in range(n):
            lins[i] = lins[i] * np.float32(escale[i])
        log("mosaic: exposures (ms) " + ", ".join(f"{e:.2f}" for e in ex) + " normalised")
    lums = [_lum(l) for l in lins]
    g1, pairs = match_gains(lums, covs, cosems, log)
    g = match_gains_rgb(lins, covs, cosems, log) if pairs else np.ones((n, 3))
    log("mosaic: brightness factors " + ", ".join(f"{x:.3f}" for x in g1) + "; per colour (R G B) "
        + "; ".join(" ".join(f"{x:.3f}" for x in row) for row in g))
    for i in range(n):
        lins[i] = lins[i] * g[i].astype(np.float32)[:, None, None]
    lums = [_lum(l) for l in lins]

    shifts = np.zeros((n, 2)); seam0 = _seam(lins, None, np.ones(n), covs)
    orig_l, orig_c, orig_k = lins, covs, cosems
    meas = measure_shifts(lums, covs)
    for (i, j, dx, dy, resp, npx) in meas:
        log(f"mosaic: shift {j + 1} relative to {i + 1}: ({dx:+.2f}, {dy:+.2f}) px, correlation {resp:.2f}, {npx} px")
        if max(abs(dx), abs(dy)) > SHIFT_WARN_PX:
            warn(f"images {i + 1} and {j + 1} disagree by {max(abs(dx), abs(dy)):.1f} map pixels: check the kernels and pointing")
    before = max([max(abs(m[2]), abs(m[3])) for m in meas] or [0.0])
    if before >= SHIFT_APPLY_PX:
        total = np.zeros((n, 2)); cur = meas; best = None
        for it in range(4):                                       # a translation is estimated and applied to the originals until it settles
            total = total + solve_shifts(cur, n)
            tl = [_shift_linear(orig_l[i], orig_c[i], total[i]) if np.abs(total[i]).max() > 1e-3 else orig_l[i] for i in range(n)]
            tc = [(_shift_image(orig_c[i].astype(np.uint8), total[i], cv2.INTER_NEAREST) > 0) if np.abs(total[i]).max() > 1e-3 else orig_c[i] for i in range(n)]
            cur = measure_shifts([_lum(l) for l in tl], tc)
            after = max([max(abs(m[2]), abs(m[3])) for m in cur] or [0.0])
            if best is None or after < best[0]:
                best = (after, total.copy(), tl, tc)
            if after < SHIFT_APPLY_PX:
                break
        after, total, tl, tc = best
        cand = _seam(tl, None, np.ones(n), tc) if after < 0.7 * before else None
        if after < 0.7 * before and cand is not None and seam0 is not None and cand > 1.1 * seam0 + 2e-4:
            log(f"mosaic: a shift of up to {before:.2f} px was measured, but applying it makes the overlaps differ more "
                f"({100 * seam0:.2f}% -> {100 * cand:.2f}%): left as they are")
        elif after < 0.7 * before:
            lins, covs, shifts = tl, tc, total
            cosems = [_shift_image(c, total[i], cv2.INTER_LINEAR) if np.abs(total[i]).max() > 1e-3 else c for i, c in enumerate(orig_k)]
            log(f"mosaic: registration: largest pair shift {before:.2f} -> {after:.2f} px")
        else:
            warn(f"the measured shifts (up to {before:.2f} px) could not be corrected consistently: left as they are")
        tl = tc = best = cur = None
    orig_l = orig_c = orig_k = None
    seam_g = _seam(lins, None, np.ones(n), covs)
    fields = gain_fields(lins, covs, cosems, log) if n > 1 else [None] * n
    pre_field = [l_ for l_ in lins]
    for i in range(n):
        if fields[i] is not None:
            lins[i] = lins[i] * fields[i][None]
    seam1 = _seam(lins, None, np.ones(n), covs)
    if n > 1 and seam1 is not None and seam_g is not None and seam1 > seam_g + 5e-4:        # the smooth correction must make the overlaps agree better
        log(f"mosaic: the smooth brightness correction would make the overlaps differ more ({100 * seam_g:.1f}% -> {100 * seam1:.1f}%): not used")
        lins, fields, seam1 = pre_field, [None] * n, seam_g
    pre_field = None
    weights = [_weights(covs[i], cosems[i], min(cfg.limb_cos, ALL_MIN_COS) if cfg.all_data else cfg.limb_cos) for i in range(n)]
    if n > 1:
        # the signal each image collected (before the brightness matching) decides how much it weighs where images overlap
        levels = [cv2.GaussianBlur((lins[i] / (g[i].astype(np.float32)[:, None, None] * (fields[i][None] if fields[i] is not None else 1.0))).mean(0)
                                   .astype(np.float32), (0, 0), 3.0) for i in range(n)]
        sref = max(float(np.percentile(l[c], 99)) if c.any() else 0.0 for l, c in zip(levels, covs))
        if sref > 0:
            weights = [weights[i] * signal_weight(levels[i], sref, float(escale[i])) for i in range(n)]
    if n > 1 and all(b is not None for b in bands):
        # mosaic -a: the channels are combined across the images one by one, so a channel missing in one image can come from another
        scales = [(escale[i] * g[i]).astype(np.float32)[:, None, None] for i in range(n)]
        three = np.logical_or.reduce(covs)
        lins = lums = levels = weights = None
        linear, cov = blend_bands(bands, scales, shifts, fields, cosems, escale, min(cfg.limb_cos, ALL_MIN_COS))
        log(f"mosaic: {int((cov & ~three).sum())} px completed with a channel from another image")
    elif n > 1:
        linear, cov = multiband_blend(lins, covs, weights)
    else:
        cov = weights[0] > 0
        linear = (lins[0] * cov[None]).astype(np.float32)
    if seam1 is not None:
        log(f"mosaic: median difference between the images in their overlaps {100 * seam1:.1f}%"
            + (f" (after the factors {100 * seam_g:.1f}%)" if seam_g is not None and abs(seam_g - seam1) > 5e-4 else "")
            + (f" (before registration {100 * seam0:.1f}%)" if seam0 is not None and shifts.any() else ""))
        if seam1 > 0.15:
            warn(f"the images differ by {100 * seam1:.0f}% in their overlaps: the seams may show")
    elif n > 1:
        warn("the images do not overlap: the brightness could not be matched (only the exposure times were used)")
    # tidy the outline of the union (same as for a single map: no slits, notches or loose specks), then crop to the data
    if cfg.all_data and cov.any():               # the unlit (night) side holds no picture: it would only widen the map with black
        lum = linear.max(axis=0)
        cov = cov & (cv2.GaussianBlur(lum.astype(np.float32), (0, 0), 3.0) > 0.01 * np.percentile(lum[cov], 99.0))
        linear = linear * cov[None]
    cov = tidy_outline(cov, cfg.all_data)
    linear = linear * cov[None]
    if not cov.any():
        raise RuntimeError("the combined map holds no usable data")
    ys, xs = np.nonzero(cov)
    m = 12
    y0, y1, x0, x1 = max(0, ys.min() - m), min(cov.shape[0], ys.max() + 1 + m), max(0, xs.min() - m), min(cov.shape[1], xs.max() + 1 + m)
    if grid is not None and grid.get("proj") == "polar":     # the pole stays at the centre of a square canvas: no crop
        y0, y1, x0, x1 = 0, cov.shape[0], 0, cov.shape[1]
    if view:                                             # a view is cut to what is lit, as a single fisheye image is
        from .framing import object_box
        box = object_box(linear * cov[None])
        if box is not None:
            y0, y1, x0, x1 = (int(v) for v in box)
    linear, cov = linear[:, y0:y1, x0:x1], cov[y0:y1, x0:x1]
    if view:
        d = fov / min(cfg.width, cfg.height)
        ext = dict(proj="view", fov_deg=fov, deg_per_px=d)
        log(f"mosaic: view, field of view {fov:.1f} deg, {x1 - x0}x{y1 - y0} px")
    else:
        d = grid["deg_px"]; kx = grid.get("kx", 1.0); lon0 = grid["lon_c"] - 0.5 * grid["w"] * d / kx; lat0 = grid["lat_c"] + 0.5 * grid["h"] * d
    if view:
        pass
    elif grid.get("proj") == "polar":
        ext = dict(proj="polar", pole=grid["pole"], lon_ref=grid["lon_ref"], x=(lon0 + x0 * d, lon0 + x1 * d), y=(lat0 - y1 * d, lat0 - y0 * d),
                   deg_per_px=d)
        log(f"mosaic: polar stereographic, {d:.5f} deg/px, {x1 - x0}x{y1 - y0} px")
    else:
        ext = dict(lon=(lon0 + x0 * d / kx, lon0 + x1 * d / kx), lat=(max(-90.0, lat0 - y1 * d), min(90.0, lat0 - y0 * d)), deg_per_px=d,
                   aspect=kx)
        log(f"mosaic: east longitude {ext['lon'][0]:.2f}..{ext['lon'][1]:.2f}, latitude {ext['lat'][0]:.2f}..{ext['lat'][1]:.2f} deg, {d:.5f} deg/px, "
            f"{x1 - x0}x{y1 - y0} px")
    long_now = max(cov.shape)
    linear, cov = enlarge(linear, cov, max(cfg.width, cfg.height))        # the grid is as fine as the camera gives; -w / -H set the size
    if max(cov.shape) != long_now:
        ext["deg_per_px"] = d * long_now / max(cov.shape)
        log(f"mosaic: enlarged to {cov.shape[1]}x{cov.shape[0]} px (the data hold {long_now} px along the longer side)")
    img = stretch(linear, cfg.stretch)
    if cfg.grid and view:                                  # lines on the body, from the geometry of the middle image
        from .bodygrid import add_body_grid
        from .geometry import FisheyeLens
        fh, fw = img.shape[:2]
        sx, sy = fw / (x1 - x0), fh / (y1 - y0)
        mid = plans[order[len(order) // 2]]
        img = add_body_grid(img, FisheyeLens(cfg.width, cfg.height, fov), r_ref, mid["geom"], (x0, y0, sx, sy), log=log, valid=cov)
    elif cfg.grid:
        from .grid import add_grid
        img = add_grid(img, cov, ext)
    info = dict(map=ext, images=len(used), grid=grid, gains=[[float(x) for x in row] for row in g], shifts=[[float(a), float(b)] for a, b in shifts],
                seam=seam1, crop=(int(y0), int(y1), int(x0), int(x1)), warnings=warnings, pj=next(iter(pjs)), inputs=[u[0] for u in used])
    return MosaicResult(img, linear, cov, info)
