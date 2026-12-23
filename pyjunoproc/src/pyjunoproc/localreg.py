"""Second, local registration of R and B onto G, after the global and the optical-flow steps.

The dense flow leaves patches that are still off by a pixel or more (near the limb, around small dark features). Here the offset is
measured tile by tile (ECC on gradient images), outliers are removed, the field is smoothed and applied; two passes. A channel is kept
only if a check with a different tile size says that the worst tiles became better."""
import numpy as np
import cv2
from scipy.ndimage import median_filter

from ._log import stderr_log

MAX_SHIFT = 6.0          # px: a tile that wants more than this is not believed
MIN_CC = 0.6             # ECC correlation below this: nothing to register on
MIN_TILES = 12


def _grad(a):
    f = np.sqrt(np.clip(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0), 0, None))
    return cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1))


def _inside(G):
    """Distance (px) to the outline of the lit objects."""
    pos = G[G > 0]
    p = float(np.percentile(pos, 99.5)) if pos.size else 1.0
    lit = cv2.morphologyEx((G > 0.08 * p).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.distanceTransform(lit, cv2.DIST_L2, 5), p


def _tiles(G, C, din, p, size, step):
    """Rows of (column index, row index, dx, dy, correlation) for one channel."""
    gg, cc_img = _grad(G), _grad(C)
    out = []
    for j, y in enumerate(range(0, G.shape[0] - size, step)):
        for i, x in enumerate(range(0, G.shape[1] - size, step)):
            if (din[y:y + size, x:x + size] > 4).mean() < 0.5:
                continue
            a = gg[y:y + size, x:x + size]
            if a.std() < 0.01 * np.sqrt(p):
                continue
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                cc, warp = cv2.findTransformECC(a, cc_img[y:y + size, x:x + size], warp, cv2.MOTION_TRANSLATION,
                                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5), None, 3)
            except cv2.error:
                continue
            if cc >= MIN_CC and np.hypot(warp[0, 2], warp[1, 2]) <= MAX_SHIFT:
                out.append((i, j, warp[0, 2], warp[1, 2], cc))
    return np.array(out, np.float32).reshape(-1, 5)


def _field(tiles, shape, size, step):
    H, W = shape
    gh, gw = len(range(0, H - size, step)), len(range(0, W - size, step))
    ix, iy = tiles[:, 0].astype(int), tiles[:, 1].astype(int)
    weight = np.zeros((gh, gw), np.float32)
    weight[iy, ix] = (tiles[:, 4] - MIN_CC) / (1.0 - MIN_CC) + 0.05
    back = np.float32([[1 / step, 0, -(size // 2) / step], [0, 1 / step, -(size // 2) / step]])
    den = cv2.GaussianBlur(weight, (0, 0), 1.0)
    out = []
    for k in (2, 3):
        v = np.zeros((gh, gw), np.float32)
        v[iy, ix] = tiles[:, k]
        v = median_filter(v, 3)
        v = cv2.GaussianBlur(v * weight, (0, 0), 1.0) / np.maximum(den, 1e-6) * np.clip(den / 0.15, 0, 1)
        out.append(cv2.warpAffine(v.astype(np.float32), back, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE))
    return out


def _score(tiles):
    m = np.hypot(tiles[:, 2], tiles[:, 3])
    return float(np.percentile(m, 90)), float(m.mean())


def local_register(linear, log=stderr_log, passes=2):
    """linear (3,H,W) [R,G,B] -> (registered copy, info)."""
    lin = np.asarray(linear, np.float32)
    info = {"applied": False}
    ys, xs = np.nonzero(lin[1] > 0.08 * (np.percentile(lin[1][lin[1] > 0], 99.5) if (lin[1] > 0).any() else 1.0))
    if len(ys) < 2000:
        return linear, info
    y0, y1 = max(int(np.percentile(ys, 0.1)) - 40, 0), min(int(np.percentile(ys, 99.9)) + 40, lin.shape[1])
    x0, x1 = max(int(np.percentile(xs, 0.1)) - 40, 0), min(int(np.percentile(xs, 99.9)) + 40, lin.shape[2])
    part = lin[:, y0:y1, x0:x1]
    step = max(12, int(np.sqrt(len(ys)) / 60))
    size = step * 8 // 3
    din, p = _inside(part[1])
    yy, xx = np.mgrid[0:part.shape[1], 0:part.shape[2]].astype(np.float32)
    out = linear.copy()
    for c, name in ((0, "R"), (2, "B")):
        check = _tiles(part[1], part[c], din, p, size + 16, step * 2)
        if len(check) < MIN_TILES:
            continue
        cur = part[c].copy()
        for _ in range(passes):
            t = _tiles(part[1], cur, din, p, size, step)
            if len(t) < MIN_TILES:
                break
            dx, dy = _field(t, cur.shape, size, step)
            cur = np.clip(cv2.remap(cur, xx + dx, yy + dy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), 0, None)
        after = _tiles(part[1], cur, din, p, size + 16, step * 2)
        if len(after) < MIN_TILES:
            continue
        before_s, after_s = _score(check), _score(after)
        used = after_s[0] < before_s[0] and after_s[1] < before_s[1]
        log(f"local registration {name}: p90 tile offset {before_s[0]:.2f} -> {after_s[0]:.2f} px -> {'USED' if used else 'not used'}")
        info[name] = {"p90_before": before_s[0], "p90_after": after_s[0], "used": used}
        if used:
            out[c, y0:y1, x0:x1] = cur
            info["applied"] = True
    return out, info

