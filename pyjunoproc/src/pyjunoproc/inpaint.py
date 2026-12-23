"""Blemish infill. Faithful port of sciimg's inpaint (greedy neighbour-mean fill, order dependent):
start at first masked pixel (raster order), fill with mean of unmasked 3x3 neighbours, then move to the
8-neighbour masked pixel having most unmasked neighbours (ties -> later candidate wins)."""
import numpy as np

_NB = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]  # (dx, dy), kmgill order


def _good_neighbors(bad, x, y):
    h, w = bad.shape
    s = 0
    for dx, dy in _NB:
        xx, yy = x + dx, y + dy
        if 0 <= xx < w and 0 <= yy < h and not bad[yy, xx]:
            s += 1
    return s


def _fill_value(img, bad, x, y):
    h, w = img.shape
    vals = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx, yy = x + dx, y + dy
            if 0 <= xx < w and 0 <= yy < h and not bad[yy, xx]:
                vals.append(img[yy, xx])
    if not vals:   # kmgill would panic here; we fall back to the image mean
        return float(img[~bad].mean())
    return float(np.mean(vals, dtype=np.float64))


def inpaint_reference(img, mask):
    """Straightforward port (slow, value-by-value). Kept as the reference for the fast plan-based version."""
    out = np.array(img, dtype=np.float64, copy=True)
    bad = np.asarray(mask) > 0
    if bad.shape != out.shape:
        raise ValueError(f"mask {bad.shape} != image {out.shape}")
    bad = bad.copy()
    h, w = bad.shape
    while bad.any():
        ys, xs = np.nonzero(bad)
        cx, cy = int(xs[0]), int(ys[0])          # first in raster order (ys sorted first)
        while True:
            out[cy, cx] = _fill_value(out, bad, cx, cy)
            bad[cy, cx] = False
            best = None
            for dx, dy in _NB:
                xx, yy = cx + dx, cy + dy
                if 0 <= xx < w and 0 <= yy < h and bad[yy, xx]:
                    sc = _good_neighbors(bad, xx, yy)
                    if best is None or not (best[2] > sc):
                        best = (xx, yy, sc)
            if best is None:
                break
            cx, cy = best[0], best[1]
    return out.astype(img.dtype if np.issubdtype(img.dtype, np.floating) else np.float32)


def make_plan(mask):
    """The fill order and the source pixels of every fill depend only on the mask, never on image values, so they can
    be computed once. Returns list of (target_flat_index, array_of_source_flat_indices or None)."""
    bad = np.asarray(mask) > 0
    h, w = bad.shape
    bad = bad.copy()
    plan = []
    while bad.any():
        ys, xs = np.nonzero(bad)
        cx, cy = int(xs[0]), int(ys[0])
        while True:
            src = [(cy + dy) * w + (cx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                   if 0 <= cx + dx < w and 0 <= cy + dy < h and not bad[cy + dy, cx + dx]]
            plan.append((cy * w + cx, np.array(src, dtype=np.int64) if src else None))
            bad[cy, cx] = False
            best = None
            for dx, dy in _NB:
                xx, yy = cx + dx, cy + dy
                if 0 <= xx < w and 0 <= yy < h and bad[yy, xx]:
                    sc = _good_neighbors(bad, xx, yy)
                    if best is None or not (best[2] > sc):
                        best = (xx, yy, sc)
            if best is None:
                break
            cx, cy = best[0], best[1]
    return plan


def apply_plan(stack, plan, good_mask):
    """stack: (N, H, W) float array (modified on a copy). Same result as inpaint_reference on every image."""
    n, h, w = stack.shape
    flat = np.array(stack, dtype=np.float64, copy=True).reshape(n, h * w)
    fallback = None
    for tgt, src in plan:
        if src is None:
            if fallback is None:
                fallback = flat[:, good_mask.ravel()].mean(axis=1)
            flat[:, tgt] = fallback
        else:
            flat[:, tgt] = flat[:, src].mean(axis=1)
    return flat.reshape(n, h, w)


def inpaint(img, mask):
    """Fast single-image inpaint (plan based); identical to inpaint_reference."""
    out = apply_plan(np.asarray(img)[None], make_plan(mask), np.asarray(mask) == 0)[0]
    return out.astype(img.dtype if np.issubdtype(img.dtype, np.floating) else np.float32)
