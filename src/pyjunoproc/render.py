"""Projection of framelet strips into the output image. Two interchangeable renderers:

splat   forward mapping: every framelet pixel is projected through the camera + lens and spread bilinearly
        into the output; contributions are weight-averaged. Area-averaging, so heavy downscaling does not alias.
inverse each output pixel is traced back to the framelet and sampled bilinearly (after a Gaussian prefilter
        when the output is coarser than the camera). Identical sampling kernel for all three channels.
Both use the same per-channel time (dt_*) and pixel (dx_*, dy_*) knobs and the same edge feathering."""
import threading

from . import parallax
from ._log import stderr_log
import numpy as np
from scipy import ndimage as ndi

from .geometry import FRAMELETS, IFOV_RAD, MAP_DENSE_LIMIT, MAP_MAX_STRETCH, MAP_MIN_COS_EMISSION, frame_to_output


def apply_xf(X, Y, row, W, H):
    """Per-frame output-space model: displacement = t + L @ [xn, yn], xn/yn in [-1,1] across the image (px units)."""
    xn = (X - W / 2.0) / (W / 2.0); yn = (Y - H / 2.0) / (H / 2.0)
    return X + row[0] + row[2] * xn + row[3] * yn, Y + row[1] + row[4] * xn + row[5] * yn


def _feather(x, y, cfg):
    """Weight of a framelet pixel: 0 outside the active area, then a linear ramp over feather_px pixels from every edge; the ramps of the
    columns and of the rows multiply."""
    dx = np.minimum(x - cfg.x_min, cfg.x_max - x); dy = np.minimum(y - cfg.y_min, cfg.y_max - y)
    inside = (dx >= 0) & (dy >= 0)
    if cfg.feather_px <= 0:
        return inside.astype(np.float64)
    f = float(cfg.feather_px)
    return np.where(inside, np.clip((dx + 1.0) / f, 0.0, 1.0) * np.clip((dy + 1.0) / f, 0.0, 1.0), 0.0)


def _add_at(num, den, idx, wv, w):
    """num[idx] += wv, den[idx] += w (repeated indices add up), using temporary memory only for the index range touched, not for the
    whole image: a strip covers a small part of a large map."""
    if idx.size == 0:
        return
    lo = int(idx.min())
    idx = idx - lo
    n = np.bincount(idx, weights=wv)
    num[lo:lo + n.size] += n
    n = np.bincount(idx, weights=w)
    den[lo:lo + n.size] += n


def _accumulate_numpy(num, den, W, H, X, Y, val, wgt, wrap_x):
    ok0 = np.isfinite(X) & np.isfinite(Y) & (wgt > 0)
    X, Y, val, wgt = X[ok0], Y[ok0], val[ok0], wgt[ok0]
    x0 = np.floor(X).astype(np.int64)
    y0 = np.floor(Y).astype(np.int64)
    fx, fy = X - x0, Y - y0
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                       (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        if wrap_x:
            xi = np.mod(xi, W)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        idx = yi[ok] * W + xi[ok]
        w = ww[ok] * wgt[ok]
        _add_at(num, den, idx, w * val[ok], w)


try:                                    # optional accelerator (numba)
    import os as _os
    if _os.environ.get("PYJUNOPROC_NO_NUMBA"):
        raise ImportError
    from numba import njit

    @njit(cache=True, nogil=True)
    def _acc_nb(num, den, W, H, X, Y, val, wgt, wrap_x):
        for i in range(X.size):
            x, y, w = X[i], Y[i], wgt[i]
            if not (w > 0.0) or not (abs(x) < 1e9) or not (abs(y) < 1e9):      # also rejects NaN
                continue
            x0 = int(np.floor(x)); y0 = int(np.floor(y))
            fx = x - x0; fy = y - y0
            for k in range(4):
                dx = k & 1; dy = k >> 1
                ww = (fx if dx else 1.0 - fx) * (fy if dy else 1.0 - fy) * w
                xi = x0 + dx; yi = y0 + dy
                if wrap_x:
                    xi = xi % W
                if xi < 0 or xi >= W or yi < 0 or yi >= H:
                    continue
                j = yi * W + xi
                num[j] += ww * val[i]
                den[j] += ww

    def _accumulate(num, den, W, H, X, Y, val, wgt, wrap_x):
        global ACCELERATOR
        if ACCELERATOR == "numba":
            try:
                _acc_nb(num, den, W, H, np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(Y, dtype=np.float64),
                        np.ascontiguousarray(val, dtype=np.float64), np.ascontiguousarray(wgt, dtype=np.float64), bool(wrap_x))
                return
            except Exception:                    # compile/cache problem: stay correct, switch to numpy for good
                ACCELERATOR = "numpy"
        _accumulate_numpy(num, den, W, H, X, Y, val, wgt, wrap_x)
    ACCELERATOR = "numba"
except Exception:                       # pragma: no cover - numba missing or disabled
    _accumulate = _accumulate_numpy
    ACCELERATOR = "numpy"



def _sample_spacing(X, Y):
    """Distance in output pixels from every projected camera sample to its farthest neighbour (inf where it is not defined). Where it is
    below 1 the camera oversamples the map; above 1 (limb, high latitudes) one camera pixel is smeared over several map pixels."""
    with np.errstate(invalid="ignore"):
        gxs = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1))
        gys = np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0))
    sp = np.zeros(X.shape)
    sp[:, :-1] = np.maximum(sp[:, :-1], gxs); sp[:, 1:] = np.maximum(sp[:, 1:], gxs)
    sp[:-1, :] = np.maximum(sp[:-1, :], gys); sp[1:, :] = np.maximum(sp[1:, :], gys)
    return np.where(np.isfinite(sp), sp, np.inf)


def _accumulate_wide(num, den, W, H, X, Y, val, wgt, rad, wrap_x, chunk=1_500_000):
    """Tent splat with a half-width `rad` (> 1 output pixel) per sample. A tent as wide as the local sample spacing covers the map without
    holes and the neighbouring tents add up to one, so data seen at a grazing angle fill their area smoothly (lower resolution, no gaps)
    instead of being dropped or leaving a moire of holes. rad = 1 is the bilinear splat of _accumulate. All offsets of a sample group are
    computed at once and added with one bincount, which is much faster than a pass per offset."""
    ok0 = np.isfinite(X) & np.isfinite(Y) & (wgt > 0) & (rad > 1.0)
    if not ok0.any():
        return
    X, Y, val, wgt, rad = X[ok0], Y[ok0], val[ok0], wgt[ok0], rad[ok0]
    kk = np.ceil(rad).astype(np.int64)
    idx_all, w_all, wv_all = [], [], []
    held = 0

    def flush():                                  # the offsets of many wide samples add up to gigabytes: add them in portions
        nonlocal held
        if idx_all:
            _add_at(num, den, np.concatenate(idx_all), np.concatenate(wv_all), np.concatenate(w_all))
        idx_all.clear(); w_all.clear(); wv_all.clear()
        held = 0

    for k in range(2, int(kk.max()) + 1):
        sel = np.nonzero(kk == k)[0]
        if sel.size == 0:
            continue
        off = np.arange(-(k - 1), k + 1)
        step = max(1, chunk // (4 * k * k))
        for i0 in range(0, sel.size, step):
            g = sel[i0:i0 + step]
            xg, yg, rg, wg = X[g], Y[g], rad[g], wgt[g]
            xi = np.floor(xg).astype(np.int64)[:, None] + off[None, :]
            yi = np.floor(yg).astype(np.int64)[:, None] + off[None, :]
            wx = np.maximum(1.0 - np.abs(xi - xg[:, None]) / rg[:, None], 0.0)
            wy = np.maximum(1.0 - np.abs(yi - yg[:, None]) / rg[:, None], 0.0)
            if wrap_x:
                xi = np.mod(xi, W)
            okx = (xi >= 0) & (xi < W); oky = (yi >= 0) & (yi < H)
            w = (wy * oky)[:, :, None] * (wx * okx)[:, None, :] * wg[:, None, None]
            idx = np.clip(yi, 0, H - 1)[:, :, None] * W + np.clip(xi, 0, W - 1)[:, None, :]
            m = w > 0
            vv = np.broadcast_to(val[g][:, None, None], w.shape)[m]
            idx_all.append(idx[m]); w_all.append(w[m]); wv_all.append(w[m] * vv)
            held += idx_all[-1].size
            if held >= chunk:
                flush()
    flush()


def _fill_map_holes(num, den, W, H, sigmas=(1.0, 2.0), support=0.45):
    """In a plate-carree map the polar and oblique parts are oversampled, so the point splat leaves holes between the samples (the output
    pixel is smaller than a camera pixel there). Holes that are surrounded by data (at least `support` of their neighbourhood) are
    filled with the weighted mean of that neighbourhood; the outline of the data does not grow by more than about a pixel."""
    import cv2
    n2, d2 = num.reshape(H, W), den.reshape(H, W)                   # views: the result is written back into num and den
    has = d2 > 1e-9
    rows, cols = np.nonzero(has.any(1))[0], np.nonzero(has.any(0))[0]
    if rows.size == 0:
        return
    pad = 32                                                        # more than both blurs reach, so the window changes nothing
    win = (slice(max(0, rows[0] - pad), rows[-1] + 1 + pad), slice(max(0, cols[0] - pad), cols[-1] + 1 + pad))
    n = n2[win].astype(np.float32)
    d = d2[win].astype(np.float32)
    for sg in sigmas:
        has = d > 1e-9
        hole = ~has
        if not hole.any() or not has.any():
            break
        bn = cv2.GaussianBlur(n * has, (0, 0), sg)
        bd = cv2.GaussianBlur(d, (0, 0), sg)
        sup = cv2.GaussianBlur(has.astype(np.float32), (0, 0), sg)
        fill = hole & (sup > support) & (bd > 1e-9)
        mean_w = np.where(sup > 1e-6, bd / np.maximum(sup, 1e-6), 0.0)        # average weight of the valid neighbours
        scale = mean_w / np.maximum(bd, 1e-12)
        n = np.where(fill, bn * scale, n)                                       # num = value * weight with the neighbours' mean weight
        d = np.where(fill, mean_w, d)
    n2[win] = n
    d2[win] = d


def render_splat(strips, ets, pointing, r_out, lens, cfg, W, H, log=stderr_log, shifts=None, step=1, frame_xf=None, extra=None):
    """strips: (T,3,128,1648) [blue,green,red]; ets: frame times (s, ET). Returns (3,H,W) [R,G,B], coverage."""
    names = ("blue", "green", "red")
    inc = max(int(step), 2 if cfg.fast else 1)   # kmgill --fast: every other line & sample (step>1: measurement passes)
    xs = np.arange(cfg.x_min, cfg.x_max + 1, inc)
    ys = np.arange(cfg.y_min, cfg.y_max + 1, inc)
    gx, gy = np.meshgrid(xs, ys)
    wgt = _feather(gx, gy, cfg).ravel()
    out = np.zeros((3, H * W)); cov = np.zeros(H * W, dtype=bool)
    wts = np.zeros((3, H * W), np.float32)                # filled by work(): one row per channel
    wrap = getattr(lens, "wraps_x", False)
    fill_lock = threading.Lock()                          # the hole filling needs several map-sized arrays: one channel at a time
    is_map = getattr(lens, "is_map", False)
    # rotations first and serially: the SPICE pointing function is not thread-safe
    rts = {nm: [frame_to_output(pointing(et + getattr(cfg, f"dt_{nm}")), r_out) for et in ets] for nm in names}

    moved = hasattr(pointing, "reproject") and not is_map
    states = {nm: [pointing.state(et + getattr(cfg, f"dt_{nm}")) for et in ets] for nm in names} if moved else None

    def work(s):
        nm = names[s]
        fr = FRAMELETS[nm]
        dx, dy = getattr(cfg, f"dx_{nm}"), getattr(cfg, f"dy_{nm}")
        sx, sy = (shifts or {}).get(nm, (0.0, 0.0))          # output-pixel registration offset for this channel
        v_cam = fr.xy_to_vector(gx + dx, gy + dy).reshape(-1, 3)
        num = np.zeros(W * H); den = np.zeros(W * H)
        for t in range(len(ets)):
            d = v_cam @ rts[nm][t].T
            if moved:
                d = parallax.rays(pointing, r_out, d, states[nm][t])
            if is_map:
                X, Y, cem = lens.forward(d, t, emission=True)
            else:
                X, Y = lens.forward(d, t)
            X, Y = X + sx, Y + sy
            if frame_xf is not None:
                X, Y = apply_xf(X, Y, frame_xf[t], W, H)
            val = strips[t, s][gy, gx].ravel().astype(np.float64)
            w_t = wgt
            if is_map:
                spv = _sample_spacing(X.reshape(gx.shape), Y.reshape(gx.shape)).ravel()
                lim_px = max(getattr(lens.geo, "stretch", MAP_MAX_STRETCH) * lens.native_deg_px / lens.deg_px, MAP_DENSE_LIMIT)
                use = (cem > getattr(lens.geo, "min_cos", MAP_MIN_COS_EMISSION)) & (spv < lim_px)
                w_t = wgt * use
                wide = use & (spv > 1.0)                  # one camera pixel covers more than one map pixel: tent as wide as the spacing
                if wide.any():
                    _accumulate_wide(num, den, W, H, X[wide], Y[wide], val[wide], w_t[wide], spv[wide], wrap)
                    w_t = np.where(wide, 0.0, w_t)
            _accumulate(num, den, W, H, X, Y, val, w_t, wrap)
        with fill_lock:
            if getattr(lens, "is_map", False):
                _fill_map_holes(num, den, W, H)
            has = den > 0
            np.divide(num, den, out=out[2 - s], where=has)           # out starts as zeros
            wts[2 - s] = den
        return s, has

    if getattr(cfg, "threads", 3) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(3, cfg.threads)) as ex:
            results = list(ex.map(work, range(3)))
    else:
        results = [work(s) for s in range(3)]
    for s, has in results:
        cov |= has
        log(f"  channel {names[s]}: coverage {100.0 * has.mean():.1f}%")
    if extra is not None:
        extra["weights"] = wts.reshape(3, H, W)          # accumulated splat weight per channel [R,G,B] (how much data each pixel has)
    return out.reshape(3, H, W), cov.reshape(H, W)


def _scale_px(cfg, lens):
    if getattr(lens, "is_map", False):
        return lens.deg_px / lens.native_deg_px
    if cfg.lens == "fisheye":
        return np.radians(cfg.fov) / lens.fw / IFOV_RAD
    return 2 * np.pi / cfg.width / IFOV_RAD


def render_inverse(strips, ets, pointing, r_out, lens, cfg, W, H, log=stderr_log, shifts=None, frame_xf=None, extra=None):
    names = ("blue", "green", "red")
    X, Y = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    sigma = max(0.0, 0.5 * (_scale_px(cfg, lens) - 1.0))
    log(f"  prefilter sigma = {sigma:.2f} framelet px")
    out = np.zeros((3, H * W)); cov = np.zeros(H * W, dtype=bool); wts = np.zeros((3, H * W), np.float32)
    for s, nm in enumerate(names):
        fr = FRAMELETS[nm]
        dx, dy = getattr(cfg, f"dx_{nm}"), getattr(cfg, f"dy_{nm}")
        dt = getattr(cfg, f"dt_{nm}")
        sx, sy = (shifts or {}).get(nm, (0.0, 0.0))
        d_out, ok_lens = lens.inverse(X.ravel() - sx, Y.ravel() - sy)
        Xr, Yr = X.ravel(), Y.ravel()
        num = np.zeros(W * H); den = np.zeros(W * H)
        for t, et in enumerate(ets):
            strip = strips[t, s].astype(np.float64)
            if sigma > 0.3:
                strip = ndi.gaussian_filter(strip, sigma)
            rt = frame_to_output(pointing(et + dt), r_out)
            if frame_xf is not None:                 # this frame sits u(X,Y) further in the output: sample at X - u (first order)
                ux, uy = apply_xf(Xr, Yr, frame_xf[t], W, H)
                d_t, ok_t = lens.inverse(Xr - sx - (ux - Xr), Yr - sy - (uy - Yr))
            else:
                d_t, ok_t = d_out, ok_lens
            if hasattr(pointing, "reproject"):
                d_t = parallax.rays(pointing, r_out, d_t, pointing.state(et + dt), to_frame=True)
            v_cam = d_t @ rt                         # = (rt.T @ d)^T
            idx = np.nonzero(ok_t & (v_cam[:, 2] > 0))[0]
            if idx.size == 0:
                continue
            x, y = fr.vector_to_xy(v_cam[idx])
            x, y = x - dx, y - dy
            w = _feather(x, y, cfg)
            keep = w > 0
            if not keep.any():
                continue
            idx, x, y, w = idx[keep], x[keep], y[keep], w[keep]
            val = ndi.map_coordinates(strip, [y, x], order=1, mode="nearest")
            num[idx] += w * val
            den[idx] += w
        with np.errstate(invalid="ignore", divide="ignore"):
            out[2 - s] = np.where(den > 0, num / den, 0.0)
        cov |= den > 0
        wts[2 - s] = den
        log(f"  channel {nm}: coverage {100.0 * (den > 0).mean():.1f}%")
    if extra is not None:
        extra["weights"] = wts.reshape(3, H, W)
    return out.reshape(3, H, W), cov.reshape(H, W)


RENDERERS = {"splat": render_splat, "inverse": render_inverse}
