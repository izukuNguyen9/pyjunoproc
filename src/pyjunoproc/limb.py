"""Limb / sharp-edge registration of the R and B channels onto G.

Why: the dense flow (kflow.py) is driven by cloud texture INSIDE the planet (it needs three channels and a texture score, so it is
computed on an area eroded away from the edge) and is merely extrapolated towards the limb. The residual misregistration of each
channel strip is different in every framelet, so at the limb R/B can still sit 1-4 px away from G, which shows as a blue / purple /
yellow rim (measured on a real-geometry test image: up to 4.4 px along ~700 px of limb after the flow).

What: along the outline of the planet the position of the sharp edge is measured in each channel (50% level of the profile across the
edge, sub-pixel), R-G and B-G along the outward normal; smoothed along the outline (median + Gaussian, outliers dropped); turned into a
displacement field that acts within a few px of the outline and fades inwards; the channel is moved so its edge lands on G's. A channel
is only changed if a re-measurement shows the edge offset really got smaller (same principle as the KFLOW accept check). Only the
component normal to the edge is measurable; nothing is invented along the edge. Edges with no clean step (terminator, dim side) are skipped."""
from ._log import stderr_log
import numpy as np
import cv2
from ._blur import ratio_blur
from scipy import ndimage as ndi

HALF = 12.0          # profile half length across the edge, px
DT = 0.5


def _outline(M, p):
    sm = cv2.GaussianBlur(M.astype(np.float32), (0, 0), 2.0)
    pl = sm > 0.03 * p
    lab, n = ndi.label(pl)
    if n == 0:
        return None
    k = 1 + int(np.argmax(ndi.sum(pl, lab, np.arange(1, n + 1))))
    pl = ndi.binary_fill_holes(lab == k)
    cs, _ = cv2.findContours(pl.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    if len(c) < 200:
        return None
    cx = ndi.gaussian_filter1d(c[:, 0], 6, mode="wrap"); cy = ndi.gaussian_filter1d(c[:, 1], 6, mode="wrap")
    tx = np.roll(cx, -3) - np.roll(cx, 3); ty = np.roll(cy, -3) - np.roll(cy, 3)
    nr = np.hypot(tx, ty) + 1e-9
    nx, ny = ty / nr, -tx / nr
    H, W = pl.shape
    tx_ = np.clip((cx + 3 * nx).round().astype(int), 0, W - 1); ty_ = np.clip((cy + 3 * ny).round().astype(int), 0, H - 1)
    sgn = np.where(pl[ty_, tx_], -1.0, 1.0)             # make the normal point out of the planet
    return pl, cx, cy, nx * sgn, ny * sgn


def _cross(P, lv, ts):
    """Outermost crossing of level lv by the profiles P (N,T), P high inside (small t), low outside. NaN if none."""
    N, T = P.shape
    m = P >= lv[:, None]
    anyc = m.any(axis=1)
    q = T - 1 - np.argmax(m[:, ::-1], axis=1)
    q = np.clip(q, 0, T - 2)
    a = P[np.arange(N), q]; b = P[np.arange(N), q + 1]
    f = np.where(a != b, (a - lv) / np.where(a != b, a - b, 1.0), 0.0)
    t = ts[q] + np.clip(f, 0, 1) * (ts[q + 1] - ts[q])
    return np.where(anyc & (q < T - 1), t, np.nan)


def measure_edge(chs, cx, cy, nx, ny, p, valid_out=None):
    """chs: three float32 images [R,G,B]. Returns (offR, offB, ok): edge position of R and B minus that of G along the outward normal."""
    H, W = chs[0].shape
    ts = np.arange(-HALF, HALF + 1e-9, DT)
    xs = cx[:, None] + ts[None, :] * nx[:, None]
    ys = cy[:, None] + ts[None, :] * ny[:, None]
    inside = (xs.min(1) >= 1) & (ys.min(1) >= 1) & (xs.max(1) <= W - 2) & (ys.max(1) <= H - 2)
    xs = np.clip(xs, 0, W - 1); ys = np.clip(ys, 0, H - 1)
    cr, ok = [], inside.copy()
    for j in range(3):
        P = ndi.map_coordinates(chs[j], [ys.ravel(), xs.ravel()], order=1).reshape(xs.shape)
        L = P[:, ts <= -5].mean(1); S = P[:, ts >= 6].mean(1)
        sd = P[:, ts >= 6].std(1)
        ok &= (L - S) > np.maximum(0.02 * p, 8.0 * sd)           # a step well above the sky noise (dim limbs are still measurable)
        lv = S + 0.5 * (L - S)
        t50 = _cross(P, lv, ts)
        t20 = _cross(P, S + 0.2 * (L - S), ts); t80 = _cross(P, S + 0.8 * (L - S), ts)
        ok &= np.isfinite(t50) & np.isfinite(t20) & np.isfinite(t80) & ((t20 - t80) < 4.5) & (np.abs(t50) < 9.0)   # a clean, local step
        cr.append(t50)
    if valid_out is not None:
        xo = np.clip((cx + 9 * nx).round().astype(int), 0, W - 1); yo = np.clip((cy + 9 * ny).round().astype(int), 0, H - 1)
        ok &= valid_out[yo, xo]
    return cr[0] - cr[1], cr[2] - cr[1], ok


def _smooth_along(a, win=21, sigma=12.0, min_valid=5):
    """NaN-aware circular median then Gaussian along the outline order."""
    N = len(a)
    pad = win // 2
    ext = np.concatenate([a[-pad:], a, a[:pad]])
    wv = np.lib.stride_tricks.sliding_window_view(ext, win)
    cnt = np.isfinite(wv).sum(1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(wv, axis=1)
    med = np.where(cnt >= min_valid, med, np.nan)
    v = np.isfinite(med).astype(float)
    num = ndi.gaussian_filter1d(np.nan_to_num(med), sigma, mode="wrap")
    den = ndi.gaussian_filter1d(v, sigma, mode="wrap")
    return np.where(den > 0.25, num / np.maximum(den, 1e-9), np.nan)


def _field(shape, cx, cy, nx, ny, off, max_px, reach):
    """Displacement field (src = x + field) concentrated near the outline; returns (fx, fy)."""
    H, W = shape
    good = np.isfinite(off)
    o = np.clip(np.where(good, off, 0.0), -max_px, max_px)
    ix = np.clip(np.round(cx).astype(int), 0, W - 1); iy = np.clip(np.round(cy).astype(int), 0, H - 1)
    nxm = np.zeros(shape, np.float32); nym = np.zeros(shape, np.float32); den = np.zeros(shape, np.float32)
    np.add.at(nxm, (iy[good], ix[good]), (o * nx)[good]); np.add.at(nym, (iy[good], ix[good]), (o * ny)[good])
    np.add.at(den, (iy[good], ix[good]), 1.0)
    sg = 5.0
    nb = cv2.GaussianBlur(nxm, (0, 0), sg); mb = cv2.GaussianBlur(nym, (0, 0), sg); db = cv2.GaussianBlur(den, (0, 0), sg)
    conf = np.clip(db / 0.04, 0, 1)
    fx = nb / np.maximum(db, 1e-6); fy = mb / np.maximum(db, 1e-6)
    line = np.full(shape, 255, np.uint8); line[iy, ix] = 0
    dist = cv2.distanceTransform(line, cv2.DIST_L2, 5)
    w = conf * np.exp(-(dist / reach) ** 2)
    return fx * w, fy * w


def limb_align(linear, weights=None, log=stderr_log, max_px=8.0, reach=12.0):
    """linear (3,H,W) [R,G,B]; weights optional (3,H,W), moved with the channels. Returns (linear, weights, info)."""
    info = {"applied": False, "channels": {}, "warnings": []}
    _, H, W = linear.shape
    M = linear.max(axis=0)
    pos = M[M > 0]
    if pos.size < 1000:
        return linear, weights, info
    p = float(np.percentile(pos, 99.5)) + 1e-12
    o = _outline(M, p)
    if o is None:
        info["note"] = "no outline"
        return linear, weights, info
    pl, cx, cy, nx, ny = o
    valid_out = (np.asarray(weights) > 0).all(axis=0) if weights is not None else (M >= 0)
    chs = [linear[c].astype(np.float32) for c in range(3)]
    offR, offB, ok = measure_edge(chs, cx, cy, nx, ny, p, valid_out)
    n_ok = int(ok.sum())
    info["edge_points"] = n_ok
    if n_ok < 80:
        info["note"] = f"only {n_ok} clean edge points"
        log(f"  [LIMB] only {n_ok} clean edge points -> skipped")
        return linear, weights, info
    Hh, Ww = H, W
    gx, gy = np.meshgrid(np.arange(Ww, dtype=np.float32), np.arange(Hh, dtype=np.float32))
    out = linear.copy()
    wout = None if weights is None else np.array(weights, np.float32, copy=True)
    for c, name, off in ((0, "R", offR), (2, "B", offB)):
        raw = np.where(ok, off, np.nan)
        before = float(np.nanmedian(np.abs(raw)))
        p90_b = float(np.nanpercentile(np.abs(raw), 90))
        sm = _smooth_along(raw)
        if before < 0.15 and p90_b < 0.5:
            log(f"  [LIMB] {name}: edge already within {before:.2f} px of G (p90 {p90_b:.2f}) -> unchanged")
            info["channels"][name] = {"used": False, "median_before": before, "reason": "already aligned"}
            continue
        fx, fy = _field((Hh, Ww), cx, cy, nx, ny, sm, max_px, reach)
        mapx, mapy = gx + fx, gy + fy
        cand = cv2.remap(chs[c], mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        chs2 = list(chs); chs2[c] = cand
        r2, b2, ok2 = measure_edge(chs2, cx, cy, nx, ny, p, valid_out)
        after_vec = (r2 if c == 0 else b2)
        both = ok & ok2
        if both.sum() < 40:
            log(f"  [LIMB] {name}: could not re-measure -> unchanged")
            info["channels"][name] = {"used": False, "reason": "no re-measurement"}
            continue
        m_b = float(np.median(np.abs(off[both]))); m_a = float(np.median(np.abs(after_vec[both])))
        p_b = float(np.percentile(np.abs(off[both]), 90)); p_a = float(np.percentile(np.abs(after_vec[both]), 90))
        good = (m_a <= 0.8 * m_b + 0.02) and (p_a <= p_b + 0.05)
        log(f"  [LIMB] channel {name}: {int(both.sum())} edge points: median |{name}-G| {m_b:.2f}->{m_a:.2f} px, p90 {p_b:.2f}->{p_a:.2f} px "
            f"-> " + ("USED" if good else "UNCHANGED (did not improve the re-measurement)"))
        info["channels"][name] = {"used": bool(good), "median_before": m_b, "median_after": m_a, "p90_before": p_b, "p90_after": p_a,
                                  "points": int(both.sum())}
        if good:
            out[c] = cand
            chs[c] = cand
            if wout is not None:
                wout[c] = cv2.remap(wout[c], mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            info["applied"] = True
            if m_a > 0.5:
                info["warnings"].append(f"limb: channel {name} still {m_a:.2f} px from G at the edge after the correction")
        else:
            info["warnings"].append(f"limb: channel {name} was {m_b:.2f} px (p90 {p_b:.2f}) away from G at the planet edge and the correction "
                                    f"did not improve it: a coloured rim may remain")
    return out, wout, info


def near_planet(linear, r=12):
    """Mask of the planet (largest bright object) dilated by r px; None if there is none."""
    M = linear.max(axis=0)
    pos = M[M > 0]
    if pos.size < 1000:
        return None
    p = float(np.percentile(pos, 99.5)) + 1e-12
    o = _outline(M, p)
    if o is None:
        return None
    return cv2.dilate(o[0].astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)) > 0


def edge_clamp(linear, out_px=10, in_px=4, sigma=6.0, disagree=0.25, log=stderr_log):
    """Last guard against a coloured rim where the edge offset could not be measured (seams, short arcs): in a ring around the planet
    outline each pixel is compared, channel by channel, with the interior level of that channel next to it. If the channels disagree on
    how 'inside the planet' the pixel is (one bright, another at sky level) the three are brought to the LOWEST of them, i.e. the edge is
    the intersection of what the three channels agree is planet. Pixels where the channels agree, and everything deeper inside, are left
    untouched. Returns (linear, number of pixels changed)."""
    _, H, W = linear.shape
    M = np.median(linear, axis=0)          # outline by the MEDIAN channel: a sliver present in only one channel does not move it
    pos = M[M > 0]
    if pos.size < 1000:
        return linear, 0
    p = float(np.percentile(pos, 99.5)) + 1e-12
    o = _outline(M, p)
    if o is None:
        return linear, 0
    pl = o[0]
    inner = cv2.erode(pl.astype(np.uint8), np.ones((2 * 4 + 1, 2 * 4 + 1), np.uint8)) > 0       # interior reference: >= 4 px inside (thin horns keep one)
    din = cv2.distanceTransform(pl.astype(np.uint8), cv2.DIST_L2, 5)         # distance inside the planet to its edge (0 outside)
    far_in = 3 * in_px                                                          # a missing channel can leave a band several px wide
    ring = (cv2.dilate(pl.astype(np.uint8), np.ones((2 * out_px + 1, 2 * out_px + 1), np.uint8)) > 0) & (din <= far_in)
    iw = cv2.GaussianBlur(inner.astype(np.float32), (0, 0), sigma)
    ratio = []; Ls = []
    for c in range(3):
        Lc = cv2.GaussianBlur((linear[c] * inner).astype(np.float32), (0, 0), sigma) / np.maximum(iw, 1e-6)
        Ls.append(Lc)
        ratio.append(linear[c] / np.maximum(Lc, 1e-9))
    ratio = np.stack(ratio)
    ok = ring & (iw > 0.01) & (np.minimum.reduce(Ls) > 0.03 * p)
    spread = ratio.max(axis=0) - ratio.min(axis=0)
    # near the edge (outside, or <= in_px inside) a moderate disagreement counts; further in (up to far_in px, where a channel that is
    # simply absent along a swath edge leaves a band of the other two) only a gross one: one channel near its interior level, another ~0
    near = ok & (spread > disagree) & (din <= in_px)
    far = ok & (spread > 0.35) & (din > in_px)
    bad = near | far
    if not bad.any():
        return linear, 0
    m = np.clip(ratio.min(axis=0), 0, None)
    out = linear.copy()
    for c in range(3):
        v = np.where(near, np.minimum(linear[c], Ls[c] * m), linear[c])
        out[c] = np.where(far, 0.0, v)            # a channel absent/diluted several px in from a cut edge: blank, like the all-channel mask
    n = int(bad.sum())
    log(f"  [LIMB] edge clamp: {n} px in the edge ring where the channels disagreed on 'planet or sky' were brought to the lowest of the three")
    return out, n


# ---------------------------------------------------------------------------------------------------------------------------------
# Final limb / swath-edge finishing: whatever the alignment could not fix is removed WITHOUT inventing data, and every change that is
# applied to a pixel is applied to all three channels together (a common alpha) or only to its hue, never to one channel's position.
def _scale(H, W):
    return max(H, W) / 2048.0


def _planet(lin):
    M = np.median(lin, axis=0)
    pos = M[M > 0]
    if pos.size < 1000:
        return None, None
    p = float(np.percentile(pos, 99.5)) + 1e-12
    o = _outline(M, p)
    return (None, None) if o is None else (o[0], p)


def interior_levels(lin, pl, sigma, erode_px):
    """Smooth interior colour level of each channel, robust to defects: the first pass uses a wide kernel (a defect patch wider than the
    normal kernel cannot dominate it) and drops pixels whose channels disagree; then two passes at the normal kernel."""
    inner = cv2.erode(pl.astype(np.uint8), np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)) > 0
    h = inner.copy()
    for sg in (3.0 * sigma, sigma, sigma):
        hf = h.astype(np.float32)
        r, hw = ratio_blur(np.stack([lin[c] * hf for c in range(3)], axis=-1).astype(np.float32), hf, sg)
        L = np.ascontiguousarray(np.moveaxis(r, -1, 0))
        ratio = lin / np.maximum(L, 1e-9)
        h = inner & (ratio.min(axis=0) > 0.6) & (ratio.max(axis=0) < 1.6)
    return L, hw


def defect_mask(lin, pl, p, L, hw, strong=(0.3, 0.7), near=(0.65, 0.9), near_frac=0.012, min_area=12):
    """Pixels where one channel is absent / diluted while another is present (cyan, yellow, magenta patches): anywhere in the planet if the
    channel is below 30% of its local level while another is above 70%; within near_frac of the image size of the edge already for
    65% / 90%. Only connected patches larger than min_area px count (single odd pixels are left to the hue step)."""
    H, W = pl.shape
    ratio = lin / np.maximum(L, 1e-9)
    valid = (hw > 0.005) & (np.minimum.reduce(list(L)) > 0.03 * p)
    region = (cv2.dilate(pl.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & valid
    mn, mx = ratio.min(axis=0), ratio.max(axis=0)
    din = cv2.distanceTransform(pl.astype(np.uint8), cv2.DIST_L2, 5)
    nb = max(8.0, near_frac * max(H, W))
    d = region & (((mn < strong[0]) & (mx > strong[1])) | ((mn < near[0]) & (mx > near[1]) & (din <= nb)))
    lab, n = ndi.label(cv2.dilate(d.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    if n == 0:
        return d & False
    a = ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(a > min_area)[0])


def neutralize_edge(lin, pl, p, L, hw, w_in=2, w_out=3):
    """In the thin ring along the outline, bring each pixel to the interior hue (same luminance): removes the 1-px green/purple lines that
    remain after the alignment. Sky-level pixels are left alone. Also repairs 1-2 px dark speckles in the ring (median of 3x3)."""
    din = cv2.distanceTransform(pl.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~pl).astype(np.uint8), cv2.DIST_L2, 5)
    ring = (((din > 0) & (din <= w_in + 3)) | ((dout > 0) & (dout <= w_out + 3))) & (hw > 0.005) & (np.minimum.reduce(list(L)) > 0.03 * p)
    ratio = lin / np.maximum(L, 1e-9)
    rb = ratio.mean(axis=0)
    wgt = np.clip((rb - 0.12) / 0.25, 0, 1) * ring
    out = lin.copy()
    for c in range(3):
        out[c] = lin[c] * (1 - wgt) + L[c] * rb * wgt
    med = np.stack([cv2.medianBlur(out[c].astype(np.float32), 3) for c in range(3)])
    sp = ring & (din > 1) & (out.mean(axis=0) < 0.5 * med.mean(axis=0)) & (med.mean(axis=0) > 0.1 * p)
    for c in range(3):
        out[c] = np.where(sp, med[c], out[c])
    return out, int(ring.sum()), int(sp.sum())


def limb_finish(linear, weights=None, weight_min=0.3, edge_trim_px=1, exempt=None, clamp=True, log=stderr_log):
    """The whole last stage (v2). Returns (linear, keep, info). `exempt`: bool mask kept as it is (e.g. a moon registered on its own).

    Colour errors on the true limb are REPAIRED in place (hue locked to the interior hue, luminance taken from the median channel, and no
    channel may exceed that level plus the sky floor), never blanked, so there are no black blobs or dashes. Only patches at the swath cut
    edges are blanked, and the boundary of what is kept is rounded so the cut edges have no dents; enclosed patches are repaired."""
    _, H, W = linear.shape
    info = {}
    s = _scale(H, W)
    pl, p = _planet(linear)
    from .framing import all_channel_mask
    if pl is None:
        keep = np.ones((H, W), bool)
        if weights is not None:
            keep, _ = all_channel_mask(weights, weight_min, edge_trim_px)
        return linear * keep[None], keep, info
    npl = cv2.dilate(pl.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    keepw = np.ones((H, W), bool)
    if weights is not None:
        keepw, nb = all_channel_mask(weights, weight_min, edge_trim_px)
        info["weight_blanked_px"] = nb
    keepw = keepw | ~npl
    L, hw = interior_levels(linear, pl, max(6.0, 14.0 * s), max(3, int(round(6 * s))))
    dm = defect_mask(linear, pl, p, L, hw)
    din = cv2.distanceTransform(pl.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~pl).astype(np.uint8), cv2.DIST_L2, 5)
    sky_ok = (~pl) & keepw & (dout <= 10 * s)                           # true limb: valid data in all channels just outside
    near_sky = cv2.dilate(sky_ok.astype(np.uint8), np.ones((int(8 * s) * 2 + 1,) * 2, np.uint8)) > 0
    RP = 7 * s
    limb_zone = near_sky & ((din <= RP) | (dout <= RP))
    dm_blank = dm & ~limb_zone
    info["defect_px"] = int(dm.sum())
    info["limb_repaired_px"] = int((dm & limb_zone).sum())
    x = linear.copy()
    valid = (hw > 0.005) & (np.minimum.reduce(list(L)) > 0.03 * p)
    skyz = (~npl) & keepw & (dout > 14 * s) & (dout < 40 * s)
    sky = np.array([float(np.median(linear[c][skyz])) if skyz.sum() > 100 else 0.0 for c in range(3)])
    ratio = x / np.maximum(L, 1e-9)
    Y = np.median(ratio, axis=0)
    # limb ring: hue lock in sky-subtracted space. Each pixel gets ONE coverage value t (the median over the channels), so the partly covered
    # edge pixels carry the same colour in all channels (no yellow / magenta single pixels); full weight at the edge, fading inward/outward.
    dist = np.where(pl, din, dout)
    wring = np.clip((RP + 3.0 - dist) / 3.0, 0.0, 1.0) * npl * valid
    flagged = cv2.dilate((dm & limb_zone).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wring = np.maximum(wring, (flagged & npl & valid).astype(np.float64))          # flagged patches are always locked fully
    den = np.maximum(L - sky[:, None, None], 0.03 * p)
    t = np.median((x - sky[:, None, None]) / den, axis=0)
    lock = sky[:, None, None] + t[None] * den
    x = x * (1 - wring[None]) + lock * wring[None]
    k = keepw & ~dm_blank
    f = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 3.0 * s) > 0.5
    k = np.where(npl & ~(dout > 12 * s), f, k)
    r = max(1, int(round(2 * s)))
    k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    k = k | ~npl
    holes = ndi.binary_fill_holes(k) & ~k
    rep = (holes | (dm_blank & k)) & (Y > 0.3)              # enclosed patches, and thin flagged streaks the rounding gave back: repair them
    hwt = np.clip((Y - 0.3) / 0.2, 0, 1) * rep
    for c in range(3):
        x[c] = x[c] * (1 - hwt) + L[c] * np.maximum(Y, 0) * hwt
    k = k | (holes & (Y > 0.3))
    k = k & ~(dm_blank & (Y <= 0.3))                        # flagged and not repairable (two channels missing): leave it out
    dk = cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5)
    band = k & (dk <= 8 * s) & npl & valid
    wb = np.clip((8.0 * s - np.minimum(dk, 1e6)) / (3.0 * s), 0.0, 1.0) * band           # full weight in the 5 px along the cut edge, then fading inward
    for c in range(3):
        x[c] = x[c] * (1 - wb) + L[c] * Y * wb
    if exempt is not None:
        k = k | exempt
    alpha = cv2.GaussianBlur(k.astype(np.float32), (0, 0), 1.0)
    if exempt is not None:
        x = np.where(exempt[None], linear, x)
        alpha = np.where(exempt, 1.0, alpha)
    info["blanked_px"] = int((~k).sum())
    log(f"  [LIMB] finish: {info['limb_repaired_px']} limb px repaired in place (not blanked), {int(dm_blank.sum())} px of cut-edge patches "
        f"removed, cut edges rounded, {info.get('weight_blanked_px', 0)} px without all three channels blanked")
    return x * alpha[None], k, info


def fringe_check(linear, width=7):
    """Self-check of the finished image: share of the +-width px ring around the planet outline where the channels disagree about
    'planet or sky' (ratio spread > 0.25 against the local interior level) and where the pixel is visibly coloured (saturation > 0.35)."""
    pl, p = _planet(linear)
    if pl is None:
        return None
    s = _scale(*linear.shape[1:])
    width = width * s
    L, hw = interior_levels(linear, pl, max(6.0, 14.0 * s), max(3, int(round(6 * s))))
    din = cv2.distanceTransform(pl.astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((~pl).astype(np.uint8), cv2.DIST_L2, 5)
    ring = ((din > 0) & (din <= width)) | ((dout > 0) & (dout <= width))
    ok = ring & (hw > 0.01) & (np.minimum.reduce(list(L)) > 0.03 * p)
    if ok.sum() < 200:
        return None
    ratio = linear / np.maximum(L, 1e-9)
    spread = ratio.max(axis=0) - ratio.min(axis=0)
    mx, mn = linear.max(axis=0), linear.min(axis=0)
    sat = (mx - mn) / np.maximum(mx, 1e-9)
    vis = ok & (mx > 0.08 * p) & (sat > 0.35)
    return {"ring_px": int(ok.sum()), "disagree": float((spread[ok] > 0.25).mean()), "coloured": float(vis.sum() / ok.sum())}
