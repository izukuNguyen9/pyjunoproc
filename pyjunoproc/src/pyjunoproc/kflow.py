"""Dense optical-flow alignment of the B and R channels onto G, on the projected linear image.

Ported from an earlier standalone pipeline script (KFLOW), same principles and defaults, adapted to this package:
  * the residual misregistration changes from framelet to framelet (~100 px) by 1-4 px, which a global shift or a sparse
    grid cannot follow; a dense flow can;
  * a flow vector is trusted only where it is forward-backward consistent AND there is texture; elsewhere it is extrapolated
    smoothly; fine and coarse flow are blended by the local coherence of the fine flow;
  * a channel is only changed if an INDEPENDENT measurement (phase correlation of gradient images on windows, not the flow's
    own objective) improves; otherwise it is left as it was.
Differences from that script (speed and moons): the flow is computed on a reduced copy (half size for big images) and applied once to the
full-size channel with a composed map; the displacement is limited to the planet (largest object, feathered), so moons and sky are
never dragged by the planet's flow; they are registered on their own by moons.py afterwards.
Also from that script: the EDGE FILL. Near the swath edge / limb one framelet channel is often missing (each channel is a separate strip
with its own footprint), which leaves a coloured fringe along every framelet edge that no shift can remove. Within
`edge_band` px of the planet edge, a missing (or clearly weak) channel is rebuilt as G_estimate x a smooth colour ratio
extrapolated from the area where all three channels exist.
The flow runs at full size up to 3000 px and at half size above that (4024 px -> 2012 px: native JunoCam sampling is coarser than that)."""
from ._log import stderr_log
import math
import numpy as np
import cv2
from ._blur import gblur, extend_valid
from scipy import ndimage as ndi

PATCH, STRIDE, SMOOTH, PASSES = 8, 2, 1.5, 2
FB_TOL = 0.5
COARSE_SIGMA = 20
COHERENCE_TAU = 0.6
MIN_COVERAGE = 0.08


def _grad(img):
    f = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.2)
    return cv2.magnitude(cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3))


_hann = {}
def _phase(ref, ch):
    ref = ref - ref.mean(); ch = ch - ch.mean()
    if ref.std() < 1e-7 or ch.std() < 1e-7:
        return 0.0, 0.0, 0.0
    key = ref.shape
    if key not in _hann:
        _hann[key] = cv2.createHanningWindow((key[1], key[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(ch, ref, _hann[key])
    return float(dx), float(dy), float(resp)


def _feat(ch, p):
    """Locally normalised feature: independent of the brightness/contrast of each channel."""
    x = np.sqrt(np.clip(ch / p, 0, 2))
    hp = x - gblur(x, 10)
    sd = np.sqrt(gblur(hp * hp, 20)) + 0.01
    return np.clip(hp / sd * 40 + 128, 0, 255).astype(np.uint8)


def _dis(ref, cur, patch, stride):
    if hasattr(cv2, "DISOpticalFlow_create"):
        d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        d.setPatchSize(patch); d.setPatchStride(stride); d.setVariationalRefinementIterations(5)
        return d.calc(ref, cur, None)
    return cv2.calcOpticalFlowFarneback(ref, cur, None, 0.5, 5, 21, 3, 7, 1.5, 0)


def _flow(ref_feat, cur_feat, conf, clipv, patch, stride, smooth, xx, yy):
    fwd = np.clip(_dis(ref_feat, cur_feat, patch, stride), -clipv, clipv)
    bwd = _dis(cur_feat, ref_feat, patch, stride)
    mx, my = xx + fwd[..., 0], yy + fwd[..., 1]
    b0 = cv2.remap(bwd[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    b1 = cv2.remap(bwd[..., 1], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    conf = conf & (np.hypot(fwd[..., 0] + b0, fwd[..., 1] + b1) < FB_TOL)
    cf = conf.astype(np.float32)
    fine, coarse = fwd.copy(), fwd.copy()
    dens = {sg: gblur(cf, sg) for sg in (24, COARSE_SIGMA, 60)}                  # the same for both components: computed once
    for c in range(2):
        v = fwd[..., c]
        vc = np.ascontiguousarray(v * cf)
        for sg, dst in ((24, "ext"), (COARSE_SIGMA, "coarse")):
            num = gblur(vc, sg)
            den = dens[sg]
            e = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0)
            if dst == "ext":
                fine[..., c] = gblur(np.ascontiguousarray(np.where(conf, v, e), dtype=np.float32), smooth)
            else:
                far, dfar = gblur(vc, 60), dens[60]
                e2 = np.where(dfar > 1e-3, far / np.maximum(dfar, 1e-3), 0)
                coarse[..., c] = np.where(den > 0.02, e, e2)
    var = 0.0
    for c in range(2):
        mu = cv2.GaussianBlur(fine[..., c], (0, 0), 6)
        var = var + cv2.GaussianBlur((fine[..., c] - mu) ** 2, (0, 0), 6)
    w = np.clip(1.0 - np.sqrt(var) / COHERENCE_TAU, 0.0, 1.0)
    w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 10)
    return fine * w[..., None] + coarse * (1.0 - w[..., None]), conf


def _window_resid(gG, g_in, g_out, mask, win):
    """Per-window |shift| of the channel vs G (px) for the input and the flowed channel; a window that loses correlation after
    the flow counts as BAD (never dropped from the statistics)."""
    ci = cv2.integral(mask.astype(np.uint8))
    H, W = mask.shape
    din, dout, pos = [], [], []
    for y in range(0, H - win + 1, max(1, win // 2)):
        for x in range(0, W - win + 1, max(1, win // 2)):
            fr = (int(ci[y + win, x + win]) - int(ci[y, x + win]) - int(ci[y + win, x]) + int(ci[y, x])) / float(win * win)
            if fr < 0.98:
                continue
            ref = gG[y:y + win, x:x + win]
            a = _phase(ref, g_in[y:y + win, x:x + win]); b = _phase(ref, g_out[y:y + win, x:x + win])
            if a[2] < 0.08:
                continue
            d_in = math.hypot(a[0], a[1])
            d_out = math.hypot(b[0], b[1]) if b[2] >= 0.08 else max(3.0, d_in)
            din.append(d_in); dout.append(d_out); pos.append((y + win / 2.0, x + win / 2.0))
    return np.array(din), np.array(dout), np.array(pos).reshape(-1, 2)


def _masked_blur(val, mask, sigma):
    num = cv2.GaussianBlur((val * mask).astype(np.float32), (0, 0), sigma)
    den = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)
    return num, den


def _extend_smooth(val, mask, sigmas=(6, 16, 40, 100)):
    """Smooth extrapolation of `val` from `mask` outwards (done at low resolution)."""
    out = np.zeros_like(val, np.float32)
    done = np.zeros(val.shape, bool)
    for sg in sigmas:
        num, den = _masked_blur(val, mask, sg)
        ok = (den > 1e-3) & ~done
        out[ok] = num[ok] / den[ok]
        done |= ok
    return out, done


def fill_missing_channels(I, avail, full, scale=4):
    """I: three float32 channels (the non-green ones may be in any order, G is index 1); avail: 3 bool masks; full: bool mask
    with all three present (used to measure the colour ratio). A missing channel = G_estimate x colour ratio."""
    H, W = full.shape
    h, w = max(1, H // scale), max(1, W // scale)
    small = lambda a: cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    fm = (small(full.astype(np.float32)) > 0.5).astype(np.float32)
    G = small(I[1])
    rho = []
    for k in range(3):
        if k == 1:
            rho.append(np.ones((h, w), np.float32)); continue
        ratio = np.clip(small(I[k]) / np.maximum(G, 1e-4), 0.2, 5.0)
        ext, _ = _extend_smooth(ratio, fm)
        rho.append(np.where(ext > 0, ext, 1.0).astype(np.float32))
    rho = [cv2.resize(r, (W, H), interpolation=cv2.INTER_LINEAR) for r in rho]
    num = np.zeros((H, W), np.float32); den = np.zeros((H, W), np.float32)
    for k in range(3):
        a = avail[k].astype(np.float32)
        num += a * I[k] / rho[k]; den += a
    Ghat = num / np.maximum(den, 1.0)
    return [np.where(avail[k], I[k], Ghat * rho[k]) for k in range(3)]


def _edge_fill(out, valid, planet, big, band, log):
    """Edge fill on the full-size image `out` (3,H,W, modified in place). `valid[k]`: channel k really has data there
    (after the flow); `planet`: any bright object; `big`: the planet only (moons are left to moons.py)."""
    _, H, W = out.shape
    Mo = out.max(axis=0)
    avail = [(valid[k] > 0.99) & planet & (out[k] > 0.30 * Mo) for k in range(3)]
    allv = avail[0] & avail[1] & avail[2]
    dist = cv2.distanceTransform(big.astype(np.uint8), cv2.DIST_L2, 5)
    need = big & ~allv & (dist < band)
    ratio_ok = cv2.erode(allv.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if need.sum() == 0 or ratio_ok.sum() <= 5000:
        return 0
    Gc = out[1]
    sm = lambda a: cv2.resize(a.astype(np.float32), (max(1, W // 4), max(1, H // 4)), interpolation=cv2.INTER_AREA)
    for k in (0, 2):                         # also catch weak channels: < 55% of the value expected from the smooth colour ratio
        rt = np.clip(sm(out[k]) / np.maximum(sm(Gc), 1e-4), 0.2, 5.0)
        ext, _ = _extend_smooth(rt, sm(ratio_ok.astype(np.float32)) > 0.5)
        rho = cv2.resize(np.where(ext > 0, ext, 1.0).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        weak = (out[k] < 0.55 * Gc * rho) & (dist < band) & big
        avail[k] = avail[k] & ~weak
    allv = avail[0] & avail[1] & avail[2]
    need = big & ~allv & (dist < band)
    fl = fill_missing_channels([out[k] for k in range(3)], avail, ratio_ok)
    for k in range(3):
        out[k] = np.where(need, fl[k], out[k])
    n = int(need.sum())
    log(f"  [KFLOW] edge fill: {n} px within {band} px of the planet edge rebuilt from the other channels")
    return n


def local_weight(shape, pos, din, dout, win):
    """Per-pixel weight of the flow from the INDEPENDENT window check: a window where the flowed channel is worse than the input
    (beyond noise) gets weight 0 there, so the flow is rolled back locally instead of being all-or-nothing. Pixels far from any
    measured window keep weight 1 (the global check already passed). Returns (weight, fraction of windows rolled back)."""
    h, w = shape
    if len(din) == 0:
        return np.ones(shape, np.float32), 0.0
    ok = (dout <= 1.1 * din + 0.03).astype(np.float32)
    num = np.zeros(shape, np.float32); den = np.zeros(shape, np.float32)
    iy = np.clip(pos[:, 0].astype(int), 0, h - 1); ix = np.clip(pos[:, 1].astype(int), 0, w - 1)
    num[iy, ix] = ok; den[iy, ix] = 1.0
    sg = max(2.0, 0.6 * win)
    n = gblur(num, sg); d = gblur(den, sg)
    wgt = np.where(d > 0.02 * d.max(), n / np.maximum(d, 1e-9), 1.0).astype(np.float32)
    return np.clip(wgt, 0, 1), float(1.0 - ok.mean())


def cap_displacement(dx, dy, max_px):
    """Scale vectors longer than max_px down to max_px. Returns (dx, dy, fraction of pixels (with motion) that were capped)."""
    mag = np.hypot(dx, dy)
    k = np.minimum(1.0, max_px / np.maximum(mag, 1e-9)).astype(np.float32)
    moving = mag > 1e-6
    return dx * k, dy * k, float(((mag > max_px) & moving).sum() / max(1, moving.sum()))


def kflow_align(linear, log=stderr_log, half=True, fill=False, edge_band=60, max_px=8.0, rollback=True, weights=None, limb_fade_px=0.0,
                min_full=20000):
    """linear: (3,H,W) float RGB. Returns (linear_out, info). Raises RuntimeError('... too small ...') if there is no usable
    three-channel area."""
    _, H, W = linear.shape
    fs = (1 if max(H, W) <= 3000 else 2) if half else 1
    sm = linear if fs == 1 else np.stack([cv2.resize(linear[c], (W // fs, H // fs), interpolation=cv2.INTER_AREA) for c in range(3)])
    h, w = sm.shape[1:]
    M = sm.max(axis=0)
    p = float(np.percentile(M, 99.5)) + 1e-9
    planet = M > 0.03 * p
    V = [((sm[c] > 0.12 * M) & planet) for c in range(3)]
    full = V[0] & V[1] & V[2]
    full = cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    full_er = cv2.erode(full.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if full_er.sum() < min_full // (fs * fs):
        raise RuntimeError("three-channel area too small for flow alignment")
    G = sm[1]
    Fg = _feat(G, p)
    energy = cv2.GaussianBlur(np.abs(Fg.astype(np.float32) - 128) * full_er, (0, 0), 12)
    conf = (energy > np.percentile(energy[full_er], 25)) & full_er
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    win = int(np.clip(round(math.sqrt(float(full_er.sum())) / 6 / 8) * 8, 24, 160))
    gG = _grad(G / p)
    # the planet = the largest object after an OPENING wide enough to separate a moon that touches or nearly touches it; the planet
    # mask is then restored up to the opening radius so thin horns / the limb itself are kept (as in the original the flow acts on the whole
    # planet up to its edge: fading it out near the limb left the limb under-corrected = a coloured fringe)
    rk = max(3, int(round(8.0 / fs)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rk + 1, 2 * rk + 1))
    opened = cv2.morphologyEx(planet.astype(np.uint8), cv2.MORPH_OPEN, se) > 0
    lab, n = ndi.label(opened)
    core = (lab == (1 + int(np.argmax(ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1)))))) if n else planet
    big = planet & (cv2.dilate(core.astype(np.uint8), se) > 0)
    # full weight on the planet and a few px beyond its edge (sky there is black, nothing to drag), then a short taper
    ext = int(round(6.0 / fs)) + 1
    wplanet = cv2.GaussianBlur(cv2.dilate(big.astype(np.uint8), np.ones((2 * ext + 1, 2 * ext + 1), np.uint8)).astype(np.float32), (0, 0), 2.0 / fs + 0.5)
    wplanet = np.clip(wplanet, 0, 1)
    if limb_fade_px > 0:                      # keep the flow (extrapolated there) away from the limb; limb.py registers the edge itself
        dd = cv2.distanceTransform(big.astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dd / (limb_fade_px / fs), 0, 1)
        wplanet = wplanet * (t * t * (3 - 2 * t))
    disp = {}
    info = {"applied": False, "scale": fs, "channels": {}, "warnings": []}
    for k, name in ((0, "R"), (2, "B")):
        cur = sm[k].copy()
        mapx, mapy = xx.copy(), yy.copy()                       # composed map: new(x) = original(map(x))
        tot, cov_frac = 0.0, 1.0
        for it in range(PASSES):
            fl, cmask = _flow(Fg, _feat(cur, p), conf, 16.0 if it == 0 else 4.0, PATCH, STRIDE, SMOOTH, xx, yy)
            cov_frac = float(cmask.sum()) / float(max(1, full_er.sum()))
            if it == 0 and cov_frac < MIN_COVERAGE:
                break
            qx, qy = xx + fl[..., 0], yy + fl[..., 1]
            cur = cv2.remap(cur, qx, qy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            mapx = cv2.remap(mapx, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mapy = cv2.remap(mapy, qx, qy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            tot = float(np.median(np.hypot(fl[..., 0], fl[..., 1])[full_er]))
        if cov_frac < MIN_COVERAGE:
            log(f"  [KFLOW] channel {name}: only {cov_frac*100:.1f}% reliable vectors (< {MIN_COVERAGE*100:.0f}%) -> unchanged")
            info["warnings"].append(f"KFLOW channel {name}: too few reliable vectors, not applied")
            info["channels"][name] = {"used": False, "reason": "too few reliable vectors", "coverage": cov_frac}
            continue
        din, dout, wpos = _window_resid(gG, _grad(sm[k] / p), _grad(cur / p), full_er, win)
        n_w = len(din)
        if n_w >= 8:
            m_in, m_out = float(np.median(din)), float(np.median(dout))
            p_in, p_out = float(np.percentile(din, 90)), float(np.percentile(dout, 90))
            good = (m_out <= 0.85 * m_in and p_out <= 1.15 * p_in + 0.05) if m_in >= 0.12 else (m_out <= 1.1 * m_in + 0.02)
        else:
            m_in = m_out = p_in = p_out = float("nan"); good = False
        log(f"  [KFLOW] channel {name}: reliable vectors {cov_frac*100:.0f}% | {n_w} windows: median {m_in:.2f}->{m_out:.2f} px, "
            f"p90 {p_in:.2f}->{p_out:.2f} px | |flow| {tot*fs:.2f} px -> " + ("USED" if good else "UNCHANGED (flow did not improve the check)"))
        info["channels"][name] = {"used": bool(good), "coverage": cov_frac, "windows": n_w, "median_before_px": m_in * fs,
                                  "median_after_px": m_out * fs, "p90_before_px": p_in * fs, "p90_after_px": p_out * fs,
                                  "flow_px": tot * fs}
        if good:
            wk = wplanet
            if rollback:
                lw, frac_bad = local_weight((h, w), wpos, din, dout, win)
                wk = wplanet * lw
                info["channels"][name]["rolled_back_windows"] = frac_bad
                if frac_bad > 0.10:
                    info["warnings"].append(f"KFLOW channel {name}: the flow made {frac_bad * 100:.0f}% of the check windows WORSE; "
                                            f"it was rolled back there (those areas keep the plain alignment)")
            dxk, dyk, capped = cap_displacement((mapx - xx) * wk, (mapy - yy) * wk, max_px / fs)
            if capped > 0.02:
                info["warnings"].append(f"KFLOW channel {name}: {capped * 100:.1f}% of the displacement was longer than {max_px:g} px "
                                        f"and was limited; check that area for a wrong match")
            disp[k] = (dxk, dyk)
        else:
            info["warnings"].append(f"KFLOW channel {name} was NOT applied (the independent check did not improve): local "
                                    f"misalignment of this channel may remain")
    out = linear.copy()
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    maps = {}
    for k, (dx, dy) in disp.items():
        if fs > 1:
            dx = cv2.resize(dx, (W, H), interpolation=cv2.INTER_LINEAR) * fs
            dy = cv2.resize(dy, (W, H), interpolation=cv2.INTER_LINEAR) * fs
        maps[k] = (gx + dx, gy + dy)
        src = linear[k].astype(np.float32)
        if weights is not None:                  # data end at the edge of the footprint: warp them extended past it, not against a step to zero
            wk_ = np.asarray(weights[k])
            pos = wk_[wk_ > 0]
            src = extend_valid(src, wk_ > 0.3 * (float(np.median(pos)) if pos.size else 1.0), 8)
        out[k] = cv2.remap(src, maps[k][0], maps[k][1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    info["applied"] = bool(disp)
    if weights is not None:                      # the per-channel data weights move with the channels (the original tracks validity the same way)
        wout = np.array(weights, np.float32, copy=True)
        for c, (mx, my) in maps.items():
            wout[c] = cv2.remap(wout[c], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        info["weights_out"] = wout
    info["filled_px"] = 0
    if fill:
        # full-size masks (the flow stage may have run on a reduced copy)
        Mf = linear.max(axis=0)
        pf = float(np.percentile(Mf, 99.5)) + 1e-9
        planet_f = Mf > 0.03 * pf
        valid = []
        for c in range(3):
            v = ((linear[c] > 0.12 * Mf) & planet_f).astype(np.float32)
            if c in maps:
                v = cv2.remap(v, maps[c][0], maps[c][1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid.append(v)
        out = np.where(planet_f[None], out, linear)            # the flow never drags data outside the original footprint
        labf, nf = ndi.label(cv2.dilate(planet_f.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        bigf = (labf == (1 + int(np.argmax(ndi.sum(np.ones_like(labf), labf, np.arange(1, nf + 1)))))) & planet_f if nf else planet_f
        info["filled_px"] = _edge_fill(out, valid, planet_f, bigf, int(edge_band), log)
    return out.astype(linear.dtype, copy=False), info
