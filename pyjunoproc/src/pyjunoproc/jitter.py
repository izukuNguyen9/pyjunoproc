"""Per-frame (triplet) registration against the rest of the mosaic and against the planet's limb. Corrects the
pointing jitter (CK errors, timing errors of tens of ms = several framelet pixels) that shows up as LOCAL
misalignment, which the single global channel shift of align.py cannot remove.

Each frame gets a small 2-D model  displacement(X, Y) = t + L @ [xn, yn]  (translation + linear terms, output px;
xn, yn in [-1, 1] across the image) stored in a (T, 6) array `frame_xf` = [tx, ty, Lxx, Lxy, Lyx, Lyy].
Evidence (reduced-size projection of all frames, leave-one-out mosaic):
  optical flow  DIS dense flow between the frame and the mosaic of the OTHER frames, on masked band-passed images;
                robustly fitted by the model, weighted by local texture (so the aperture problem of a single
                direction is not trusted).
  limb fit      the lit limb of every frame is traced; a robust (RANSAC) ellipse is fitted to the pooled limb of
                all frames; the frame's limb points' distance to that ellipse gives a precise displacement along
                the limb normal, which is added as weighted equations.
Linear terms are ridge-regularised toward 0 (a thin strip cannot constrain them well)."""
from . import parallax
from ._log import stderr_log
import numpy as np
import cv2

from .geometry import FRAMELETS, frame_to_output, make_lens
from .render import _accumulate, _feather, _scale_px, apply_xf


def _small_cfg(cfg, target=1024):
    from dataclasses import replace
    f = max(1.0, max(cfg.width, cfg.height) / float(target))
    return replace(cfg, width=max(8, int(round(cfg.width / f))), height=max(8, int(round(cfg.height / f)))), f


class _Projector:
    def __init__(self, strips, ets, pointing, r_out, cfg, step):
        self.cfg_s, self.f = _small_cfg(cfg)
        self.lens = make_lens(self.cfg_s)
        self.strips, self.ets, self.pointing, self.r_out, self.cfg = strips, ets, pointing, r_out, cfg
        c = self.cfg_s
        sc_s = _scale_px(self.cfg_s, self.lens)                       # framelet px per px of the REDUCED image
        inc = max(1, int(step)) if step else int(max(1, min(4, sc_s / 1.5)))
        self.inc = inc
        xs = np.arange(cfg.x_min, cfg.x_max + 1, inc); ys = np.arange(cfg.y_min, cfg.y_max + 1, inc)
        self.gx, self.gy = np.meshgrid(xs, ys)
        self.w = _feather(self.gx, self.gy, cfg).ravel()
        self.v = {}
        for s, nm in enumerate(("blue", "green", "red")):
            fr = FRAMELETS[nm]
            self.v[s] = fr.xy_to_vector(self.gx + getattr(cfg, f"dx_{nm}"), self.gy + getattr(cfg, f"dy_{nm}")).reshape(-1, 3)
        self.rts = {nm: [frame_to_output(pointing(ets[t] + getattr(cfg, f'dt_{nm}')), r_out) for t in range(strips.shape[0])]
                    for nm in ('blue', 'green', 'red')}
        self.states = ({nm: [pointing.state(et + getattr(cfg, f'dt_{nm}')) for et in ets] for nm in ('blue', 'green', 'red')}
                       if hasattr(pointing, "reproject") else None)
        self.wrap = getattr(self.lens, "wraps_x", False)
        self.W, self.H = c.width, c.height

    def frame(self, t, row):
        """(num, den) float arrays (H*W) of frame t with its extra output model `row` = [tx,ty,Lxx,Lxy,Lyx,Lyy] (small-image px)."""
        num = np.zeros(self.W * self.H); den = np.zeros(self.W * self.H)
        for s, nm in enumerate(("blue", "green", "red")):
            rt = self.rts[nm][t]
            d = self.v[s] @ rt.T
            if self.states is not None:
                d = parallax.rays(self.pointing, self.r_out, d, self.states[nm][t])
            X, Y = self.lens.forward(d)
            X, Y = apply_xf(X, Y, row, self.W, self.H)
            val = self.strips[t, s][self.gy, self.gx].ravel().astype(np.float64)
            _accumulate(num, den, self.W, self.H, X, Y, val, self.w, self.wrap)
        return num, den


def _highpass(img, m, sig_hp, sig_lp):
    mf = m.astype(np.float32)
    im = img.astype(np.float32) * mf
    bg = cv2.GaussianBlur(im, (0, 0), sig_hp) / np.maximum(cv2.GaussianBlur(mf, (0, 0), sig_hp), 1e-3)
    hp = (img.astype(np.float32) - bg) * mf
    return cv2.GaussianBlur(hp, (0, 0), sig_lp)


def lk_translation(a, b, m, iters=8, max_shift=12.0):
    """Shift d (dx, dy) such that `a` moved by +d best matches `b` over mask m. Returns (d, quality) or (None, 0)."""
    H, W = a.shape
    d = np.zeros(2)
    mf = m.astype(np.float32)
    for _ in range(iters):
        M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
        aw = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        mw = cv2.warpAffine(mf, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        mm = (mw > 0.99) & m
        if mm.sum() < 150:
            return None, 0.0
        gx = cv2.Sobel(aw, cv2.CV_32F, 1, 0, ksize=3) / 8.0
        gy = cv2.Sobel(aw, cv2.CV_32F, 0, 1, ksize=3) / 8.0
        r = (b - aw)[mm].astype(np.float64)
        g1, g2 = gx[mm].astype(np.float64), gy[mm].astype(np.float64)
        A = np.array([[g1 @ g1, g1 @ g2], [g1 @ g2, g2 @ g2]]) / g1.size
        if np.linalg.eigvalsh(A)[0] <= 0 or np.linalg.cond(A) > 200:
            return None, 0.0
        step = np.linalg.solve(A * g1.size, np.array([g1 @ r, g2 @ r]))
        d = d - step                          # a(x+u) ~ b  =>  content moves by -u
        if np.abs(d).max() > max_shift:
            return None, 0.0
        if np.abs(step).max() < 0.01:
            break
    # quality: correlation of the aligned pair
    M = np.float32([[1, 0, d[0]], [0, 1, d[1]]])
    aw = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    mm = m & (cv2.warpAffine(mf, M, (W, H)) > 0.99)
    if mm.sum() < 150:
        return None, 0.0
    x, y = aw[mm].astype(np.float64), b[mm].astype(np.float64)
    q = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else 0.0
    return d, q



def _dis_flow(a_hp, b_hp, mask, pad=16):
    """Flow (content of a moves by +flow to match b) on the bounding box of mask. Returns (flow HxWx2 full-size, ok)."""
    ys, xs = np.nonzero(mask)
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + pad + 1)
    def u8(im):
        sc = np.percentile(np.abs(im[mask]), 99) + 1e-9
        return np.clip(128 + 127 * im[y0:y1, x0:x1] / sc, 0, 255).astype(np.uint8)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fl = dis.calc(u8(a_hp), u8(b_hp), None)
    out = np.zeros(mask.shape + (2,), np.float32)
    out[y0:y1, x0:x1] = fl
    return out


def _ellipse_ransac(pts, tol=1.5, iters=400, rng=None):
    """Robust ellipse through the limb points; returns ((cx,cy),(MA,ma),angle) or None."""
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(pts, np.float32)
    if len(pts) < 30:
        return None
    best, best_n = None, 0
    for _ in range(iters):
        idx = rng.choice(len(pts), 6, replace=False)
        try:
            e = cv2.fitEllipse(pts[idx])
        except cv2.error:
            continue
        if min(e[1]) < 20 or max(e[1]) > 40 * max(1, min(e[1])) or max(e[1]) > 20000:
            continue
        d, _ = ellipse_residual(e, pts)
        n = int((np.abs(d) < tol).sum())
        if n > best_n:
            best, best_n = e, n
    if best is None:
        return None
    for _ in range(3):                                           # refine on inliers
        d, _ = ellipse_residual(best, pts)
        inl = pts[np.abs(d) < 2 * tol]
        if len(inl) < 10:
            break
        try:
            best = cv2.fitEllipse(inl)
        except cv2.error:
            break
    return best


def ellipse_residual(e, pts):
    """Approximate signed distance (outside > 0) and outward unit normals of points to ellipse e."""
    (cx, cy), (w, h), ang = e
    a, b = max(w, h) / 2.0, min(w, h) / 2.0
    th = np.radians(ang if w >= h else ang + 90.0)
    c, s_ = np.cos(th), np.sin(th)
    p = np.asarray(pts, np.float64) - [cx, cy]
    u = p[:, 0] * c + p[:, 1] * s_
    v = -p[:, 0] * s_ + p[:, 1] * c
    g = np.sqrt((u / a) ** 2 + (v / b) ** 2) + 1e-12
    nu, nv = u / a ** 2, v / b ** 2
    nn = np.hypot(nu, nv) + 1e-12
    nu, nv = nu / nn, nv / nn
    dist = (g - 1.0) * g / np.sqrt((u / a ** 2) ** 2 + (v / b ** 2) ** 2 + 1e-18)       # first-order distance
    nx, ny = nu * c - nv * s_, nu * s_ + nv * c
    return dist, np.stack([nx, ny], 1)


def _limb_points(img, cov, thr):
    """Integer pixel coordinates (x,y) of the lit-disc boundary that borders covered dark sky (not frame edges)."""
    lit = (cov & (img > thr)).astype(np.uint8)
    lit = cv2.morphologyEx(lit, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    covd = cv2.erode(cov.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    cs, _ = cv2.findContours(lit, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if len(c) < 40:
            continue
        c = c[:, 0, :]
        keep = covd[c[:, 1], c[:, 0]]
        out.append(c[keep])
    return np.concatenate(out).astype(np.float64) if out else np.zeros((0, 2))


def _solve_frame(samples_flow, samples_limb, W, H, f, lam, w_limb, huber=2.0):
    """Weighted robust LSQ for p = [tx, ty, Lxx, Lxy, Lyx, Lyy] in SMALL-image px.
    samples_flow: (xn, yn, ux, uy, w) rows; samples_limb: (xn, yn, nx, ny, delta, w)."""
    rows, rhs, wts = [], [], []
    if samples_flow is not None and len(samples_flow):
        xn, yn, ux, uy, w = samples_flow.T
        z, o = np.zeros_like(xn), np.ones_like(xn)
        rows += [np.stack([o, z, xn, yn, z, z], 1), np.stack([z, o, z, z, xn, yn], 1)]
        rhs += [ux, uy]; wts += [w, w]
    if samples_limb is not None and len(samples_limb):
        xn, yn, nx, ny, dl, w = samples_limb.T
        rows.append(np.stack([nx, ny, nx * xn, nx * yn, ny * xn, ny * yn], 1)); rhs.append(dl); wts.append(w)
    if not rows:
        return None
    A = np.concatenate(rows); y = np.concatenate(rhs); w0 = np.concatenate(wts)
    reg = np.diag([1e-3, 1e-3, lam, lam, lam, lam])
    w = w0.copy()
    p = np.zeros(6)
    for _ in range(4):                                           # Huber IRLS
        AtW = A.T * w
        p = np.linalg.solve(AtW @ A + reg * w0.sum(), AtW @ y)
        r = np.abs(A @ p - y)
        w = w0 * np.minimum(1.0, huber / np.maximum(r, 1e-9))
    return p


def estimate_frame_xf(strips, ets, pointing, r_out, cfg, lens, log=stderr_log, iterations=3, max_px=4.0, damp=0.9,
                      min_overlap=400, use_flow=True, use_limb=True, w_limb=3.0, lam=0.5, step=None):
    """Returns ((T, 6) frame_xf in FULL-resolution output px, info) or (None, info)."""
    T = strips.shape[0]
    P = _Projector(strips, ets, pointing, r_out, cfg, step)
    f, W, H = P.f, P.W, P.H
    max_out = max_px / max(_scale_px(cfg, lens), 1e-6)
    xf = np.zeros((T, 6))
    info = {"iterations": [], "limb": None}
    history = []                                                   # (score, xf) of every evaluated state
    n_it = max(1, iterations)
    for it in range(n_it + 1):                                      # the last pass only evaluates the final state
        small = xf / f
        tot_n = np.zeros(W * H); tot_d = np.zeros(W * H); crops = []
        for t in range(T):                                          # every frame is projected ONCE per iteration
            n, d = P.frame(t, small[t])
            nz = np.nonzero(d.reshape(H, W) > 0)
            if nz[0].size:
                bb = (nz[0].min(), nz[0].max() + 1, nz[1].min(), nz[1].max() + 1)
                crops.append((bb, n.reshape(H, W)[bb[0]:bb[1], bb[2]:bb[3]].astype(np.float32).copy(),
                              d.reshape(H, W)[bb[0]:bb[1], bb[2]:bb[3]].astype(np.float32).copy()))
            else:
                crops.append((None, None, None))
            tot_n += n; tot_d += d
        mos = np.where(tot_d > 0, tot_n / np.maximum(tot_d, 1e-12), 0.0).reshape(H, W)
        vals = mos[tot_d.reshape(H, W) > 0.3]
        thr = 0.5 * (np.percentile(vals, 5) + np.percentile(vals, 99)) if vals.size else 0.0
        # Otsu-like level on the covered mosaic is more robust than a fixed percentile midpoint
        if vals.size:
            v8 = np.clip(255 * (vals - vals.min()) / max(np.ptp(vals), 1e-9), 0, 255).astype(np.uint8)
            t8, _ = cv2.threshold(v8.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thr = vals.min() + t8 / 255.0 * np.ptp(vals)
        frames = []
        for t in range(T):
            bb, nc, dc = crops[t]
            n = np.zeros((H, W)); d = np.zeros((H, W))
            if bb is not None:
                n[bb[0]:bb[1], bb[2]:bb[3]] = nc; d[bb[0]:bb[1], bb[2]:bb[3]] = dc
            n, d = n.ravel(), d.ravel()
            dl, nl = tot_d - d, tot_n - n
            with np.errstate(invalid="ignore", divide="ignore"):
                a = np.where(d > 0, n / d, 0.0).reshape(H, W).astype(np.float32)
                b = np.where(dl > 0, nl / dl, 0.0).reshape(H, W).astype(np.float32)
            frames.append((a, d.reshape(H, W) > 0.3, b, dl.reshape(H, W) > 0.3))
        # ---- limb: pooled points -> robust ellipse
        ell = None; lpts = []
        if use_limb:
            lpts = [_limb_points(a, ma, thr) for a, ma, b, mb in frames]
            pool = np.concatenate([p for p in lpts if len(p)]) if any(len(p) for p in lpts) else np.zeros((0, 2))
            if len(pool) > 3000:
                pool = pool[np.random.default_rng(1).choice(len(pool), 3000, replace=False)]
            ell = _ellipse_ransac(pool) if len(pool) else None
            if ell is None:
                log("jitter: limb not found (no lit limb against sky); using flow only")
        upd = np.zeros((T, 6)); ok = np.zeros(T, bool); nlimb = 0; res_limb = []; sc_num = 0.0; sc_den = 0.0
        for t, (a, ma, b, mb) in enumerate(frames):
            m = cv2.erode((ma & mb).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            sf = sl = None
            if use_flow and m.sum() >= min_overlap:
                ha = _highpass(a, ma, 4.0, 1.0); hb = _highpass(b, mb, 4.0, 1.0)
                x_, y_ = ha[m].astype(np.float64), hb[m].astype(np.float64)
                if x_.std() > 0 and y_.std() > 0:                   # lack of leave-one-out agreement for this state
                    sc_num += m.sum() * (1.0 - float(np.corrcoef(x_, y_)[0, 1])); sc_den += m.sum()
                fl = _dis_flow(ha, hb, m)
                tex = cv2.GaussianBlur(np.abs(hb), (0, 0), 3.0)
                ys, xs = np.nonzero(m); sel = np.arange(0, len(ys), 3)
                ys, xs = ys[sel], xs[sel]
                u = fl[ys, xs]; w = tex[ys, xs]
                good = (np.abs(u).max(1) < max_out / f * 6 + 2) & (w > np.percentile(tex[m], 40))
                if good.sum() > 100:
                    ys, xs, u, w = ys[good], xs[good], u[good], w[good]
                    w = w / w.sum()
                    sf = np.stack([(xs - W / 2) / (W / 2), (ys - H / 2) / (H / 2), u[:, 0], u[:, 1], w], 1)
            if ell is not None and len(lpts[t]) >= 20:
                dist, nrm = ellipse_residual(ell, lpts[t])
                inl = np.abs(dist) < 5.0
                res_limb.append(float(np.median(np.abs(dist[inl]))) if inl.any() else np.nan)
                if inl.sum() >= 20:
                    pp = lpts[t][inl]
                    sl = np.stack([(pp[:, 0] - W / 2) / (W / 2), (pp[:, 1] - H / 2) / (H / 2), nrm[inl, 0], nrm[inl, 1],
                                   -dist[inl], np.full(inl.sum(), w_limb / inl.sum())], 1)
                    nlimb += 1
            if sf is None and sl is None:
                continue
            pvec = _solve_frame(sf, sl, W, H, f, lam, w_limb)
            if pvec is None or not np.isfinite(pvec).all():
                continue
            upd[t] = pvec * f; ok[t] = True
        score = sc_num / sc_den if sc_den else np.inf
        history.append((score, xf.copy()))
        if it == n_it:
            break
        if not ok.any():
            log("jitter: no frame had enough overlap/texture/limb; not applied")
            info["applied"] = False
            return None, info
        xf[ok] += damp * upd[ok]
        xf[:, :2] -= np.median(xf[ok, :2], axis=0)
        xf = np.clip(xf, -max_out, max_out)
        rms = float(np.sqrt(np.mean(upd[ok, :2] ** 2)))
        lr = float(np.nanmedian(res_limb)) * f if res_limb and np.isfinite(res_limb).any() else None
        info["iterations"].append({"frames_used": int(ok.sum()), "update_rms_px": rms, "limb_frames": nlimb,
                                   "limb_median_residual_px": lr})
        if ell is not None:
            info["limb"] = {"center": ell[0], "axes": ell[1], "angle": ell[2]}
        log(f"jitter iteration {it + 1}: {ok.sum()}/{T} frames, mismatch {score:.4f}, update rms {rms:.2f} px, limb frames {nlimb}"
            + (f", limb residual {lr:.2f} px" if lr is not None else "") + " (full-res output px)")
        if rms < 0.05 * f:                                           # converged: the evaluated state is already the answer
            break
    # keep the best state seen: never return a correction that agrees with the other frames worse than none at all
    scores = [h[0] for h in history]
    k = int(np.argmin(scores))
    info["scores"] = [float(x) for x in scores]
    # With the parallax correction the geometry explains what moves between strips; a tiny gain of the score is then noise, and applying
    # per-frame shifts on the strength of it pulls the colour channels apart
    need = cfg.jitter_min_gain if hasattr(pointing, "reproject") else 0.0
    if k == 0 or not np.isfinite(scores[k]) or scores[k] > scores[0] * (1.0 - need):
        log(f"jitter: no state agreed better than the uncorrected one (mismatch {scores[0]:.4f}); not applied")
        info["applied"] = False
        return None, info
    xf = history[k][1]
    log(f"jitter: using state {k} (mismatch {scores[0]:.4f} -> {scores[k]:.4f})")
    info["applied"] = True
    info["xf"] = xf.copy()
    info["rms_shift_px"] = float(np.sqrt(np.mean(xf[:, :2] ** 2)))
    return xf, info
