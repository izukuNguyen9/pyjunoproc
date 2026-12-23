"""Channel alignment for the raw view of a long exposure.

With a saturated day side the earlier alignment stages have little to hold on to, and surface detail can stay several pixels apart
between the channels. Here R and B are bent onto G by a dense flow, trusted only at textured, unsaturated places where the flow
agrees with itself in both directions, and spread smoothly from those."""
import cv2
import numpy as np


def _detail(v, sigma=14.0):
    return cv2.GaussianBlur(v, (0, 0), 1.5) - cv2.GaussianBlur(v, (0, 0), sigma)


def _even(v):
    d = _detail(v)
    spread = np.sqrt(cv2.GaussianBlur(d * d, (0, 0), 25))
    return np.clip(128 + d / (spread + 1.5) * 45, 0, 255).astype(np.uint8)


def _flow(mov, ref, max_px):
    """(H, W, 2) flow that takes `mov` onto `ref` (both 0..255), and the share of pixels it was measured on."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setVariationalRefinementIterations(10)
    dis.setPatchSize(16)
    dis.setPatchStride(6)
    a, b = _even(ref), _even(mov)
    there, back = dis.calc(a, b, None), dis.calc(b, a, None)
    H, W = ref.shape
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    back = cv2.remap(back, X + there[..., 0], Y + there[..., 1], cv2.INTER_LINEAR)
    texture = np.sqrt(cv2.GaussianBlur(_detail(ref) ** 2, (0, 0), 12))
    good = ((texture > 1.2) & (ref < 236) & (np.linalg.norm(there + back, axis=2) < 1.0)
            & (np.linalg.norm(there, axis=2) < max_px)).astype(np.float32)
    out = np.zeros_like(there)
    for s in (200.0, 60.0, 18.0):                          # coarse to fine: far from any measurement the wide average holds
        weight = cv2.GaussianBlur(good, (0, 0), s)
        mean = cv2.GaussianBlur(there * good[..., None], (0, 0), s) / np.maximum(weight, 1e-6)[..., None]
        t = np.clip(weight / 0.15, 0, 1)[..., None]
        out = out * (1 - t) + mean * t
    return out, float(good.mean())


def align_raw(img, log=None, max_px=16.0, passes=2):
    """img (H, W, 3) RGB, uint16, companded brightness. Returns it with R and B moved onto G."""
    scaled = img.astype(np.float32) / 257.0
    H, W = img.shape[:2]
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out = img.copy()
    for c, name in ((0, "R"), (2, "B")):
        total = np.zeros((H, W, 2), np.float32)
        moved = scaled[..., c]
        for _ in range(passes):
            step, share = _flow(moved, scaled[..., 1], max_px)
            if share < 0.005:                              # nothing to hold on to
                break
            total += step
            moved = cv2.remap(scaled[..., c], X + total[..., 0], Y + total[..., 1], cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        if total.any():
            out[..., c] = cv2.remap(img[..., c], X + total[..., 0], Y + total[..., 1], cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
            if log:
                log(f"raw view: {name} moved onto G (median {float(np.median(np.linalg.norm(total, axis=2))):.1f} px)")
    return out


def clean_edge(img, level=0.45, inner=41, outer=21):
    """At the outline of the lit body the channels saturate and bloom differently, which leaves a thin coloured rim. Pixels in that band
    keep their own brightness and take the colour found just inside it. img (H, W, 3) uint16 RGB."""
    f = img.astype(np.float32) / 65535.0
    y = f @ np.array([0.3, 0.59, 0.11], np.float32)
    body = cv2.morphologyEx((f.max(axis=2) > level).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    inside = cv2.erode(body, np.ones((inner, inner), np.uint8))
    band = cv2.dilate(body, np.ones((outer, outer), np.uint8)) - inside
    core = inside.astype(np.float32)
    weight = cv2.GaussianBlur(core, (0, 0), 12.0)
    mean = cv2.GaussianBlur(f * core[..., None], (0, 0), 12.0) / np.maximum(weight, 1e-6)[..., None]
    mean_y = mean @ np.array([0.3, 0.59, 0.11], np.float32)
    painted = mean * (y / np.maximum(mean_y, 1e-6))[..., None]
    soft = cv2.GaussianBlur(band.astype(np.float32), (0, 0), 1.0) * (weight > 0.02)
    out = f * (1 - soft[..., None]) + painted * soft[..., None]
    return (np.clip(out, 0, 1) * 65535.0 + 0.5).astype(np.uint16)


def white_balance(img, strength, log=None):
    """Move the typical colour of the unsaturated lit surface part of the way (`strength`, 0..1) to grey, keeping its brightness."""
    f = img.astype(np.float32) / 65535.0
    lit = (f.max(axis=2) < 0.95) & (f[..., 1] > 0.35)
    if strength <= 0 or lit.sum() < 1000:
        return img
    typical = np.maximum(np.median(f[lit], axis=0), 1e-6)
    luma = np.array([0.3, 0.59, 0.11], np.float32)
    warm = float(np.sqrt(typical[0] * typical[1]))          # red and green share one gain: only the lack of blue is balanced,
    pair = np.array([warm, warm, typical[2]], np.float32)   # so the hue between them (Io's yellows and oranges) is not bent
    gain = (float(typical @ luma) / pair) ** strength
    gain *= float(typical @ luma) / float((typical * gain) @ luma)
    if log:
        log(f"raw view: white balance gains R {gain[0]:.3f} G {gain[1]:.3f} B {gain[2]:.3f}")
    out = np.clip(f * gain, 0, 1)
    # where the data are at the top of the range there is no colour left to balance: show it as neutral, not tinted by the gains
    top = (_ramp(f[..., 1], 0.82, 0.96) * _ramp(f[..., 2], 0.55, 0.80))[..., None]
    white = (f @ luma)[..., None]
    out = out * (1 - top) + white * top
    # charge bleed has next to no blue: it is a trace of the sensor, not a colour of the scene, and stays as recorded
    bleed = (1 - _ramp(f[..., 2] / np.maximum(f.max(axis=2), 1e-6), 0.15, 0.40))[..., None] * _ramp(f.max(axis=2), 0.3, 0.6)[..., None]
    out = out * (1 - bleed) + f * bleed
    return (out * 65535.0 + 0.5).astype(np.uint16)


def _ramp(v, low, high):
    t = np.clip((v - low) / (high - low), 0.0, 1.0)
    return t * t * (3 - 2 * t)
