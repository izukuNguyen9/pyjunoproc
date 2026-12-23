"""Small image helpers shared by several stages: a Gaussian blur that stays fast for a very large sigma, a way to resample an
image whose data end in a step to zero without a dark rim, and the enlargement of a finished map.

`cv2.GaussianBlur` costs time in proportion to the kernel size, so blurs of tens of pixels on a full-size image dominate the run time.
For a large sigma the result is smooth, so blurring a reduced copy and enlarging it again gives the same field to a small fraction of
a percent of its range, at a fraction of the cost."""
import cv2
import numpy as np
from scipy import ndimage as ndi

FAST_SIGMA = 14.0         # below this the exact blur is cheap and is used as it is
LOW_SIGMA = 5.0           # sigma on the reduced copy


def gblur(img, sigma):
    """Gaussian blur of a 2-D (or up to 4-channel) float array, reflecting at the borders."""
    h, w = img.shape[:2]
    f = int(sigma // LOW_SIGMA)
    if sigma < FAST_SIGMA or f < 2 or min(h, w) // f < 16:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (w // f, h // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def ratio_blur(num, den, sigma, eps=1e-6):
    """Normalised convolution: returns (G*num / max(G*den, eps), G*den) for a Gaussian G.

    `num` is (H, W) or (H, W, C) with C <= 4, `den` is (H, W). For a large sigma the ratio is formed on the reduced copies and only the
    smooth ratio is enlarged, so a tiny `den` near the edge of the support does not amplify the error of an approximate blur."""
    h, w = den.shape[:2]
    f = int(sigma // LOW_SIGMA)
    if sigma < FAST_SIGMA or f < 2 or min(h, w) // f < 16:
        n = cv2.GaussianBlur(num, (0, 0), sigma); d = cv2.GaussianBlur(den, (0, 0), sigma)
        return n / (np.maximum(d, eps)[..., None] if n.ndim == 3 else np.maximum(d, eps)), d
    size = (w // f, h // f)
    n = cv2.GaussianBlur(cv2.resize(num, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / f)
    d = cv2.GaussianBlur(cv2.resize(den, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / f)
    r = n / (np.maximum(d, eps)[..., None] if n.ndim == 3 else np.maximum(d, eps))
    return cv2.resize(r, (w, h), interpolation=cv2.INTER_LINEAR), cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)


def extend_valid(img, valid, reach=8):
    """Copy of `img` in which every pixel outside `valid` and within `reach` px of it takes the value of the nearest valid pixel.
    Resampling an image whose data end in a step (to zero) mixes the data with zeros: the rim gets darker (and, per channel, with
    a different colour) and the cubic kernel rings. Resampling the extended image first avoids both; the mask decides afterwards
    which pixels are still data."""
    valid = np.asarray(valid, bool)
    if valid.all() or not valid.any():
        return img
    dist, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
    near = (~valid) & (dist <= reach)
    out = np.array(img, copy=True)
    out[near] = img[iy[near], ix[near]]
    return out


def enlarge(linear, cov, long_px, smooth=False):
    """Enlarge a (3, H, W) map image and its (H, W) coverage mask so that the longer side has `long_px` pixels (never smaller).
    Returns (linear, cov). The data are enlarged with the bicubic kernel after being extended past their edge (no dark rim, no
    ringing), and the outline of the mask is smoothed before it is enlarged, so that the edge is a clean curve and not blocks.
    smooth=True uses bilinear instead: beside a saturated edge the bicubic kernel digs a black line."""
    H, W = cov.shape
    s = float(long_px) / max(H, W)
    if s < 1.001:
        return linear, cov
    nw, nh = int(round(W * s)), int(round(H * s))
    soft = cv2.GaussianBlur(cov.astype(np.float32), (0, 0), 0.8)
    cov_up = cv2.resize(soft, (nw, nh), interpolation=cv2.INTER_LINEAR) > 0.5
    out = np.empty((linear.shape[0], nh, nw), np.float32)
    for k in range(linear.shape[0]):
        ext = extend_valid(linear[k].astype(np.float32), cov, 4)
        kind = cv2.INTER_LINEAR if smooth else cv2.INTER_CUBIC
        out[k] = np.maximum(cv2.resize(ext, (nw, nh), interpolation=kind), 0.0) * cov_up
    return out, cov_up
