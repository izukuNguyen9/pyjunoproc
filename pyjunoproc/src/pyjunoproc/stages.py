"""Stand-alone stages (kmgill sub-commands decompand / calibrate / infill / hpc / weights / triplet-count /
center-of-mass). Each loads an image, applies one step to every 128-row strip, and writes the re-assembled image
normalised to 0..65535 (16-bit PNG), exactly like the Rust tools."""
import os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from . import calib
from .hpc import hot_pixel_correct
from .ilt import decompand
from .pipeline import NAMES, split_triplets


def load_gray(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No such file: {path}")
    a = np.array(Image.open(path))
    if a.ndim == 3:
        a = a[..., 0]
    return a.astype(np.float32)


def _check(a):
    if a.shape[0] % 384:
        raise ValueError(f"height {a.shape[0]} is not a multiple of 384 (3 strips x 128 rows)")


def save_assembled(strips, out):
    import cv2
    t, _, h, w = strips.shape
    a = strips.reshape(t * 3 * h, w).astype(np.float64)
    lo, hi = a.min(), a.max()
    a = (a - lo) / (hi - lo) * 65535.0 if hi > lo else np.zeros_like(a)
    cv2.imwrite(out, np.clip(np.rint(a), 0, 65535).astype(np.uint16))
    return out


def _per_strip(a, fn):
    _check(a)
    s = split_triplets(a).copy()
    for t in range(s.shape[0]):
        for k, nm in enumerate(NAMES):
            s[t, k] = fn(s[t, k], nm)
    return s


def decompand_image(inp, out, mode="SQROOT"):
    a = load_gray(inp)
    _check(a)
    return save_assembled(split_triplets(decompand(a.astype(np.uint8), mode)), out)


def calibrate_image(inp, out, dark_scale=1.0 / 65535.0):
    return save_assembled(_per_strip(load_gray(inp), lambda s, nm: calib.apply_dark_flat(s, nm, dark_scale)), out)


def infill_image(inp, out):
    return save_assembled(_per_strip(load_gray(inp), lambda s, nm: calib.apply_infill(s, nm)), out)


def hpc_image(inp, out, window=5, threshold=2.0, replace="mean"):
    return save_assembled(_per_strip(load_gray(inp), lambda s, nm: hot_pixel_correct(s, window, threshold, replace)[0]), out)


def weights_image(inp, out, red=1.0, green=1.0, blue=1.0):
    w = {"red": red, "green": green, "blue": blue}
    return save_assembled(_per_strip(load_gray(inp), lambda s, nm: s * w[nm]), out)


def triplet_count(inp):
    a = load_gray(inp)
    _check(a)
    return a.shape[0] // 384


def center_of_mass(inp, threshold=100.0):
    """Shift the image so the centre of mass of band-0 pixels >= threshold sits at the image centre.
    Bilinear sub-pixel shift (kmgill: shift_interpolated). Output: <input>-com.png, same bit depth."""
    import cv2
    if not os.path.exists(inp):
        raise FileNotFoundError(f"No such file: {inp}")
    img = cv2.imread(inp, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Cannot read image: {inp}")
    band0 = img if img.ndim == 2 else img[..., 0]
    ys, xs = np.nonzero(band0 >= threshold)
    h, w = band0.shape
    dx = dy = 0.0
    if xs.size:
        dx, dy = w / 2.0 - xs.mean(), h / 2.0 - ys.mean()
    shifted = np.empty_like(img, dtype=np.float32)
    if img.ndim == 2:
        shifted[:] = ndi.shift(img.astype(np.float32), (dy, dx), order=1, mode="constant", cval=0.0)
    else:
        for c in range(img.shape[2]):
            shifted[..., c] = ndi.shift(img[..., c].astype(np.float32), (dy, dx), order=1, mode="constant", cval=0.0)
    out = os.path.splitext(inp)[0] + "-com.png"
    info = np.iinfo(img.dtype)
    cv2.imwrite(out, np.clip(np.rint(shifted), info.min, info.max).astype(img.dtype))
    return out, (dx, dy)
