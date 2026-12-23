"""Hot pixel correction (vectorised). Same rule as sciimg::hotpixel: window (default 5x5, clipped at the
strip border) mean/std INCLUDING the centre pixel; z = (v-mean)/std; z > threshold => replace.
kmgill replaces with the window mean (comment says median) and leaves the 1-pixel border at 0;
we keep the original border values instead (the border is outside the projected area anyway)."""
import numpy as np
from scipy import ndimage as ndi


def hot_pixel_correct(img, window=5, threshold=2.0, replace="mean"):
    a = np.asarray(img, dtype=np.float64)
    ones = np.ones_like(a)
    k = dict(size=window, mode="constant", cval=0.0)
    cnt = ndi.uniform_filter(ones, **k) * window * window
    s1 = ndi.uniform_filter(a, **k) * window * window
    s2 = ndi.uniform_filter(a * a, **k) * window * window
    mean = s1 / cnt
    var = np.maximum(s2 / cnt - mean * mean, 0.0)
    std = np.sqrt(var)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (a - mean) / std
    hot = z > threshold
    hot[0, :] = hot[-1, :] = False
    hot[:, 0] = hot[:, -1] = False
    out = a.copy()
    if replace == "mean":
        out[hot] = mean[hot]
    elif replace == "median":
        med = ndi.median_filter(a, size=window, mode="nearest")
        out[hot] = med[hot]
    else:
        raise ValueError("replace must be 'mean' or 'median'")
    return out.astype(np.float32), int(hot.sum())


from functools import lru_cache


@lru_cache(maxsize=8)
def _window_count(h, w, window):
    """Number of samples in each (edge-clipped) window; depends only on the strip shape."""
    n = float(window * window)
    return ndi.uniform_filter(np.ones((h, w)), size=window, mode="constant", cval=0.0) * n


def hot_pixel_correct_stack(stack, window=5, threshold=2.0, replace="mean"):
    """(T,H,W) version of hot_pixel_correct, windows never cross strips. Returns (array, n_replaced)."""
    a = np.asarray(stack, dtype=np.float64)
    k = dict(size=(1, window, window), mode="constant", cval=0.0)
    n = float(window * window)
    cnt = _window_count(a.shape[1], a.shape[2], window)[None]
    mean = ndi.uniform_filter(a, **k) * n / cnt
    var = np.maximum(ndi.uniform_filter(a * a, **k) * n / cnt - mean * mean, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (a - mean) / np.sqrt(var)
    hot = z > threshold
    hot[:, 0, :] = hot[:, -1, :] = False
    hot[:, :, 0] = hot[:, :, -1] = False
    out = a.copy()
    if replace == "mean":
        out[hot] = mean[hot]
    elif replace == "median":
        out[hot] = ndi.median_filter(a, size=(1, window, window), mode="nearest")[hot]
    else:
        raise ValueError("replace must be 'mean' or 'median'")
    return out.astype(np.float32), int(hot.sum())
