"""Objective checks for colour misregistration (no eyeballing)."""
import numpy as np
import cv2
from scipy import ndimage as ndi


def _prep(a):
    a = a.astype(np.float32)
    return ndi.gaussian_filter(a, 1.0) - ndi.gaussian_filter(a, 6.0)   # band-pass: edges, not brightness


def channel_shift(linear, coverage=None, ref="green"):
    """Sub-pixel shift (dx, dy, response) of R and B relative to G in OUTPUT pixels, by phase correlation.
    linear: (3,H,W) [R,G,B]. A well registered result gives |shift| << 1 px with response close to 1."""
    r, g, b = linear
    if coverage is not None:
        ys, xs = np.nonzero(coverage)
        if ys.size == 0:
            raise ValueError("empty coverage")
        sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        r, g, b = r[sl], g[sl], b[sl]
    win = cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
    res = {}
    for name, ch in (("R-G", r), ("B-G", b)):
        (dx, dy), resp = cv2.phaseCorrelate(_prep(g), _prep(ch), win)
        res[name] = (float(dx), float(dy), float(resp))
    return res
