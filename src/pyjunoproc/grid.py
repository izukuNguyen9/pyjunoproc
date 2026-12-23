"""Latitude / longitude grid of a finished map (`-g`), in the style of the published JunoCam maps.
Flat map: a black frame with the axis labels, thin graticule lines that show only where the map has no data (they run under the image),
ticks and labels of the longitude below the map (System III, west longitude) and the latitude on both sides, the axis titles.
Polar map (pole at the centre of a square canvas): thin lines over the image, labels written small on the lines, no frame."""
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WHITE = 65535
LINE = 40000
STEPS = (0.5, 1, 2, 5, 10, 15, 20, 30, 45, 60, 90)


def nice_step(span, most=8):
    """The smallest round step that gives at most `most` ticks over `span` degrees."""
    for s in STEPS:
        if span / s <= most:
            return float(s)
    return float(STEPS[-1])


def ticks(lo, hi, step):
    first = np.ceil(lo / step - 1e-9) * step
    return [float(v) for v in np.arange(first, hi + 1e-9, step)]


def _label(v):
    return str(int(round(v))) if abs(v - round(v)) < 1e-6 else ("%g" % v)


def _blit(canvas, tile, x0, y0):
    """Add an 8-bit mask `tile` (255 = text) to the canvas as white; the part outside the canvas is cut off."""
    th_, tw_ = tile.shape[:2]
    ya, xa = max(0, y0), max(0, x0)
    yb, xb = min(canvas.shape[0], y0 + th_), min(canvas.shape[1], x0 + tw_)
    if yb <= ya or xb <= xa:
        return
    sub = tile[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.uint32) * 257
    canvas[ya:yb, xa:xb] = np.maximum(canvas[ya:yb, xa:xb], sub[..., None].astype(np.uint16))


@lru_cache(maxsize=None)
def _font(px):
    """A plain sans-serif font (Arial or a metric-compatible one if the system has it, else DejaVu, else Pillow's own)."""
    for name in ("Arial.ttf", "arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default(px)


def _tile(s, scale, th):
    """8-bit mask of the text s; its baseline is at row h + 3 of the tile (h = height of a digit). scale: 1.0 = 21 px tall font."""
    f = _font(max(6, int(round(21 * scale))))
    box = f.getbbox("0123456789")
    h = int(box[3] - box[1]); w = int(np.ceil(f.getlength(s)))
    tile = Image.new("L", (w + 6, h + int(f.getmetrics()[1]) + 6), 0)
    ImageDraw.Draw(tile).text((3, h + 3), s, font=f, fill=255, anchor="ls")
    return np.asarray(tile), w, h


def _text(canvas, s, x, y, scale, th, align="left"):
    """Text with its baseline at y; align = left / center / right about x."""
    tile, w, h = _tile(s, scale, th)
    x0 = {"left": x, "center": x - w // 2, "right": x - w}[align]
    _blit(canvas, tile, int(x0) - 3, int(y) - h - 3)
    return w, h


def _vertical_text(canvas, s, cx, cy, scale, th):
    """Text turned a quarter turn clockwise (reads from the top down), centred on (cx, cy)."""
    tile, _, _ = _tile(s, scale, th)
    tile = cv2.rotate(tile, cv2.ROTATE_90_CLOCKWISE)
    _blit(canvas, tile, int(cx - tile.shape[1] // 2), int(cy - tile.shape[0] // 2))


def _frame(img, cov):
    """Canvas with margins and the geometry of the placement: returns canvas, (left, top), scale, line thickness."""
    H, W = img.shape[:2]
    s = float(np.clip(max(W, H) / 2048.0, 0.6, 2.6))
    ml = int(round(100 * s)); mr = int(round(150 * s)); mt = int(round(34 * s)); mb = int(round(124 * s))
    canvas = np.zeros((H + mt + mb, W + ml + mr, 3), np.uint16)
    return canvas, (ml, mt, mr, mb), s, max(1, int(round(1.3 * s)))


def add_grid(img, cov, ext):
    """img: (H, W, 3) uint16 RGB of a map; cov: its coverage mask; ext: the extent of the map (see pipeline: lon, lat, deg_per_px).
    Returns the image with the grid and the axes around it (larger than the map)."""
    if ext.get("proj") == "polar":
        return _add_polar_grid(img, cov, ext)
    H, W = img.shape[:2]
    canvas, (ml, mt, mr, mb), s, th = _frame(img, cov)
    lon0, lon1 = ext["lon"]; lat0, lat1 = ext["lat"]
    dlon, dlat = (lon1 - lon0) / W, (lat1 - lat0) / H
    fs = 0.85 * s
    ls = max(1, int(round(s)))
    # latitude lines run across the whole canvas (under the data), labels at both ends
    for v in ticks(lat0, lat1, nice_step(lat1 - lat0)):
        y = mt + (lat1 - v) / dlat
        if not (mt <= y < mt + H):
            continue
        yy = int(round(y))
        cv2.line(canvas, (int(0.62 * ml), yy), (ml + W + int(38 * s), yy), (LINE,) * 3, ls, cv2.LINE_AA)
        _text(canvas, _label(v), int(0.55 * ml), yy + int(0.32 * 30 * s), fs, th, "right")
        _text(canvas, _label(v), ml + W + int(45 * s), yy + int(0.32 * 30 * s), fs, th, "left")
    # the map over the lines
    region = canvas[mt:mt + H, ml:ml + W]
    region[cov] = img[cov]
    # longitude: System III is west-positive; ticks and labels under the map
    span = lon1 - lon0
    for v in ticks(360.0 - lon1, 360.0 - lon0, nice_step(span)):          # west longitudes inside the map
        x = ml + ((360.0 - v) - lon0) / dlon                              # east longitude of this west longitude
        if ml <= x < ml + W:
            xx = int(round(x))
            cv2.line(canvas, (xx, mt + H), (xx, mt + H + int(14 * s)), (WHITE,) * 3, ls, cv2.LINE_AA)
            _text(canvas, _label(v % 360.0), xx, mt + H + int(14 * s) + int(34 * s), fs, th, "center")
    _text(canvas, "Longitude (System III)", ml + W // 2, mt + H + int(100 * s), fs, th, "center")
    _vertical_text(canvas, "Latitude (planetographic)", ml + W + mr - int(26 * s), mt + H // 2, fs, th)
    return canvas


def _add_polar_grid(img, cov, ext):
    """Polar map, pole at the centre of the square canvas. As in the published polar maps: thin light lines over the image (circles of
    latitude every few degrees, the meridians of west longitude 0, 90, 180 and 270 as straight lines through the pole) and small labels
    written on them (latitude along the west-longitude-0 line, longitude near the border), no frame."""
    from .geometry import polar_lonlat, polar_xy
    H, W = img.shape[:2]
    pole, lon_ref = int(ext["pole"]), float(ext["lon_ref"])
    x0, x1 = ext["x"]; y0, y1 = ext["y"]
    d = (x1 - x0) / W
    cx, cy = (0.0 - x0) / d, (y1 - 0.0) / d                                  # the pole in pixels
    em = max(10, int(round(W / 190.0)))                                      # label size: about 10 px on a 2000 px map
    scale = em / 21.0
    lw = max(1, int(round(W / 2000.0)))
    lines = np.zeros((H, W), np.uint8)
    text = np.zeros((H, W, 3), np.uint16)
    corner = polar_lonlat(np.array([max(abs(x0), abs(x1))]), np.array([max(abs(y0), abs(y1))]), pole, lon_ref)[1][0]
    colat_max = 90.0 - pole * corner
    step = next((c for c in (1.0, 2.0, 5.0, 10.0, 15.0, 30.0) if colat_max / c <= 6), 30.0)
    # which side of the pole the labels of the latitude go: along the ray of west longitude 0
    ang0 = np.radians(360.0 - lon_ref)                                       # east longitude of west 0, relative to the reference meridian
    ux0, uy0 = np.sin(ang0), pole * np.cos(ang0)
    for k in range(1, int(colat_max // step) + 1):
        lat = pole * (90.0 - k * step)
        if abs(lat) >= 90.0:
            continue
        R = float(np.hypot(*polar_xy(0.0, lat, pole, lon_ref))) / d
        cv2.circle(lines, (int(round(cx)), int(round(cy))), int(round(R)), 255, lw, cv2.LINE_AA)
        tx, ty = cx + R * ux0, cy + R * uy0
        if 0 <= tx < W - 4 * em and 0 <= ty < H:
            _text(text, f"{lat:+g}", int(tx) + 3, int(ty) - 3, scale, lw, "left")
    for west in (0.0, 90.0, 180.0, 270.0):
        a = np.radians((360.0 - west) - lon_ref)
        ux, uy = np.sin(a), pole * np.cos(a)
        far = 2.0 * (W + H)
        cv2.line(lines, (int(round(cx)), int(round(cy))), (int(round(cx + far * ux)), int(round(cy + far * uy))), 255, lw, cv2.LINE_AA)
        t = min([t for t in ((0 - cx) / ux if ux < -1e-9 else None, (W - 1 - cx) / ux if ux > 1e-9 else None,
                              (0 - cy) / uy if uy < -1e-9 else None, (H - 1 - cy) / uy if uy > 1e-9 else None) if t is not None and t > 0] or [0])
        ex, ey = cx + t * ux, cy + t * uy
        label = f"{west:g}"
        if abs(uy) >= abs(ux):                                               # the line leaves through the top or the bottom
            if uy < 0:
                _text(text, label, int(ex) - 4, int(3 * em), scale, lw, "right")
            else:
                _text(text, label, int(ex) + 5, int(H - 3 * em), scale, lw, "left")
        else:                                                                # ... through the left or the right side
            if ux < 0:
                _text(text, label, int(2 * em), int(ey) - 4, scale, lw, "left")
            else:
                _text(text, label, int(W - 2 * em), int(ey) - 4, scale, lw, "right")
    _text(text, "Latitudes are planetographic", int(W - 2 * em), int(H - em), scale, lw, "right")
    alpha = np.maximum(0.7 * lines.astype(np.float32) / 255.0, text[..., 0].astype(np.float32) / 65535.0)[..., None]
    out = img.astype(np.float32) * (1.0 - alpha) + 65535.0 * alpha
    return np.clip(out + 0.5, 0, 65535).astype(np.uint16)
