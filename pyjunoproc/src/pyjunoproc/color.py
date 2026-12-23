"""Colour balance. JunoCam's response has drifted over the mission (images became progressively redder, with a
very large step between PJ57 and PJ58 according to B. Jonsson's perijove-specific multipliers on the Mission Juno
Think Tank), so a single fixed set of weights cannot be right for every perijove.

Three modes (Config.color_mode):
  fixed  red/green/blue_weight (kmgill defaults)
  table  multipliers [r, g, b] for the image's perijove from a JSON file {"58": [1.0, 1.4, 3.1], ...}
  auto   estimated from the image: the bright, well-lit cloud tops are assumed spectrally neutral, the same idea
         Jonsson used (regions that should be roughly white, e.g. STrZ). It is an assumption, not a measurement of
         the instrument; the result is reported in Jonsson's convention (red = 100 %) so it can be compared with
         his published plots."""
import json
import numpy as np


def load_pj_weights(path, pj):
    with open(path) as f:
        table = json.load(f)
    key = str(int(pj)) if str(pj).isdigit() else str(pj)
    if key not in table:
        raise KeyError(f"No colour multipliers for PJ{key} in {path} (have: {sorted(table, key=lambda k: int(k) if k.isdigit() else 0)})")
    r, g, b = table[key]
    return float(r), float(g), float(b)


def estimate_color_weights(linear, coverage, lit_frac=0.25, top_frac=0.30, clip_pct=99.5):
    """linear: (3,H,W) [R,G,B] unweighted; coverage: (H,W) bool. Returns ((r,g,b) with r=1, n_reference_pixels)."""
    lum = linear.mean(axis=0)
    valid = coverage & (lum > 0)
    if valid.sum() < 1000:
        raise ValueError("auto colour: too few valid pixels")
    ref_level = lit_frac * np.percentile(lum[valid], 99)
    disc = valid & (lum > ref_level)
    if disc.sum() < 500:
        raise ValueError("auto colour: no lit disc found")
    lo = np.percentile(lum[disc], 100 * (1 - top_frac))
    hi = np.percentile(lum[disc], clip_pct)
    ref = disc & (lum >= lo) & (lum <= hi)
    med = np.array([np.median(linear[c][ref]) for c in range(3)], dtype=np.float64)
    if (med <= 0).any():
        raise ValueError("auto colour: non-positive channel median")
    return tuple(float(x) for x in med[0] / med), int(ref.sum())


LAST_PJ_PLOTTED = 58     # last perijove on Jonsson's plot; he states the multipliers stay the same afterwards
LAST_PJ = 74             # last perijove of the mission


# ---- bundled per-perijove table digitised from Jonsson's plot (PJ1-58, PJ59-74 equal PJ58) -----------------------------------
def _bundled():
    import os
    with open(os.path.join(os.path.dirname(__file__), "data", "pj_color_factors.json")) as f:
        return json.load(f)


def parse_pj(pj):
    """'32', 'PJ32', 32 -> 32 ; None if there is no number."""
    import re
    m = re.search(r"\d+", str(pj))
    return int(m.group()) if m else None


def bundled_pj_weights(pj):
    """((r, g, b) with r = 1, description) for a perijove covered by the bundled table, else None."""
    n = parse_pj(pj)
    if n is None:
        return None
    t = _bundled()
    if 1 <= n <= 19:
        g, b = t["early_mean"]
        src = "mean of measured PJ1-18"
    elif str(n) in t["fit"]:
        g, b = t["fit"][str(n)]
        src = "Bezier fit"
    elif 52 <= n and str(n) in t["measured"]:
        g, b = t["measured"][str(n)]
        src = "measured point, PJ1-58 plot has no fit"
    elif LAST_PJ_PLOTTED < n <= LAST_PJ:
        g, b = t["measured"][str(LAST_PJ_PLOTTED)]
        src = f"PJ{LAST_PJ_PLOTTED} value: Jonsson found no change after it"
    elif str(n) in t.get("interpolated", {}):
        g, b = t["interpolated"][str(n)]
        src = "no measurement; mean of the neighbouring PJ"
    else:
        return None
    return (1.0, g / 100.0, b / 100.0), f"Jonsson plot, PJ{n}: G {g:.1f}% B {b:.1f}% ({src})"
