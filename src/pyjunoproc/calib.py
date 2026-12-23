"""Dark / flat / blemish-mask loading and the dark+flat correction used by kmgill's Strip::apply_darknoise."""
import os
from functools import lru_cache
import numpy as np
from PIL import Image

from .inpaint import inpaint, make_plan, apply_plan

DATA = os.path.join(os.path.dirname(__file__), "data")
FILES = {  # channel -> (dark, flat, mask); same assignment as config.toml
    "blue":  ("junocam_dark_pj28_v1_blue.tif",  "junocam_rgb_flatfield_v3_0.png", "junocam_inpaint_mask_pj32_v1_blue.png"),
    "green": ("junocam_dark_pj28_v1_green.tif", "junocam_rgb_flatfield_v3_1.png", "junocam_inpaint_mask_pj32_v1_green.png"),
    "red":   ("junocam_dark_pj28_v1_red.tif",   "junocam_rgb_flatfield_v3_2.png", "junocam_inpaint_mask_pj32_v1_red.png"),
}


def _load(name):
    return np.array(Image.open(os.path.join(DATA, name))).astype(np.float64)


@lru_cache(maxsize=None)
def mask(channel):
    return _load(FILES[channel][2])


@lru_cache(maxsize=None)
def dark(channel):
    return inpaint(_load(FILES[channel][0]), mask(channel))   # raw 16-bit values, like kmgill


@lru_cache(maxsize=None)
def flat(channel):
    return inpaint(_load(FILES[channel][1]), mask(channel))


def apply_dark_flat(strip, channel, dark_scale=1.0 / 65535.0):
    d = dark(channel) * dark_scale
    f = flat(channel) / 65535.0
    mean_flat = (f - d).mean()
    return ((strip - d) * mean_flat / f).astype(np.float32)


def apply_infill(strip, channel):
    return inpaint(strip.astype(np.float64), mask(channel)).astype(np.float32)


@lru_cache(maxsize=None)
def plan(channel):
    return make_plan(mask(channel))


def apply_dark_flat_stack(stack, channel, dark_scale=1.0 / 65535.0):
    """stack (T,H,W): same arithmetic as apply_dark_flat, vectorised over T."""
    d = dark(channel) * dark_scale
    f = flat(channel) / 65535.0
    mean_flat = (f - d).mean()
    return ((stack - d) * mean_flat / f).astype(np.float32)


def apply_infill_stack(stack, channel):
    return apply_plan(stack, plan(channel), mask(channel) == 0).astype(np.float32)
