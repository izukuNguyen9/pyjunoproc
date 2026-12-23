"""Command-line options of `pyjunoproc process`.

Only the options a user normally needs are exposed; the built-in behaviour is the best-performing setting, so most runs need none of them.
One row per option: (Config field, short flag, metavar, help text). Short flags are single, case-sensitive letters.
Everything else (registration steps, fine-tuning, colour modes other than the per-perijove table) remains a field of `pyjunoproc.Config` and can be set in a `--config` JSON file.
"""

RESERVED = {"h": "help", "i": "inputs", "m": "metadata", "o": "output", "v": "verbose", "d": "decorrelated"}

OPTIONS = [
    ("grid", "g", None, "Draw a latitude / longitude grid: axes around a map, or lines following the body in a fisheye view."),
    ("kernel_dir", "k", "DIR", "Folder for the NAIF kernels (missing ones are downloaded)."),
    ("predicted", "p", None, "Use predicted instead of reconstructed pointing."),
    ("fast", "F", None, "Quick preview (skips the calibration steps, half resolution)."),
    ("lens", "l", "LENS", "Projection: fisheye or cylindrical."),
    ("fov", "f", "DEG", "Fisheye field of view in degrees (fitted if omitted)."),
    ("width", "w", "PX", "Output width in pixels."),
    ("height", "H", "PX", "Output height in pixels (fisheye frames are always portrait)."),
    ("pitch", "P", "DEG", "Extra pitch in degrees (positive up)."),
    ("yaw", "y", "DEG", "Extra yaw in degrees (positive right)."),
    ("roll", "r", "DEG", "Extra roll in degrees."),
]

# argument types for fields whose dataclass annotation is not directly usable by argparse
TYPES = {"fov": float}

