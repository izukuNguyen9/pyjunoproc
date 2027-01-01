"""Command line: `pyjunoproc process ...`, `pyjunoproc mosaic ...`, `pyjunoproc kernels META.json` and the single-stage commands.
Only the options users normally need are flags (see options.py); everything else is a Config field, settable with --config.
stdout carries results only (output file paths); progress, warnings and errors go to stderr. Exit code 0 = success, 1 = failure, 2 = usage error."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import fields

from . import __version__
from .config import Config


def _positive_int(text):
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not an integer")
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


def _fov(text):
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")
    if not 0 < v <= 360:
        raise argparse.ArgumentTypeError("must be in (0, 360] degrees")
    return v


def _non_negative_float(text):
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _angle(text):
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number")


# option field -> validating argparse type (range checks happen at parse time)
VALIDATORS = {"width": _positive_int, "height": _positive_int, "fov": _fov, "pitch": _angle, "yaw": _angle, "roll": _angle}


class _Help(argparse.RawDescriptionHelpFormatter):
    """Compact help: one line per option, `PATH...` for lists."""

    def __init__(self, prog, position=30):
        super().__init__(prog, max_help_position=position, width=100)

    def _format_args(self, action, default_metavar):
        if action.nargs in ("+", "*"):
            return self._metavar_formatter(action, default_metavar)(1)[0] + "..."
        return super()._format_args(action, default_metavar)


def _formatter(position):
    return lambda prog: _Help(prog, position)


def _add_config_options(pr, only=None, help_for=None):
    """Every row of options.OPTIONS (or the rows named in `only`) becomes one flag; booleans are plain switches.
    `help_for` replaces the help text of single options (e.g. for a command where it reads differently)."""
    from .options import OPTIONS
    types = {f.name: f.type for f in fields(Config)}
    for name, short, metavar, text in OPTIONS:
        if only is not None and name not in only:
            continue
        names = ["-" + short, "--" + name.replace("_", "-")]
        text = (help_for or {}).get(name, text).replace("%", "%%")
        if types[name] is bool:
            pr.add_argument(*names, action="store_const", const=True, default=None, help=text)
        elif name in Config.CHOICES:
            pr.add_argument(*names, choices=Config.CHOICES[name], default=None, metavar=metavar, help=text)
        else:
            pr.add_argument(*names, type=VALIDATORS.get(name, types[name]), default=None, metavar=metavar, help=text)


def _add_io_options(pr, output_help):
    """-i -m -o --search-dir --config -v: the options shared by `process` and `mosaic`."""
    pr.add_argument("-i", "--inputs", nargs="+", metavar="PATH", help="Raw *-raw.png files and/or folders that contain them.")
    pr.add_argument("-m", "--metadata", nargs="+", metavar="PATH", help="*-Metadata.json files and/or folders (found automatically if omitted).")
    pr.add_argument("-o", "--output", metavar="DIR", help=output_help)
    pr.add_argument("--search-dir", default=".", metavar="DIR", help="Folder searched when -i is omitted.")
    pr.add_argument("--config", metavar="FILE", help="JSON file with option values; command-line flags override it.")
    pr.add_argument("-v", "--verbose", action="store_true", default=None, help="Print progress and stage timings.")


def _add_colour_options(pr):
    pr.add_argument("-d", "--decorrelated", action="store_true", help="Decorrelated per-band stretch.")


def build_parser():
    p = argparse.ArgumentParser(prog="pyjunoproc", allow_abbrev=False, formatter_class=_formatter(26),
                                description="JunoCam image processing (Python port of kmgill/junocam_processing).",
                                epilog="Use 'pyjunoproc COMMAND -h' for the options of a command.")
    p.add_argument("-v", "--verbose", dest="verbose_top", action="store_true", help="Print progress (same as -v after the command).")
    p.add_argument("--version", action="version", version=f"pyjunoproc {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    pr = sub.add_parser("process", allow_abbrev=False, help="raw images -> projected RGB image", formatter_class=_formatter(30),
                        usage="pyjunoproc process [-i PATH...] [-m PATH...] [-o DIR] [options]",
                        description="Project JunoCam raw images (<name>-raw.png with <name>-Metadata.json).\n"
                                    "Each result is written as <name>-processed.tiff and its path is printed.")
    _add_io_options(pr, "Output folder (next to each raw file if omitted).")
    _add_config_options(pr, only=("kernel_dir", "predicted"))
    _add_colour_options(pr)
    _add_config_options(pr, only=("fast", "lens", "fov", "width", "height", "grid", "pitch", "yaw", "roll"))

    mo = sub.add_parser("mosaic", allow_abbrev=False, help="several images of one perijove -> one map", formatter_class=_formatter(30),
                        usage="pyjunoproc mosaic [-i PATH...] [-m PATH...] [-o DIR] [options]",
                        description="Combine several images of one perijove into one map (flat, or polar stereographic near a pole), or with -l fisheye\n"
                                    "into one view that needs no map projection (any target).\n"
                                    "The result is written as PJ<n>-mosaic.tiff and its path is printed.")
    _add_io_options(mo, "Output folder (next to the first raw file if omitted).")
    _add_config_options(mo, only=("kernel_dir", "predicted"))
    _add_colour_options(mo)
    mo.add_argument("-a", "--all", dest="all_data", action="store_true",
                    help="Use everything the images hold, including smeared data near the limb and the poles.")
    _add_config_options(mo, only=("lens", "fov", "width", "height", "grid"),
                        help_for={"lens": "cylindrical (a map, the default) or fisheye (one common view, no map projection).",
                                  "fov": "With -l fisheye: field of view of the common view in degrees (fitted if omitted).",
                                  "width": "Longer side of the map in pixels (with -l fisheye: width of the view).",
                                  "height": "With a map: same as -w (the larger of the two is used). With -l fisheye: height of the view."})

    def stage(name, help_):
        sp_ = sub.add_parser(name, allow_abbrev=False, help=help_, formatter_class=_formatter(26))
        sp_.add_argument("-i", "--input", required=True, metavar="FILE", help="Input image.")
        sp_.add_argument("-o", "--output", required=True, metavar="FILE", help="Output image.")
        sp_.add_argument("-v", "--verbose", action="store_true", help="Print progress.")
        return sp_
    d = stage("decompand", "decompand a raw image"); d.add_argument("--mode", default="SQROOT", metavar="MODE", help="Companding mode.")
    c = stage("calibrate", "dark + flat correction")
    c.add_argument("--dark-scale", type=_non_negative_float, default=1.0 / 65535.0, metavar="X", help="Scale applied to the dark frame.")
    stage("infill", "blemish infill")
    h = stage("hpc", "hot pixel correction")
    h.add_argument("-t", "--threshold", type=_non_negative_float, default=2.0, metavar="X", help="Detection threshold.")
    h.add_argument("-w", "--window", type=_positive_int, default=5, metavar="PX", help="Window size in pixels.")
    h.add_argument("--replace", default="mean", choices=["mean", "median"], help="Replacement statistic.")
    wt = stage("weights", "per-channel weights")
    wt.add_argument("-r", "--red", type=_non_negative_float, default=1.0, metavar="X", help="Red weight.")
    wt.add_argument("-g", "--green", type=_non_negative_float, default=1.0, metavar="X", help="Green weight.")
    wt.add_argument("-b", "--blue", type=_non_negative_float, default=1.0, metavar="X", help="Blue weight.")
    tc = sub.add_parser("triplet-count", allow_abbrev=False, help="count the RGB strip triplets in a raw image", formatter_class=_formatter(26))
    tc.add_argument("-i", "--input", required=True, metavar="FILE", help="Raw image.")
    cm = sub.add_parser("center-of-mass", allow_abbrev=False, help="centre bright objects (writes <input>-com.png)", formatter_class=_formatter(26))
    cm.add_argument("-i", "--inputs", nargs="+", required=True, metavar="FILE", help="Images to centre.")
    cm.add_argument("-t", "--threshold", type=_non_negative_float, default=100.0, metavar="X", help="Brightness threshold.")
    cm.add_argument("-v", "--verbose", action="store_true", help="Print progress.")

    kp = sub.add_parser("kernels", allow_abbrev=False, help="find or download the NAIF kernels for a frame", formatter_class=_formatter(26))
    kp.add_argument("meta", metavar="META", help="*-Metadata.json of the frame.")
    kp.add_argument("--kernel-dir", default="kernels", metavar="DIR", help="Folder for the kernels.")
    kp.add_argument("--predicted", action="store_true", help="Use predicted pointing.")
    return p


def _err(message):
    print(f"error: {message}", file=sys.stderr)
    return 1


def _say(*args):
    print(*args, file=sys.stderr)


def _out_path(raw, output):
    name = os.path.splitext(os.path.basename(raw))[0] + "-processed.tiff"
    if not output:
        return os.path.join(os.path.dirname(raw), name)
    os.makedirs(output, exist_ok=True)
    return os.path.join(output, name)


def _discover(search_dir):
    """Raw images with their metadata found under `search_dir`; reports the images left out. None on error."""
    from .discover import discover
    skipped = []
    try:
        jobs = discover(search_dir, skipped)
    except (FileNotFoundError, ValueError) as e:
        _err(e)
        return None
    _say(f"Found {len(jobs)} image(s) under {os.path.abspath(search_dir)}")
    if skipped:
        _say(f"WARNING: no metadata names {len(skipped)} raw image(s), left out: " + ", ".join(os.path.basename(r) for r in skipped[:5])
             + (" ..." if len(skipped) > 5 else "") + " (give them with -i and -m)")
    return jobs


def _cmd_kernels(a):
    from .kernels import resolve
    from .metadata import load_metadata
    try:
        md = load_metadata(a.meta)
        plan = resolve(md.start_time, md.stop_time, a.kernel_dir, a.predicted, True, True)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        return _err(e)
    print("\n".join(plan.base + plan.cks))
    _say(f"CK: {plan.ck_kind}")
    for n in plan.notes:
        _say("NOTE:", n)
    return 0


def _config_from_args(a):
    cfg = Config.from_json(a.config) if a.config else Config()
    for f in fields(Config):
        v = getattr(a, f.name, None)
        if v is not None:
            setattr(cfg, f.name, v)
    if getattr(a, "width", None) is not None or getattr(a, "height", None) is not None:
        cfg.map_size_given = True
    if getattr(a, "decorrelated", False):
        cfg.stretch = "decorrelated"
    return cfg.validate()


def _cmd_process(a):
    try:
        cfg = _config_from_args(a)
    except (KeyError, ValueError, OSError) as e:
        return _err(e)

    if a.inputs:
        from .discover import collect
        try:
            jobs = collect(a.inputs, a.metadata)
        except (FileNotFoundError, ValueError) as e:
            return _err(e)
        _say(f"Using {len(jobs)} image(s)")
    else:
        jobs = _discover(a.search_dir)
        if jobs is None:
            return 1

    from .diagnostics import channel_shift
    from .pipeline import process_image
    failed = 0
    for raw, meta in jobs:
        try:
            out = _out_path(raw, a.output)
            res = process_image(raw, meta, cfg, out_path=out)
        except Exception as e:                                   # report it, keep going with the other images, exit non-zero at the end
            failed += 1
            print(f"error: {os.path.basename(raw)}: {e}", file=sys.stderr)
            continue
        print(out)
        s = channel_shift(res.linear, res.coverage)
        col = res.info.get("color")
        if col and col.get("note"):
            _say(f"  colour: {col['mode']} - {col['note']}")
        al = res.info.get("align", {})
        if al.get("applied"):
            _say(f"  aligned channels: R offset ({al['shift_red'][0]:+.2f},{al['shift_red'][1]:+.2f}) "
                 f"B offset ({al['shift_blue'][0]:+.2f},{al['shift_blue'][1]:+.2f}) px")
        elif al.get("refused"):
            _say(f"  channel alignment not applied: {al['refused']}")
        _say(f"  channel shift (px, output): R-G dx={s['R-G'][0]:+.2f} dy={s['R-G'][1]:+.2f}"
             f" | B-G dx={s['B-G'][0]:+.2f} dy={s['B-G'][1]:+.2f}  CK={res.info.get('ck_kind', '?')}")
        lc = res.info.get("limb_check")
        if lc and cfg.verbose:
            _say(f"  limb check: channels disagree {100 * lc['disagree']:.2f}%, visibly coloured {100 * lc['coloured']:.2f}% of {lc['ring_px']} ring px")
        for w_ in res.info.get("warnings", []):
            _say(f"  WARNING: {w_}")
        if cfg.verbose:
            tm = res.info.get("timing")
            if tm:
                _say("  timing (s): " + " | ".join(f"{k} {v}" for k, v in tm.items()))
    return 1 if failed else 0


def _cmd_mosaic(a):
    try:
        cfg = _config_from_args(a)
    except (KeyError, ValueError, OSError) as e:
        return _err(e)
    if a.inputs:
        from .discover import collect
        try:
            jobs = collect(a.inputs, a.metadata)
        except (FileNotFoundError, ValueError) as e:
            return _err(e)
        _say(f"Using {len(jobs)} image(s)")
    else:
        jobs = _discover(a.search_dir)
        if jobs is None:
            return 1
    if not jobs:
        return _err("no images to combine")
    cfg.verbose = True if cfg.verbose else False
    if a.all_data:
        cfg.all_data = True
    from .mosaic import build_mosaic
    log = _say if cfg.verbose else (lambda *x: None)
    try:
        res = build_mosaic(jobs, cfg, log=log, view=(a.lens == "fisheye"))
    except Exception as e:
        return _err(e)
    import cv2
    first = jobs[0][0]
    name = (f"PJ{res.info['pj']}" if res.info.get("pj") is not None else os.path.splitext(os.path.basename(first))[0]) + "-mosaic.tiff"
    outdir = a.output or os.path.dirname(first) or "."
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, name)
    if not cv2.imwrite(out, res.image[..., ::-1]):
        return _err(f"could not write {out}")
    print(out)
    ext = res.info["map"]
    if ext.get("proj") == "view":
        _say(f"  {res.info['images']} image(s), one common view (no map projection), field of view {ext['fov_deg']:.1f} deg, {ext['deg_per_px']:.4f} deg/px")
    elif ext.get("proj") == "polar":
        _say(f"  {res.info['images']} image(s), polar stereographic ({'north' if ext['pole'] > 0 else 'south'} pole), {ext['deg_per_px']:.4f} deg/px")
    else:
        _say(f"  {res.info['images']} image(s), east longitude {ext['lon'][0]:.1f}..{ext['lon'][1]:.1f}, latitude {ext['lat'][0]:.1f}..{ext['lat'][1]:.1f}, "
             f"{ext['deg_per_px']:.4f} deg/px")
    for w_ in res.info["warnings"]:
        _say(f"  WARNING: {w_}")
    return 0


def _cmd_stage(a):
    from . import stages
    say = _say if getattr(a, "verbose", False) else (lambda *x: None)
    if a.cmd == "decompand":
        say(f"decompand {a.input}"); print(stages.decompand_image(a.input, a.output, a.mode))
    elif a.cmd == "calibrate":
        print(stages.calibrate_image(a.input, a.output, a.dark_scale))
    elif a.cmd == "infill":
        print(stages.infill_image(a.input, a.output))
    elif a.cmd == "hpc":
        print(stages.hpc_image(a.input, a.output, a.window, a.threshold, a.replace))
    elif a.cmd == "weights":
        print(stages.weights_image(a.input, a.output, a.red, a.green, a.blue))
    elif a.cmd == "triplet-count":
        print(stages.triplet_count(a.input))
    elif a.cmd == "center-of-mass":
        for f in a.inputs:
            out, (dx, dy) = stages.center_of_mass(f, a.threshold)
            say(f"{f}: shift dx={dx:+.2f} dy={dy:+.2f}"); print(out)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point: returns the process exit code (0 success, 1 failure; argparse itself exits with 2 on a usage error)."""
    a = build_parser().parse_args(argv)
    if a.verbose_top:                                           # `pyjunoproc -v COMMAND` and `pyjunoproc COMMAND -v` are the same
        a.verbose = True
    if a.cmd == "kernels":
        return _cmd_kernels(a)
    if a.cmd == "process":
        return _cmd_process(a)
    if a.cmd == "mosaic":
        return _cmd_mosaic(a)
    try:
        return _cmd_stage(a)
    except Exception as e:
        return _err(e)


if __name__ == "__main__":
    sys.exit(main())
