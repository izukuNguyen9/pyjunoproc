"""End-to-end JunoCam raw framelet strip -> projected RGB image."""
from ._log import stderr_log
import time as _time
from dataclasses import dataclass, replace as _replace
import numpy as np
from PIL import Image

from . import calib
from .config import Config
from .geometry import make_lens, output_rotation, FisheyeLens
from .hpc import hot_pixel_correct_stack
from .ilt import TABLES, decompand
from .metadata import load_metadata
from .render import RENDERERS

NAMES = ("blue", "green", "red")


@dataclass
class Result:
    image: np.ndarray          # (H,W,3) uint16 RGB, stretched
    linear: np.ndarray         # (3,H,W) float, [R,G,B], before stretching
    coverage: np.ndarray       # (H,W) bool
    info: dict
    bands: tuple = None        # mosaic -a: (linear, (3,H,W) bool), every channel with its own coverage


def load_raw(path):
    return np.array(Image.open(path).convert("L"))


def split_triplets(a):
    n = a.shape[0] // 384
    return a[: n * 384].reshape(n, 3, 128, a.shape[1])   # [t, 0=blue 1=green 2=red]


def radiometry(strips, cfg, log=stderr_log, weights=None):
    """strips (T,3,128,1648) float32 decompanded -> corrected copy, in kmgill's order:
    dark/flat -> infill -> hot pixel -> channel weights. Vectorised over all triplets of a channel."""
    out = strips.astype(np.float32).copy()
    if cfg.fast:
        log("fast mode: skipping calibration, infill, hot pixel correction and weights")
        return out, {"hot_pixels": 0}
    wmap = {"red": cfg.red_weight, "green": cfg.green_weight, "blue": cfg.blue_weight}
    if weights is not None:
        wmap = dict(zip(("red", "green", "blue"), weights))
    info = {"hot_pixels": 0}
    for s, nm in enumerate(NAMES):
        a = out[:, s]
        if cfg.apply_calibration:
            a = calib.apply_dark_flat_stack(a, nm, cfg.dark_scale)
        if cfg.apply_infill:
            a = calib.apply_infill_stack(a, nm)
        if cfg.apply_hpc:
            a, n = hot_pixel_correct_stack(a, cfg.hpc_window, cfg.hpc_threshold, cfg.hpc_replace)
            info["hot_pixels"] += n
        if cfg.apply_weights or weights is not None:
            a = a * wmap[nm]
        out[:, s] = a
    log(f"radiometry done ({out.shape[0]} triplets, {info['hot_pixels']} hot pixels replaced)")
    return out, info


def stretch(linear, mode, raw_scale=None):
    """Linear RGB -> 16-bit display values: correlated = one common scale (the brightest value of any channel becomes full scale, so the colour
    balance is kept); decorrelated = each channel is stretched on its own; raw = the brightness
    of the raw image: raw_scale is (companding table, raw value shown as white)."""
    img = np.moveaxis(linear, 0, -1)
    if mode == "correlated":
        mx = img.max()
        out = img / mx * 65535.0 if mx > 0 else img
    elif mode == "raw":                # back to the sensor's companded values: nothing lifted, nothing compressed
        table, white = raw_scale
        out = np.interp(img, table, np.arange(len(table))) / white * 65535.0
    elif mode == "decorrelated":
        out = np.zeros_like(img)
        for b in range(3):
            lo, hi = img[..., b].min(), img[..., b].max()
            out[..., b] = (img[..., b] - lo) / (hi - lo) * 65535.0 if hi > lo else 0
    else:
        raise ValueError("stretch must be 'correlated' or 'decorrelated'")
    return np.clip(np.rint(out), 0, 65535).astype(np.uint16)


def process_image(raw_path, meta_path, cfg=None, pointing=None, out_path=None, grid=None, plan_only=False, proj=None, view=None):
    """pointing: optional callable et -> 3x3 matrix (cam->J2000). Default: SPICE (needs kernels in cfg.kernel_dir).
    Mosaic hooks (cylindrical lens only): plan_only=True returns the map extent and scale this image would use, without projecting it;
    grid=dict(lon_c, lat_c, deg_px, w, h[, proj="polar", pole, lon_ref]) projects it onto that fixed grid and returns the whole grid, uncropped;
    proj=dict(kind, pole, lon0) forces the projection of a plan (default: flat map, or polar stereographic when most data lie near a pole).
    Fisheye mosaic hooks: plan_only=True (no `view`) returns this image's view rotation; with view=dict(r_out) every image is rendered in the
    same sky-fixed view (width, height and fov as in cfg, the portrait rule is not applied), and plan_only=True then returns the field of view
    that holds what this image shows around that view."""
    from .geometry import NOMINAL_PX_PER_S
    cfg = (cfg or Config()).validate()
    log = stderr_log if cfg.verbose else (lambda *a, **k: None)
    if cfg.lens == "fisheye" and view is None and cfg.height <= cfg.width:        # the view is always a portrait frame (3:4 of the requested width)
        cfg = _replace(cfg, height=int(round(cfg.width * 4 / 3)))
        log(f"framing: portrait frame {cfg.width}x{cfg.height}")
    T0 = _time.time(); tm = {}; _last = [T0]

    def lap(name):                                           # stage timing, printed at the end and kept in info["timing"]
        now = _time.time(); tm[name] = round(now - _last[0], 1); _last[0] = now
    md = load_metadata(meta_path)
    raw = load_raw(raw_path)
    if raw.shape[1] != md.line_samples or raw.shape[0] != md.lines:
        raise ValueError(f"raw {raw.shape} != metadata ({md.lines}x{md.line_samples})")
    strips = split_triplets(decompand(raw, md.sample_bit_mode))
    if (cfg.raw_view_clip_px and cfg.stretch == "correlated" and cfg.lens == "fisheye" and md.target.upper() != "JUPITER"
            and int((raw >= 238).sum()) >= cfg.raw_view_clip_px):       # a long exposure of a moon: day side saturated
        cfg = _replace(cfg, stretch="raw", require_all_channels=False)     # keep all the sensor recorded
        log("raw view: the day side is saturated (long exposure); brightness as recorded, only the colour channels are aligned")
    log(f"{'PJ' + md.pj if md.pj else 'PJ?'} {md.target} {md.sample_bit_mode}, {strips.shape[0]} triplets")

    # colour balance
    weights, auto_color, color_info = None, False, {"mode": cfg.color_mode, "note": ""}
    if not cfg.fast:
        mode = cfg.color_mode
        if mode == "pj":
            from .color import bundled_pj_weights, load_pj_weights, parse_pj
            n = parse_pj(md.pj)
            if cfg.pj_weights_file:                                  # the user's own table wins
                try:
                    weights = load_pj_weights(cfg.pj_weights_file, md.pj)
                    color_info.update(mode="pj (user file)", note=f"PJ{n} from {cfg.pj_weights_file}")
                except KeyError:
                    pass
            if weights is None:
                got = bundled_pj_weights(md.pj)
                if got:
                    weights = got[0]
                    color_info.update(mode="pj (bundled)", note=got[1])
                else:
                    what = f"PJ{n} is not in the colour table (the table covers PJ1-74)" if n is not None else \
                        "the perijove number could not be read from the metadata"
                    color_info.update(mode="fixed (fallback)",
                                      note=f"{what}: using the repo's fixed weights. Give --pj-weights-file with a "
                                           f"'{n if n is not None else '<PJ>'}' entry (key pj_weights_file in a --config file).")
            log("colour: " + color_info["note"])
        elif mode == "table":
            from .color import load_pj_weights
            weights = load_pj_weights(cfg.pj_weights_file, md.pj)
            color_info["note"] = f"PJ{md.pj} from {cfg.pj_weights_file}"
        elif mode == "auto":
            weights, auto_color = (1.0, 1.0, 1.0), True
        elif mode != "fixed":
            raise ValueError("color_mode must be 'pj', 'fixed', 'table' or 'auto'")
    if cfg.stretch == "raw":                                              # as recorded: no channel weights
        weights, auto_color = (1.0, 1.0, 1.0), False
        color_info.update(mode="raw", note="long exposure: the channels as recorded, without weights")
    strips, info = radiometry(strips, cfg, log, weights)

    from .spice import SpicePointing, str2et
    if pointing is None:
        from .kernels import resolve
        plan = resolve(md.start_time, md.stop_time, cfg.kernel_dir, cfg.predicted, cfg.predicted_fallback,
                       cfg.fetch_kernels, cfg.naif_url, log, traj=(cfg.lens == "cylindrical" or cfg.grid))
        pointing = SpicePointing(plan, log)          # loads LSK etc. BEFORE any str2et

    # timing: IK values (authoritative) override the configured defaults; per-image offset on top
    bias, delta = cfg.start_time_correction, cfg.interframe_delay_correction
    ik = getattr(pointing, "ik_timing", None)
    ik_vals = ik() if (cfg.use_ik_timing and ik) else None
    if ik_vals:
        if (abs(ik_vals[0] - bias) > 1e-9 or abs(ik_vals[1] - delta) > 1e-9):
            log(f"timing: IK START_TIME_BIAS/INTERFRAME_DELTA = {ik_vals} replace configured ({bias}, {delta})")
        bias, delta = ik_vals
    bias += cfg.timing_offset_px / NOMINAL_PX_PER_S
    et0 = str2et(md.start_time) + bias
    et1 = str2et(md.stop_time) + bias
    ets = [et0 + t * (md.interframe_delay + delta) for t in range(strips.shape[0])]
    r_out = output_rotation(pointing((et0 + et1) / 2.0), cfg.roll, cfg.pitch, cfg.yaw)
    if cfg.lens == "fisheye" and view is not None:
        r_out = np.asarray(view["r_out"], dtype=float)                 # one sky-fixed view for all the images of a mosaic
    elif cfg.lens == "fisheye" and plan_only:
        plan = dict(kind="view", r_out=r_out, pj=md.pj, target=md.target, exposure_ms=md.exposure_ms, et=0.5 * (et0 + et1))
        if cfg.grid:                                   # the body grid of a mosaic is drawn from the geometry of the middle image
            from .bodygrid import view_geometry
            plan["geom"] = view_geometry(pointing, plan["et"], md.target)
        return plan
    no_parallax = None
    if cfg.lens == "fisheye" and md.target.upper() != "JUPITER" and hasattr(pointing, "geometry"):
        from .parallax import Parallax
        try:                                                  # the strips are seen from different places: see parallax.py
            pointing = Parallax(pointing, md.target, 0.5 * (et0 + et1))
        except Exception as e:                                # e.g. no ephemeris for this body (SPICE has its own error types)
            no_parallax = str(e)
    geo = None
    req_long = None                                  # a map: the longer side the user asked for (-w / -H), in pixels
    if cfg.lens == "cylindrical":                    # flat map of Jupiter: rays are intersected with the ellipsoid, no view rotation
        from .geometry import MapGeo, SWAP_YZ
        if cfg.render != "splat":
            raise ValueError("the cylindrical map is rendered with the forward splat only (render='splat')")
        force = proj
        if grid is not None:
            force = (dict(kind="polar", pole=grid["pole"], lon0=grid["lon_ref"]) if grid.get("proj") == "polar" else dict(kind="cyl", kx=grid.get("kx", 1.0)))
        geo = MapGeo.build(pointing, ets, cfg, force=force, target=md.target)
        r_out = SWAP_YZ.T
        if grid is not None:
            geo.fixed_grid = (grid["lon_c"], grid["lat_c"], grid["deg_px"])
            w, h = int(grid["w"]), int(grid["h"])
        else:
            fit = geo.fit(max(cfg.width, cfg.height))
            b = geo.bbox
            if plan_only:
                natural = geo.fit(10 ** 5)          # the scale the data give, whatever the frame size
                b = geo.full_extent() if cfg.all_data else geo.bbox
                return dict(geo.proj, **({"x": b["x"], "y": b["y"]} if geo.proj["kind"] == "polar" else
                                         {"lon_c": b["lon_c"], "dlon": b["dlon"], "lat": b["lat"]}),
                            deg_px=natural[0] if natural else None, res_deg=geo.resolution(), stats=geo.stats, pj=md.pj, target=md.target, exposure_ms=md.exposure_ms)
            long_px = max(64, int(round(fit[1]))) if fit else max(cfg.width, cfg.height)     # a map is never made finer than the camera can give
            (xa, xb), (ya, yb) = ((b["x"], b["y"]) if geo.proj["kind"] == "polar" else (b["dlon"], b["lat"]))
            span_lon, span_lat = (xb - xa) * geo.proj.get("kx", 1.0) * 1.04, (yb - ya) * 1.04
            w, h = ((long_px, max(64, int(round(long_px * span_lat / span_lon)))) if span_lon >= span_lat
                    else (max(64, int(round(long_px * span_lon / span_lat))), long_px))
        req_long = max(cfg.width, cfg.height)
        cfg = _replace(cfg, width=w, height=h)
        log(f"map frame: {w}x{h}")

    lap("load+radiometry+kernels")
    info["framing"] = {}
    info["warnings"] = []

    def warn(msg):
        log(f"WARNING: {msg}")
        info["warnings"].append(msg)

    if no_parallax:
        warn(f"parallax is not corrected, expect colour fringes in a close view. {no_parallax}")

    if cfg.lens == "fisheye":
        if cfg.fov is None:
            from .framing import auto_frame
            fov_auto, finfo = auto_frame(strips, ets, pointing, r_out, cfg, RENDERERS[cfg.render], FisheyeLens, log, md.raw)
            info["framing"] = finfo
            cfg = _replace(cfg, fov=fov_auto)
    if plan_only and cfg.lens == "fisheye" and view is not None:
        return dict(kind="view", fov=cfg.fov)
    lap("framing")
    # Never render finer than the camera: when the output pixel is much smaller than a JunoCam pixel (a small target such as a moon, or a
    # tight -f), a point splat leaves holes between the samples (hatching, and every channel's holes differ -> colour noise). The whole
    # pipeline then runs at about one output pixel per camera pixel and the result is enlarged to the requested size at the end.
    final_wh = None
    if not cfg.fast and cfg.render == "splat" and grid is None:
        from .render import _scale_px
        sc = _scale_px(cfg, make_lens(cfg, geo))
        if sc < 0.9:
            final_wh = (cfg.width, cfg.height)
            cfg = _replace(cfg, width=max(64, int(round(cfg.width * sc))), height=max(64, int(round(cfg.height * sc))))
            log(f"framing: output pixel is {sc:.2f} camera pixels -> rendering at {cfg.width}x{cfg.height} and enlarging to "
                f"{final_wh[0]}x{final_wh[1]} at the end")
            info["render_size"] = (cfg.width, cfg.height)
    lens = make_lens(cfg, geo)
    if geo is not None:
        ext = lens.extent()
        info["map"] = ext
        mid = len(ets) // 2
        info["view"] = dict(o_bf=np.asarray(geo.o_bf[mid]).tolist(), radii=np.asarray(geo.radii).tolist(), proj=dict(geo.proj),
                            lon_c=lens.lon_c, lat_c=lens.lat_c, deg_px=lens.deg_px, w=lens.w, h=lens.h)
        if lens.polar:
            log(f"map: polar stereographic, {'north' if ext['pole'] > 0 else 'south'} pole, reference longitude {ext['lon_ref']:.1f} deg, "
                f"{ext['deg_per_px']:.5f} deg/px")
        else:
            log(f"map: east longitude {ext['lon'][0]:.2f}..{ext['lon'][1]:.2f}, latitude {ext['lat'][0]:.2f}..{ext['lat'][1]:.2f} deg, "
                f"{ext['deg_per_px']:.5f} deg/px (north up)")
    log(f"projecting ({cfg.render}, {cfg.lens} {cfg.width}x{cfg.height}{', fast' if cfg.fast else ''})...")
    shifts = {"blue": (cfg.shift_blue_x, cfg.shift_blue_y), "green": (0.0, 0.0),
              "red": (cfg.shift_red_x, cfg.shift_red_y)}
    render = RENDERERS[cfg.render]
    # measurement passes may subsample the framelet pixels (output is much coarser than the camera); the final image never does
    from .render import _scale_px
    step = int(max(1, min(3, _scale_px(cfg, lens) // 2.5))) if (cfg.render == "splat" and not cfg.fast) else 1

    frame_xf = None
    info["jitter"] = {"applied": False}
    if cfg.jitter_correct and not cfg.fast and strips.shape[0] > 2 and geo is None:
        from .jitter import estimate_frame_xf
        frame_xf, jinfo = estimate_frame_xf(strips, ets, pointing, r_out, cfg, lens, log, cfg.jitter_iterations,
                                            cfg.jitter_max_px, use_flow=cfg.jitter_use_flow, use_limb=cfg.jitter_use_limb,
                                            w_limb=cfg.jitter_limb_weight, lam=cfg.jitter_ridge)
        info["jitter"] = jinfo
    elif cfg.jitter_correct and cfg.fast:
        log("jitter: skipped in fast mode")

    lap("jitter")

    def do_render(st=1, extra=None):
        kw = {"step": st} if cfg.render == "splat" else {}
        kw["frame_xf"] = frame_xf
        if extra is not None:
            kw["extra"] = extra
        return render(strips, ets, pointing, r_out, lens, cfg, cfg.width, cfg.height, log, shifts, **kw)

    # alignment MEASUREMENT passes: half the output size and half the framelet samples (4x fewer samples, same objects);
    # shifts are scaled by `mfac`. The final image is always rendered at full size and sampling.
    mfac = 2 if (cfg.measure_half_res and not cfg.fast and cfg.render == "splat" and max(cfg.width, cfg.height) >= 2000) else 1
    if mfac > 1:
        cfg_m = _replace(cfg, width=cfg.width // mfac, height=cfg.height // mfac)
        lens_m = make_lens(cfg_m, geo)

    def do_measure():
        if mfac == 1:
            return do_render(step)
        sh = {k: (v[0] / mfac, v[1] / mfac) for k, v in shifts.items()}
        fx = None if frame_xf is None else frame_xf / mfac
        return render(strips, ets, pointing, r_out, lens_m, cfg_m, cfg_m.width, cfg_m.height, lambda *a, **k: None, sh,
                      step=max(step, 2), frame_xf=fx)

    shifts0 = dict(shifts)                                   # before the planet-derived channel alignment (see moons.py)
    info["align"] = {"applied": False}
    linear = cov = None
    if cfg.align_channels:
        from .align import measure_all, combine
        for it in range(max(1, cfg.align_iterations)):
            lin_m, cov_m = do_measure()
            meas = measure_all(lin_m, cov_m, min_area=max(4, cfg.align_min_area // (mfac * mfac)))
            if meas and cfg.moon_fix:                        # planet shifts come from planet-sized objects only
                amax = max(m["box"][4] for m in meas)
                meas = [m for m in meas if m["box"][4] >= 0.2 * amax]
            est, ainfo = combine(meas, cfg.align_min_response, cfg.align_max_shift / mfac)
            if est is not None and mfac > 1:
                est = {c: (v[0] * mfac, v[1] * mfac) for c, v in est.items()}
            info["align"].update(ainfo)
            if est is None:
                log(f"align: not applied ({ainfo['refused']})")
                break
            r, b = est["R"], est["B"]
            log(f"align iteration {it + 1}: measured R-G ({r[0]:+.2f},{r[1]:+.2f}) B-G ({b[0]:+.2f},{b[1]:+.2f}) px "
                f"from {ainfo['used']}/{ainfo['objects']} objects")
            if max(abs(v) for v in (*r, *b)) < 0.03:
                break
            shifts["red"] = (shifts["red"][0] - r[0], shifts["red"][1] - r[1])
            shifts["blue"] = (shifts["blue"][0] - b[0], shifts["blue"][1] - b[1])
            info["align"].update(applied=True, shift_red=shifts["red"], shift_blue=shifts["blue"])
    lap("align measurement")
    wx = {}
    if linear is None:
        linear, cov = do_render(1, wx)
    if cfg.align_channels and info["align"]["applied"]:
        from .align import measure_all, combine
        for refine in range(2):                              # full-size accuracy check; one corrective re-render if needed
            meas = measure_all(linear, cov, min_area=cfg.align_min_area)
            if meas and cfg.moon_fix:
                amax = max(m["box"][4] for m in meas)
                meas = [m for m in meas if m["box"][4] >= 0.2 * amax]
            res_est, _ = combine(meas, cfg.align_min_response, 2.0 * mfac if mfac > 1 else 1e9)       # the check corrects the small error of the half-size measurement only
            if not res_est:
                break
            r, b = res_est["R"], res_est["B"]
            if refine == 0 and mfac > 1 and max(abs(v) for v in (*r, *b)) > 0.12:
                shifts["red"] = (shifts["red"][0] - r[0], shifts["red"][1] - r[1])
                shifts["blue"] = (shifts["blue"][0] - b[0], shifts["blue"][1] - b[1])
                info["align"].update(shift_red=shifts["red"], shift_blue=shifts["blue"])
                log(f"align: full-size check found R-G ({r[0]:+.2f},{r[1]:+.2f}) B-G ({b[0]:+.2f},{b[1]:+.2f}) px left by the "
                    f"half-size measurement -> correcting and re-rendering once")
                linear, cov = do_render(1, wx)
                continue
            info["align"]["residual"] = res_est
            log(f"align residual: R-G ({r[0]:+.2f},{r[1]:+.2f}) B-G ({b[0]:+.2f},{b[1]:+.2f}) px")
            break
    lap("final render+align check")
    sky_off = np.zeros(3)
    info["sky"] = {"applied": False}
    if geo is None:
        from .framing import subtract_sky
        linear, sky_off, info["sky"] = subtract_sky(linear, wx.get("weights"), log)
    info["kflow"] = {"applied": False}
    if cfg.kflow and not cfg.fast and cfg.align_channels:
        from .kflow import kflow_align
        try:
            linear, info["kflow"] = kflow_align(linear, log, half=cfg.kflow_half_res, fill=cfg.kflow_fill, edge_band=cfg.kflow_edge_band,
                                                max_px=cfg.kflow_max_px, rollback=cfg.kflow_rollback,
                                                weights=wx.get("weights"), limb_fade_px=cfg.kflow_limb_fade_px,
                                                min_full=3000)     # a lone small body (Io) is registered too
            if "weights_out" in info["kflow"]:
                wx["weights"] = info["kflow"].pop("weights_out")
            for m in info["kflow"].get("warnings", []):
                warn(m)   # planet only; moons are handled below
        except RuntimeError as e:
            warn(f"KFLOW skipped ({e}): only the global/per-frame alignment was applied")
            info["kflow"] = {"applied": False, "note": str(e)}
    lap("kflow")
    info["local"] = {"applied": False}
    if cfg.kflow and not cfg.fast and cfg.align_channels:
        from .localreg import local_register
        linear, info["local"] = local_register(linear, log)
    lap("local registration")
    info["limb"] = {"applied": False}
    if cfg.limb_align and not cfg.fast and geo is None:
        from .limb import limb_align
        linear, w2, info["limb"] = limb_align(linear, wx.get("weights"), log, max_px=cfg.limb_max_px, reach=cfg.limb_reach_px)
        if w2 is not None:
            wx["weights"] = w2
        for m in info["limb"].get("warnings", []):
            warn(m)
    lap("limb")
    info["moons"] = []
    lin_pre_moons = linear
    if cfg.moon_fix and not cfg.fast and geo is None:          # a map shows the planet surface only: there is no moon to register
        from .moons import REFINE_MIN_AREA, body_surface, find_moons, fix_moons
        found, _ = find_moons(linear, cov, rel_thr=cfg.moon_rel_thr, min_area=cfg.moon_min_area)
        if found:
            log(f"moons: {len(found)} separate object(s) besides the planet; registering each on its own")
            sky_w = {}
            sky_lin, sky_cov = render(strips, ets, pointing, r_out, lens, cfg, cfg.width, cfg.height, log, shifts0, extra=sky_w,
                                      **({"step": 1, "frame_xf": frame_xf} if cfg.render == "splat" else {"frame_xf": frame_xf}))
            large = [m for m in found if m["area"] >= REFINE_MIN_AREA]
            if frame_xf is not None and large:
                # the jitter correction is estimated from the largest object; strips that see only the second body may not be
                # constrained by it. Keep it for the second body only if its surface agrees better with it than without.
                alt_w = {}
                alt_lin, alt_cov = render(strips, ets, pointing, r_out, lens, cfg, cfg.width, cfg.height, log, shifts0, extra=alt_w,
                                          **({"step": 1, "frame_xf": None} if cfg.render == "splat" else {"frame_xf": None}))
                body = max(large, key=lambda m: m["area"])
                lab = find_moons(sky_lin, sky_cov, rel_thr=cfg.moon_rel_thr, min_area=cfg.moon_min_area)[1]
                alt_found, alt_lab = find_moons(alt_lin, alt_cov, rel_thr=cfg.moon_rel_thr, min_area=cfg.moon_min_area)
                alt_large = [m for m in alt_found if m["area"] >= REFINE_MIN_AREA]
                if alt_large:
                    other = max(alt_large, key=lambda m: m["area"])
                    with_cc = body_surface(sky_lin, sky_w.get("weights"), lab, body)[1]
                    without_cc = body_surface(alt_lin, alt_w.get("weights"), alt_lab, other)[1]
                    if without_cc > with_cc:
                        log(f"moons: rendered without the jitter correction (surface agreement {with_cc:.3f} -> {without_cc:.3f})")
                        sky_lin, sky_cov, sky_w = alt_lin, alt_cov, alt_w
            if sky_off.any():                                   # the same sky level comes out of the separate render the moons are taken from
                sky_lin = np.maximum(sky_lin - sky_off[:, None, None], 0.0)
            linear, cov, info["moons"] = fix_moons(linear, cov, sky_lin, sky_cov, cfg.moon_max_shift, log,
                                                   weights=sky_w.get("weights"),
                                                   rel_thr=cfg.moon_rel_thr, min_area=cfg.moon_min_area)
            for m in info["moons"]:
                if not m.get("applied") and not m.get("minor"):
                    warn(f"moon at {m.get('centre_xy')} was NOT registered on its own ({m.get('note', 'unknown reason')}): "
                         f"its colour channels may be offset (planet parallax)")
        else:
            log("moons: none found")
    bands = None
    if cfg.require_all_channels and geo is not None:
        # a map has no planet outline: keep only the pixels that carry real data in all three channels, and repair nothing
        import cv2
        from .framing import all_channel_mask, channel_masks
        wts = wx.get("weights")
        if wts is not None:
            if cfg.all_data:
                from .geometry import ALL_WEIGHT_MIN
                wmin = min(cfg.weight_min, ALL_WEIGHT_MIN)
            else:
                wmin = cfg.weight_min
            if cfg.all_data and grid is not None:          # mosaic -a: another image may hold the channel this one lacks here
                ch = channel_masks(wts, wmin)
                ch = np.stack([cv2.erode(c.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0 for c in ch])
                bands = (np.asarray(linear * ch, np.float32), ch)
            keep, nblank = all_channel_mask(wts, wmin, 1 if cfg.all_data else max(cfg.edge_trim_px, 2))   # a map's swath edges need 2 px
            linear = linear * keep[None]
            cov = cov & keep
            log(f"  [MAP] {nblank} px without data in all three channels removed")
    elif cfg.require_all_channels:
        from .limb import limb_finish
        moved = None
        if linear is not lin_pre_moons:                        # a moon registered on its own keeps its pixels
            import cv2
            moved = cv2.dilate(np.any(linear != lin_pre_moons, axis=0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        linear, keep, finfo = limb_finish(linear, wx.get("weights"), cfg.weight_min, cfg.edge_trim_px, moved, cfg.limb_clamp, log)
        cov = cov & keep
        info["framing"]["limb_finish"] = finfo
        from .limb import fringe_check
        fc = fringe_check(linear) if geo is None else None            # a map has no planet outline to check
        info["limb_check"] = fc
        if geo is not None:
            pass
        elif fc is None:
            warn("limb check: no planet outline found, so the limb was not checked")
        else:
            log(f"  [LIMB] check: {fc['ring_px']} ring px, channels disagree {100 * fc['disagree']:.2f}%, visibly coloured {100 * fc['coloured']:.2f}%")
            if (fc["coloured"] > 0.02 or fc["disagree"] > 0.03) and not cfg.fast:
                warn(f"limb check: still {100 * fc['coloured']:.1f}% coloured / {100 * fc['disagree']:.1f}% disagreeing ring pixels - send the limb sheet")
    else:
        if cfg.stretch != "raw":
            warn("require_all_channels is off: the limb finishing stage did not run")
    res_al = info["align"].get("residual")
    if res_al:
        worst = max(abs(v) for ch in ("R", "B") for v in res_al[ch])
        if worst > 0.3:
            warn(f"channel alignment residual {worst:.2f} px (> 0.3 px) after the global/per-frame stage")
    if final_wh is not None:
        import cv2
        linear = np.clip(np.stack([cv2.resize(linear[c], final_wh, interpolation=cv2.INTER_LINEAR if cfg.stretch == "raw" else cv2.INTER_CUBIC)
                                 for c in range(3)]), 0.0, None)
        cov = cv2.resize(cov.astype(np.uint8), final_wh, interpolation=cv2.INTER_NEAREST) > 0
    if geo is not None and cov.any():                # a map is cropped to the area that has data (plus a small margin), so it is not mostly black
        import cv2
        from .framing import tidy_outline
        cov = tidy_outline(cov, cfg.all_data)                      # no speckled rim, slits, notches or loose islands: the edge is one clean line
        linear = linear * cov[None]
        if not cov.any():
            raise RuntimeError("the map is too small to hold any usable data: use a larger -w")
        if grid is None:
            ys, xs = np.nonzero(cov)
            m = 12
            y0, y1, x0, x1 = max(0, ys.min() - m), min(cov.shape[0], ys.max() + 1 + m), max(0, xs.min() - m), min(cov.shape[1], xs.max() + 1 + m)
            d = info["map"]["deg_per_px"] * (cfg.width / final_wh[0] if final_wh else 1.0)          # degrees per pixel of the final image
            if info["map"].get("proj") == "polar":
                info["map"] = dict(info["map"], deg_per_px=d)        # a polar map keeps the pole at the centre of a square canvas: no crop
                log(f"map: polar canvas {cov.shape[1]}x{cov.shape[0]} px, pole at the centre")
            else:
                lon0, lat0 = info["map"]["lon"][0], info["map"]["lat"][1]
                kx = info["map"].get("aspect", 1.0)
                info["map"] = dict(lon=(lon0 + x0 * d / kx, lon0 + x1 * d / kx), lat=(max(-90.0, lat0 - y1 * d), min(90.0, lat0 - y0 * d)),
                                   deg_per_px=d, aspect=kx)
                linear, cov = linear[:, y0:y1, x0:x1], cov[y0:y1, x0:x1]
                log(f"map: cropped to the data, {x1 - x0}x{y1 - y0} px")
            if req_long:                                # the map is built at the scale the camera can give; -w / -H set the size of the result
                from ._blur import enlarge
                long_now = max(cov.shape)
                linear, cov = enlarge(linear, cov, req_long)
                if max(cov.shape) != long_now:
                    info["map"]["deg_per_px"] *= long_now / max(cov.shape)
                    log(f"map: enlarged to {cov.shape[1]}x{cov.shape[0]} px (the data hold {long_now} px along the longer side)")
    frame_wh = (linear.shape[2], linear.shape[1])
    crop = (0, linear.shape[1], 0, linear.shape[2])
    up = 1.0                                             # enlargement of the cut result
    if geo is None and view is None and cov.any():      # (a mosaic keeps the common frame of all its images) a view is cut to what is lit (the planet and the moons) plus a margin, not left as a mostly black frame
        from .framing import object_box
        box = object_box(linear)
        if box is not None and md.target and md.target.upper() != "JUPITER":      # a moon: frame the whole disc, night side included
            from .framing import disc_box
            disc = disc_box(pointing, 0.5 * (et0 + et1), md.target, r_out, FisheyeLens(frame_wh[0], frame_wh[1], cfg.fov), cov)
            if disc is not None:
                box = (min(box[0], disc[0]), max(box[1], disc[1]), min(box[2], disc[2]), max(box[3], disc[3]))
        if box is not None:
            crop = tuple(int(v) for v in box)
            linear, cov = linear[:, crop[0]:crop[1], crop[2]:crop[3]], cov[crop[0]:crop[1], crop[2]:crop[3]]
            log(f"view: cut to the lit objects, {crop[3] - crop[2]}x{crop[1] - crop[0]} px of a {frame_wh[0]}x{frame_wh[1]} frame")
            from ._blur import enlarge                   # the objects fill the picture: its longer side is the longer side of the frame
            h_cut = linear.shape[1]
            linear, cov = enlarge(linear, cov, max(frame_wh), smooth=cfg.stretch == "raw")
            up = linear.shape[1] / h_cut
            if up > 1.0:
                log(f"view: enlarged to {linear.shape[2]}x{linear.shape[1]} px")
    if auto_color:
        from .color import estimate_color_weights
        w, nref = estimate_color_weights(linear, cov)
        linear = linear * np.array(w)[:, None, None]
        info["color_weights_rgb"] = w
        log(f"auto colour (R=100%): G {100 * w[1]:.0f}%  B {100 * w[2]:.0f}%  from {nref} bright lit-disc pixels")
    elif weights is not None:
        info["color_weights_rgb"] = tuple(weights)
    info["color"] = color_info
    if geo is None:                                           # a last look, after the limb finish: a level put back into the sky goes
        from .framing import subtract_sky
        linear, _, info["sky_final"] = subtract_sky(linear, None, log)
    lap("moons+colour")
    raw_scale = (TABLES[md.sample_bit_mode], max(int(raw.max()), 1)) if cfg.stretch == "raw" else None
    img = stretch(linear, cfg.stretch, raw_scale)
    if cfg.stretch == "raw" and cfg.align_channels and not cfg.fast:
        from .rawalign import align_raw, clean_edge, white_balance
        img = clean_edge(white_balance(align_raw(img, log), cfg.raw_view_white_balance, log))
    if cfg.grid and geo is not None:
        from .grid import add_grid
        img = add_grid(img, cov, info["map"])                                    # the image gets margins: it is larger than the map
    elif cfg.grid and cfg.lens == "fisheye":
        from .bodygrid import add_body_grid, scan_track, view_geometry
        geom = view_geometry(pointing, 0.5 * (et0 + et1), md.target)
        if not hasattr(pointing, "reproject"):               # without the parallax correction every strip has its own place
            geom["track"] = scan_track(pointing, ets, md.target, r_out, FisheyeLens(frame_wh[0], frame_wh[1], cfg.fov))
        img = add_body_grid(img, FisheyeLens(frame_wh[0], frame_wh[1], cfg.fov), r_out, geom, (crop[2], crop[0], up, up), log=log, valid=cov)
    info.update(start_et=et0, stop_et=et1, n_triplets=strips.shape[0], timing=(bias, delta),
                ik_timing_used=bool(ik_vals),
                ck_kind=getattr(getattr(pointing, 'plan', None), 'ck_kind', 'injected'))
    if out_path:
        import cv2
        cv2.imwrite(out_path, img[..., ::-1])
        log(f"wrote {out_path}")
    lap("stretch+write")
    info["timing"] = dict(tm, total=round(_time.time() - T0, 1))
    log("timing (s): " + " | ".join(f"{k} {v}" for k, v in info["timing"].items()))
    return Result(img, linear, cov, info, bands)
