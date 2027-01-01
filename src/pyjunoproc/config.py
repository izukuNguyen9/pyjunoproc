"""All tunables in one place. Defaults mirror kmgill/junocam_processing (src/calib/config.toml)
unless a comment says otherwise. Every field is also a CLI flag (see cli.py)."""
from dataclasses import dataclass, asdict, fields
from typing import ClassVar, Optional
import json


@dataclass
class Config:
    # ---- paths -------------------------------------------------------------
    kernel_dir: str = "kernels"          # contains pck/ fk/ ik/ lsk/ sclk/ spk/ ck/ (NAIF layout)
    predicted: bool = False              # force predicted (raw) CK instead of reconstructed
    predicted_fallback: bool = True      # reconstructed CK missing for this date -> use predicted
    fetch_kernels: bool = True           # download missing kernels from NAIF using the metadata dates
    naif_url: str = "https://naif.jpl.nasa.gov/pub/naif/JUNO/kernels"

    fast: bool = False                   # kmgill --fast: skip calibration/infill/hpc/weights, use every 2nd line & sample

    # ---- radiometry --------------------------------------------------------
    apply_calibration: bool = True       # dark + flat
    apply_infill: bool = True            # blemish inpaint with bundled masks
    apply_hpc: bool = True               # hot pixel correction
    apply_weights: bool = True           # per-channel multipliers
    red_weight: float = 0.902
    green_weight: float = 1.0
    blue_weight: float = 1.8879          # config.toml says 1.8879; constants.rs says 1.8889 (unused)
    # kmgill divides the dark frame by 65535 before subtracting (=> effectively no dark
    # subtraction). 1/65535 reproduces that. Set e.g. 1.0 or 1/16 to test other scalings.
    dark_scale: float = 1.0 / 65535.0
    hpc_window: int = 5
    hpc_threshold: float = 2.0
    hpc_replace: str = "mean"            # "mean" (kmgill, includes the hot pixel) | "median"

    # colour balance: "pj" = per-perijove multipliers read from B. Jonsson's plot (PJ1-74, bundled; PJ59-74 equal PJ58); PJ outside the table
    #   falls back to "fixed" with a warning. A user file (pj_weights_file, JSON {"58": [r, g, b]}) overrides the table.
    # "fixed" = red/green/blue_weight above (kmgill) | "table" = pj_weights_file only | "auto" = estimated from the image
    color_mode: str = "pj"
    pj_weights_file: str = ""

    # ---- timing / registration knobs ---------------------------------------
    # NAIF IK juno_junocam_v03.ti: INS-61500_START_TIME_BIAS = 0.06188 s, INS-61500_INTERFRAME_DELTA = 0.001 s.
    # When the IK is loaded (use_ik_timing) its values override these two.
    start_time_correction: float = 0.06188
    interframe_delay_correction: float = 0.001
    use_ik_timing: bool = True
    # per-image start-time error (PDS EXTRAS/EDR_TIMING_OFFSETS.TXT lists it in pixels; N px = N / 311.2 s)
    timing_offset_px: float = 0.0
    # extra per-channel adjustments, default 0 (= kmgill). Use to fit/validate misregistration.
    dt_blue: float = 0.0                 # seconds added to this channel's frame time
    dt_green: float = 0.0
    dt_red: float = 0.0
    dx_blue: float = 0.0                 # framelet pixel offsets added before projection
    dy_blue: float = 0.0
    dx_green: float = 0.0
    dy_green: float = 0.0
    dx_red: float = 0.0
    dy_red: float = 0.0

    # channel registration against colour fringes (moons, limb, stars): measured on the projected image and fed back
    # into the projection as sub-pixel output offsets. shift_* are the starting offsets (output px); align adds to them.
    align_channels: bool = True
    align_iterations: int = 2
    align_max_shift: float = 8.0         # px, refuse larger corrections
    align_min_response: float = 0.15     # phase-correlation response needed to trust an object
    align_min_area: int = 12             # px, smallest object used
    # per-frame (triplet) jitter registration against the rest of the mosaic (fixes LOCAL misalignment); see jitter.py
    jitter_correct: bool = True
    jitter_iterations: int = 3
    jitter_max_px: float = 4.0           # framelet px, largest correction accepted per frame
    jitter_use_flow: bool = True         # dense optical flow (DIS) against the leave-one-out mosaic
    jitter_use_limb: bool = True         # robust ellipse fit of the lit limb, per-frame limb residuals as equations
    jitter_limb_weight: float = 3.0      # weight of the limb equations relative to the flow equations
    jitter_min_gain: float = 0.02       # with the parallax correction: jitter is applied only if it lowers the mismatch by this share
    jitter_ridge: float = 0.5            # pull of the per-frame linear (non-translation) terms toward 0
    kflow: bool = True                   # dense optical-flow B/R->G alignment of the planet with an independent accept check (kflow.py)
    kflow_fill: bool = False             # edge fill: rebuild a channel missing near the swath/limb from G x smooth colour ratio
    kflow_edge_band: int = 60            # px from the planet edge where the fill acts
    kflow_max_px: float = 8.0            # displacement cap (output px); longer vectors are scaled down and reported
    kflow_limb_fade_px: float = 0.0      # >0: fade the flow out over this many px towards the planet edge (limb.py registers the edge itself)
    kflow_rollback: bool = True          # roll the flow back locally where the independent window check says it is worse
    require_all_channels: bool = True    # keep only pixels where R, G and B all have data; the rest is black (no colour fringes)
    weight_min: float = 0.3              # fraction of a channel's normal accumulated weight that counts as 'has data'
    edge_trim_px: int = 1                # extra erosion of the all-channel area (px) to hide the one-pixel partial-coverage rim
    limb_align: bool = True              # register R/B onto G along the planet edge (limb.py); accepted only if a re-measurement improves
    limb_clamp: bool = True              # final ring guard: where R/G/B disagree on 'planet or sky' next to the edge, use the lowest of the three
    limb_max_px: float = 8.0             # largest edge correction (px)
    limb_reach_px: float = 12.0          # how far from the edge the correction acts (px), fading inwards
    kflow_half_res: bool = True          # compute the flow on half size for big outputs (applied once at full size)
    threads: int = 3                     # channels projected in parallel (1 = serial)
    measure_half_res: bool = True        # alignment measurement passes at half the output size and half the samples (big output only)
    # moons (and other compact objects that are not the planet) get their own channel registration, see moons.py
    moon_fix: bool = True
    moon_rel_thr: float = 0.05           # object threshold, fraction of the brightest 0.1% of the image
    raw_view_clip_px: int = 2000         # a target other than Jupiter with this many saturated raw px is shown as recorded (0 = never)
    raw_view_white_balance: float = 0.45 # ... how far its surface colour is moved to grey (0 = as recorded, 1 = grey)
    moon_min_area: int = 12              # px
    moon_max_shift: float = 12.0         # px, larger measured R/B-to-G shifts are refused
    shift_red_x: float = 0.0
    shift_red_y: float = 0.0
    shift_blue_x: float = 0.0
    shift_blue_y: float = 0.0

    # ---- output geometry ---------------------------------------------------
    lens: str = "fisheye"                # "fisheye" | "cylindrical"
    fov: Optional[float] = None          # fisheye field of view, degrees; None = fit the planet (+4%) from the metadata
    width: int = 2048                    # ~ the native JunoCam resolution
    height: int = 2730                   # portrait frame (3:4)
    map_size_given: bool = False         # a width / height was asked for: a mosaic map keeps to it instead of following its data
    pitch: float = 0.0                   # degrees, positive up (sign handled like kmgill CLI)
    yaw: float = 0.0                     # degrees, positive right
    roll: float = 0.0                    # degrees
    render: str = "splat"                # "splat" (forward, area-averaging) | "inverse" (resample)
    feather_px: float = 8.0              # weight ramp at the framelet edges (px): the edge pixels count little, the seams do not show
    x_min: int = 24                      # active framelet columns (inclusive): the data end at column 1630, columns 1631..1647 are empty
    x_max: int = 1630
    y_min: int = 0                       # active framelet rows (inclusive)
    y_max: int = 127

    # ---- output ------------------------------------------------------------
    limb_cos: float = 0.15               # a map uses data seen with cos(emission angle) above this (0.15 = 81 degrees)
    all_data: bool = False               # mosaic -a: use everything the images hold, smeared limb data included
    grid: bool = False                   # -g: latitude / longitude grid and axes around a map (grid.py)
    stretch: str = "correlated"          # "correlated" (one max for all bands) | "decorrelated"
    verbose: bool = False

    CHOICES: ClassVar[dict] = {"lens": ("fisheye", "cylindrical"), "render": ("splat", "inverse"),
               "stretch": ("correlated", "decorrelated", "raw"), "color_mode": ("pj", "fixed", "table", "auto"),
               "hpc_replace": ("mean", "median")}

    def __post_init__(self):
        self.validate()

    def validate(self):
        for k, allowed in self.CHOICES.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"{k} must be one of {', '.join(allowed)} (got {getattr(self, k)!r})")
        if self.width < 1 or self.height < 1:
            raise ValueError("width and height must be positive")
        if self.fov is not None and not (0 < self.fov <= 360):
            raise ValueError("fov must be in (0, 360] degrees")
        if self.hpc_window < 3 or self.hpc_window % 2 == 0:
            raise ValueError("hpc_window must be an odd number >= 3")
        if self.color_mode == "table" and not self.pj_weights_file:
            raise ValueError("color_mode 'table' needs pj_weights_file")
        if self.align_iterations < 1:
            raise ValueError("align_iterations must be >= 1")
        return self

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        bad = set(d) - names
        if bad:
            raise KeyError(f"Unknown config keys: {sorted(bad)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def to_dict(self):
        return asdict(self)
