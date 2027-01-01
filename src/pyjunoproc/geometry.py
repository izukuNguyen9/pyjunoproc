"""Framelet camera model, output-frame rotation and output lenses (port of junocam.rs, process.rs, lens/*)."""
import numpy as np
from dataclasses import dataclass

IFOV_RAD = 0.0074 / 10.95637  # pixel_size / focal_length
NOMINAL_PX_PER_S = 311.2      # PDS JunoCam TIMING_OFFSETS_DESCRIPTION.TXT: N px <-> N/311.2 s at nominal spin rate


@dataclass(frozen=True)
class Framelet:
    """Per-filter pinhole + radial distortion model (values from NAIF IK juno_junocam_v03.ti,
    hard-coded in kmgill's junocam.rs). Pixel (0,0) = upper-left of the 128-row strip."""
    name: str
    cx: float
    cy: float
    k1: float = -5.962420945566733e-8
    k2: float = 2.738191004225615e-14
    focal_length: float = 10.95637
    pixel_size: float = 0.0074

    @property
    def fl(self):
        return self.focal_length / self.pixel_size

    def distort(self, c0, c1):
        r2 = c0 * c0 + c1 * c1
        dr = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        return c0 * dr, c1 * dr

    def undistort(self, c0, c1):
        xd, yd = c0, c1
        for _ in range(5):                       # same fixed-point iteration as kmgill
            r2 = xd * xd + yd * yd
            dr = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            xd, yd = c0 / dr, c1 / dr
        return xd, yd

    def xy_to_vector(self, x, y):
        """Framelet pixel(s) -> boresight-frame vector(s), shape (...,3), not normalised."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        ux, uy = self.undistort(x - self.cx, y - self.cy)
        return np.stack([ux, uy, np.full_like(ux, self.fl)], axis=-1)

    def vector_to_xy(self, v):
        v = np.asarray(v, dtype=np.float64)
        alpha = v[..., 2] / self.fl
        with np.errstate(divide="ignore", invalid="ignore"):
            c0, c1 = v[..., 0] / alpha, v[..., 1] / alpha
        d0, d1 = self.distort(c0, c1)
        return d0 + self.cx, d1 + self.cy


FRAMELETS = {
    "blue": Framelet("blue", 814.21, 158.48),
    "green": Framelet("green", 814.21, 3.48),
    "red": Framelet("red", 814.21, -151.52),
    "methane": Framelet("methane", 814.21, 315.48),
    "clear": Framelet("clear", 814.21, 78.48),
}


# ---- rotations (active, right-handed; identical to kmgill's quaternion rotate_vector) ----
def rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


SWAP_YZ = np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])  # kmgill: "spice coordinates to ours"


def output_rotation(m_mid, roll_deg=0.0, pitch_deg=0.0, yaw_deg=0.0):
    """Fixed rotation applied after (M_mid^T @ M_t). Mirrors process.rs:
    q = user_roll * user_yaw * user_pitch * r(180deg about X) * p(90deg about Y) * conj(Q(M_mid)).
    CLI sign conventions of kmgill are reproduced (pitch and yaw are negated)."""
    roll = np.radians(roll_deg)
    pitch = -np.radians(pitch_deg)
    yaw = -np.radians(yaw_deg)
    return rx(roll) @ rz(pitch) @ ry(yaw) @ rx(np.pi) @ ry(np.pi / 2) @ np.asarray(m_mid).T


def frame_to_output(m_t, r_out):
    """3x3 taking a boresight-frame vector at frame time to the output ('our') coordinates."""
    return SWAP_YZ @ r_out @ np.asarray(m_t)


# ---- output lenses: forward = direction -> (X, Y) pixel, inverse = pixel -> unit direction ----
class FisheyeLens:
    """Equidistant fisheye (kmgill calls it 'equisolid' but r is proportional to the angle)."""

    def __init__(self, width, height, fov_deg):
        self.w, self.h, self.fov = width, height, np.radians(fov_deg)
        self.fw = min(width, height)
        self.xadj = (width - height) // 2 if width > height else 0
        self.yadj = (height - width) // 2 if height > width else 0

    def forward(self, d, t=None):
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        rho = np.hypot(y, z)
        r = np.arctan2(rho, x) / self.fov
        with np.errstate(invalid="ignore", divide="ignore"):
            k = np.where(rho > 0, r / rho, 0.0)        # r*cos(phi) = r*y/rho ; r*sin(phi) = r*z/rho
        u = k * y + 0.5
        v = k * z + 0.5
        return u * self.fw + self.xadj, (1.0 - v) * self.fw + self.yadj

    def inverse(self, X, Y):
        u = (X - self.xadj) / self.fw - 0.5
        v = 0.5 - (Y - self.yadj) / self.fw
        r = np.hypot(u, v)
        phi = np.arctan2(v, u)
        th = r * self.fov
        d = np.stack([np.cos(th), np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi)], axis=-1)
        if self.w == self.h:
            return d, th <= self.fov / 2 + 1e-9          # square frame: the fisheye circle (as in kmgill)
        return d, th < np.pi * 0.95                      # non-square frame: the whole frame is filled, not just the circle


def ray_ellipsoid(o, d, radii):
    """First intersection of rays o + t d (o: (3,) or (N,3), d: (N,3), body-fixed) with the ellipsoid of `radii`. Returns (points (N,3), hit mask)."""
    r = np.asarray(radii, np.float64)
    op, dp = o / r, d / r
    a = np.einsum("ij,ij->i", dp, dp)
    b = np.sum(dp * op, axis=-1)
    c = np.sum(op * op, axis=-1) - 1.0
    disc = b * b - a * c
    hit = disc >= 0
    t = (-b - np.sqrt(np.where(hit, disc, 0.0))) / a
    hit &= t > 0
    return o + t[:, None] * d, hit


MAP_MAX_STRETCH = 6.0          # a camera pixel may cover up to this many times its size at the sub-point in a map; data stretched more (limb, polar smear) are dropped
MAP_DENSE_LIMIT = 1.7           # ... but at a coarse map scale at least this many map pixels between neighbouring samples are accepted
ALL_MIN_COS = 0.0               # mosaic -a: data right up to the horizon ...
ALL_MAX_STRETCH = 60.0          # ... stretched up to this many times (smeared, weighted low; render time grows with it) ...
ALL_WEIGHT_MIN = 0.003          # ... and kept even where spread thin: smeared data carry little accumulated weight per pixel
MAP_MIN_COS_EMISSION = 0.15     # a map uses only data seen less than about 81 degrees from the local vertical
POLAR_LAT = 60.0                # a map turns into a polar stereographic one when most of its data lie poleward of this latitude
POLAR_SHARE = 0.5
POLAR_LON_REF = -90.0           # polar maps: east longitude 270 (west 90) points down at the north pole, west 0 points right (Bjorn Jonsson's polar maps)


def polar_xy(lon, lat, pole, lon0):
    """Polar stereographic plane (units: degrees of arc at the pole) of east longitude / planetographic latitude, for the pole `pole`
    (+1 north, -1 south). The reference meridian `lon0` points down for the north pole and up for the south pole, so that the
    longitude grows counter-clockwise at the north pole and clockwise at the south pole, as seen from above."""
    colat = np.radians(np.clip(90.0 - pole * np.asarray(lat, np.float64), 0.0, 170.0))
    rho = np.degrees(2.0 * np.tan(colat / 2.0))
    d = np.radians(np.asarray(lon, np.float64) - lon0)
    return rho * np.sin(d), -pole * rho * np.cos(d)


def polar_lonlat(x, y, pole, lon0):
    """Inverse of polar_xy."""
    rho = np.hypot(x, y)
    colat = 2.0 * np.degrees(np.arctan(np.radians(rho) / 2.0))
    return lon0 + np.degrees(np.arctan2(x, -pole * y)), pole * (90.0 - colat)


def _wrap360(d):
    return (d + 180.0) % 360.0 - 180.0


class MapGeo:
    """Where the spacecraft is and how Jupiter is turned at each frame time: everything a map projection needs besides the pointing.
    vc: (T,3) spacecraft->Jupiter centre, J2000, km; rbf: (T,3,3) body-fixed->J2000; radii: (3,) km; rcam: (T,3,3) camera->J2000.
    proj: dict(kind="cyl") (flat longitude/latitude map) or dict(kind="polar", pole=+-1, lon0=...) (polar stereographic plane)."""

    def __init__(self, vc, rbf, radii, rcam):
        self.vc, self.rbf, self.radii, self.rcam = (np.asarray(x, np.float64) for x in (vc, rbf, radii, rcam))
        self.o_bf = np.einsum("tji,tj->ti", self.rbf, -self.vc)        # spacecraft position in the body-fixed frame
        self.alt_km = float(np.median(np.linalg.norm(self.vc, axis=1))) - float(self.radii[0])
        self.bbox = None
        self.proj = dict(kind="cyl")
        self.stats = None
        self.min_cos = MAP_MIN_COS_EMISSION      # data seen under a smaller cos(emission angle) are not used
        self.stretch = MAP_MAX_STRETCH

    @classmethod
    def build(cls, pointing, ets, cfg=None, force=None, target=None):
        if not hasattr(pointing, "geometry"):
            raise RuntimeError("the cylindrical map needs the spacecraft position: use the SPICE pointing (kernels), not a bare pointing function")
        vc, rbf, radii = pointing.geometry(ets, target)
        rcam = np.array([pointing(e) for e in ets])
        g = cls(vc, rbf, radii, rcam)
        if cfg is not None:
            g.min_cos = float(cfg.limb_cos)
            if cfg.all_data:
                g.min_cos, g.stretch = min(g.min_cos, ALL_MIN_COS), ALL_MAX_STRETCH
        g._find_extent(force)
        return g

    def cos_emission(self, pts, t):
        """Cosine of the angle between the local surface normal and the direction to the spacecraft (1 = looking straight down)."""
        a2, c2 = self.radii[0] ** 2, self.radii[2] ** 2
        n = np.stack([pts[:, 0] / a2, pts[:, 1] / a2, pts[:, 2] / c2], axis=1)
        v = self.o_bf[t][None, :] - pts
        return np.einsum("ij,ij->i", n, v) / np.maximum(np.linalg.norm(n, axis=1) * np.linalg.norm(v, axis=1), 1e-12)

    def lonlat(self, pts):
        """Body-fixed surface points -> (east longitude, planetographic latitude) in degrees."""
        a, c = self.radii[0], self.radii[2]
        lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
        lat = np.degrees(np.arctan2((a * a) / (c * c) * pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
        return lon, lat

    def _find_extent(self, force=None):
        """Longitude / latitude of everything the framelets see on the planet, with the cosine of the emission angle of every point.
        The projection (flat map, or polar stereographic when most usable data lie near a pole) and the local sample spacing in it
        (degrees of map per camera pixel) follow in _project(); the usable extent then depends on the map scale: see fit()."""
        sx, sy = 16, 8
        gx, gy = np.meshgrid(np.arange(24.0, 1631.0, sx), np.arange(2.0, 127.0, sy))
        v = FRAMELETS["green"].xy_to_vector(gx, gy).reshape(-1, 3)
        shp = gx.shape; frames = []
        for t in range(self.vc.shape[0]):
            P, hit = ray_ellipsoid(self.o_bf[t], (v @ self.rcam[t].T) @ self.rbf[t], self.radii)
            if not hit.any():
                continue
            lo, la = self.lonlat(P)
            ce = self.cos_emission(P, t).reshape(shp)
            frames.append((np.where(hit, lo, np.nan).reshape(shp), np.where(hit, la, np.nan).reshape(shp), ce, hit.reshape(shp)))
        if not frames:
            raise RuntimeError("no ray of this image hits the planet: nothing to map")
        self._frames, self._step = frames, (sx, sy)
        lo = np.concatenate([f[0][f[3]] for f in frames]); la = np.concatenate([f[1][f[3]] for f in frames])
        use = np.concatenate([f[2][f[3]] for f in frames]) > self.min_cos
        lr = np.radians(lo[use])
        n = int(use.sum())
        self.stats = dict(n=n, north=float((la[use] >= POLAR_LAT).mean()) if n else 0.0, south=float((la[use] <= -POLAR_LAT).mean()) if n else 0.0,
                          lon_mean=float(np.degrees(np.arctan2(np.sin(lr).mean(), np.cos(lr).mean()))) if n else 0.0)
        if force is None:
            pole = 1 if self.stats["north"] >= self.stats["south"] else -1
            force = (dict(kind="polar", pole=pole, lon0=POLAR_LON_REF)
                     if max(self.stats["north"], self.stats["south"]) >= POLAR_SHARE else dict(kind="cyl"))
        self._project(force)

    def _project(self, proj):
        self.proj = dict(proj)
        sx, sy = self._step
        polar = proj["kind"] == "polar"
        xs, ys, sps = [], [], []
        lons = np.radians(np.concatenate([f[0][f[3]] for f in self._frames]))
        c = float(np.degrees(np.arctan2(np.sin(lons).mean(), np.cos(lons).mean())))       # circular mean longitude
        kx = 1.0
        if not polar:
            if "kx" not in self.proj:                           # from this image's data; a mosaic passes one for all its images
                use = [hit & (ce > self.min_cos) for _, _, ce, hit in self._frames]
                la = np.concatenate([f[1][u] for f, u in zip(self._frames, use)])
                rel = _wrap360(np.concatenate([f[0][u] for f, u in zip(self._frames, use)]) - c)
                self.proj["kx"] = map_aspect(la.min(), la.max(), rel.max() - rel.min()) if la.size else 1.0
            kx = self.proj["kx"]
        for lo, la, ce, hit in self._frames:
            if polar:
                x, y = polar_xy(lo, la, proj["pole"], proj["lon0"])
                def dx(d): return d
            else:
                x, y = _wrap360(lo - c), la
                def dx(d): return kx * _wrap360(d)                      # distances in map units
            with np.errstate(invalid="ignore"):
                ex = np.hypot(dx(np.diff(x, axis=1)), np.diff(y, axis=1)) / sx
                ey = np.hypot(dx(np.diff(x, axis=0)), np.diff(y, axis=0)) / sy
            sp = np.full(x.shape, np.nan)
            sp[:, :-1] = ex; sp[:, 1:] = np.fmax(sp[:, 1:], ex); sp[:-1, :] = np.fmax(sp[:-1, :], ey); sp[1:, :] = np.fmax(sp[1:, :], ey)
            ok = hit & np.isfinite(sp)
            xs.append(x[ok]); ys.append(y[ok]); sps.append(np.where(ce[ok] > self.min_cos, sp[ok], np.inf))
        x, y, sp = np.concatenate(xs), np.concatenate(ys), np.concatenate(sps)
        self._pts = (x, y, sp, c)
        r = float(max(abs(x.min()), abs(x.max()), abs(y.min()), abs(y.max())))
        self.bbox = (dict(x=(-r, r), y=(-r, r)) if polar else
                     dict(lon_c=c, dlon=(float(x.min()), float(x.max())), lat=(float(y.min()), float(y.max()))))

    def usable_limit(self, deg):
        """Largest spacing (degrees of map between neighbouring camera samples) that is used at the map scale `deg`: a camera pixel may be
        stretched up to MAP_MAX_STRETCH times its size at the sub-point, and at a coarse scale up to MAP_DENSE_LIMIT map pixels."""
        native = float(np.degrees(IFOV_RAD * max(self.alt_km, 1.0) / self.radii[0]))
        return max(self.stretch * native, MAP_DENSE_LIMIT * deg)

    def resolution(self):
        """Typical distance (degrees of map) between neighbouring camera samples of the usable data: the median over the samples, so it
        follows what the image really resolves, not only its finest spot below the spacecraft."""
        sp = self._pts[2]
        good = (sp > 0) & (sp < self.usable_limit(0.0))
        return float(np.median(sp[good])) if good.any() else None

    def full_extent(self):
        """Bounding box of all data within the stretch limit (independent of the map scale)."""
        x, y, sp, c = self._pts
        good = sp < self.usable_limit(0.0)
        if not good.any():
            return self.bbox
        x0, x1, y0, y1 = float(x[good].min()), float(x[good].max()), float(y[good].min()), float(y[good].max())
        if self.proj["kind"] == "polar":
            r = max(abs(x0), abs(x1), abs(y0), abs(y1))
            return dict(x=(-r, r), y=(-r, r))
        return dict(lon_c=c, dlon=(x0, x1), lat=(max(-90.0, y0), min(90.0, y1)))

    def fit(self, long_px, limit=None, pad=1.04):
        """Choose the map scale: the finest one, but not finer than the camera, at which the usable data fit into `long_px` pixels along the
        longer side. Data seen at a grazing angle are not left out to keep the scale coarse: render.py spreads each camera sample over its
        spacing, so the scale does not depend on how much of an image lies near the limb. Sets the bbox to the usable data and returns
        (deg_per_px, long_px_used); `limit` is accepted for compatibility and not used."""
        rel, la, sp, c = self._pts
        native = float(np.degrees(IFOV_RAD * max(self.alt_km, 1.0) / self.radii[0]))
        best = None
        for deg in np.geomspace(native, 2.0, 160):
            good = sp < self.usable_limit(deg)
            if good.sum() < 50:
                continue
            lo0, lo1, la0, la1 = rel[good].min(), rel[good].max(), la[good].min(), la[good].max()
            if self.proj["kind"] == "polar":                  # the pole stays at the centre of a square canvas
                r = max(abs(lo0), abs(lo1), abs(la0), abs(la1)); lo0, lo1, la0, la1 = -r, r, -r, r
            span = max((lo1 - lo0) * self.proj.get("kx", 1.0), la1 - la0) * pad
            if span / deg <= long_px:
                best = (deg, lo0, lo1, la0, la1, span / deg)
                break
        if best is None:                                      # the data do not fit even at 2 degrees per pixel
            return None
        deg, lo0, lo1, la0, la1, used = best
        if self.proj["kind"] == "polar":
            r = float(max(abs(lo0), abs(lo1), abs(la0), abs(la1)))
            self.bbox = dict(x=(-r, r), y=(-r, r))
        else:
            self.bbox = dict(lon_c=c, dlon=(float(lo0), float(lo1)), lat=(max(-90.0, float(la0)), min(90.0, float(la1))))
        return deg, used


def map_aspect(lat0, lat1, lon_span):
    """East-west scale of a flat map relative to its north-south scale. A regional map is drawn true to shape at its middle latitude,
    cos(latitude) narrower than plate carree, which takes much of the sideways stretching out of high latitudes; a map that goes round
    (most of) the planet keeps 1."""
    if lon_span >= 300.0:
        return 1.0
    return max(float(np.cos(np.radians(0.5 * (lat0 + lat1)))), 0.5)


class MapLens:
    """Flat planetographic map (equirectangular, north up, east longitude to the right) or, near a pole, a polar stereographic map,
    fitted to the part of Jupiter the image saw.
    forward(d, t): J2000 directions of frame t -> pixel, by intersecting the rays with Jupiter's ellipsoid (misses give NaN).
    For a polar map lon_c / lat_c are the plane coordinates (degrees of arc at the pole) of the map centre."""
    is_map = True
    wraps_x = False

    def __init__(self, geo, width, height, pad=0.02):
        self.geo, self.w, self.h = geo, int(width), int(height)
        self.proj = geo.proj
        self.polar = self.proj["kind"] == "polar"
        self.kx = 1.0 if self.polar else self.proj.get("kx", 1.0)
        if self.polar:
            b = geo.bbox or dict(x=(0.0, 1.0), y=(0.0, 1.0))
            xs, ys = (b["x"][1] - b["x"][0]) * (1 + 2 * pad), (b["y"][1] - b["y"][0]) * (1 + 2 * pad)
            self.lon_c, self.lat_c = 0.5 * (b["x"][0] + b["x"][1]), 0.5 * (b["y"][0] + b["y"][1])
        else:
            b = geo.bbox or dict(lon_c=0.0, dlon=(0.0, 1.0), lat=(0.0, 1.0))
            xs, ys = (b["dlon"][1] - b["dlon"][0]) * self.kx * (1 + 2 * pad), (b["lat"][1] - b["lat"][0]) * (1 + 2 * pad)
            self.lon_c = b["lon_c"] + 0.5 * (b["dlon"][0] + b["dlon"][1])          # map centre
            self.lat_c = 0.5 * (b["lat"][0] + b["lat"][1])
        self.deg_px = max(xs / self.w, ys / self.h)
        if getattr(geo, "fixed_grid", None) is not None:                       # a mosaic: every image on the same grid
            self.lon_c, self.lat_c, self.deg_px = geo.fixed_grid
        self.native_deg_px = float(np.degrees(IFOV_RAD * max(geo.alt_km, 1.0) / geo.radii[0]))   # one camera pixel at the sub-spacecraft point

    def extent(self):
        hw, hh = 0.5 * self.w * self.deg_px, 0.5 * self.h * self.deg_px
        if self.polar:
            return dict(proj="polar", pole=self.proj["pole"], lon_ref=self.proj["lon0"], x=(self.lon_c - hw, self.lon_c + hw),
                        y=(self.lat_c - hh, self.lat_c + hh), deg_per_px=self.deg_px)
        return dict(lon=(self.lon_c - hw / self.kx, self.lon_c + hw / self.kx), lat=(self.lat_c - hh, self.lat_c + hh), deg_per_px=self.deg_px,
                    aspect=self.kx)

    def forward(self, d, t=0, emission=False):
        g = self.geo
        P, hit = ray_ellipsoid(g.o_bf[t], d @ g.rbf[t], g.radii)
        lon, lat = g.lonlat(P)
        if self.polar:
            px, py = polar_xy(lon, lat, self.proj["pole"], self.proj["lon0"])
            X = np.where(hit, (px - self.lon_c) / self.deg_px + 0.5 * self.w, np.nan)
            Y = np.where(hit, (self.lat_c - py) / self.deg_px + 0.5 * self.h, np.nan)
        else:
            rel = (lon - self.lon_c + 180.0) % 360.0 - 180.0
            X = np.where(hit, rel * self.kx / self.deg_px + 0.5 * self.w, np.nan)
            Y = np.where(hit, (self.lat_c - lat) / self.deg_px + 0.5 * self.h, np.nan)
        if emission:
            return X, Y, g.cos_emission(P, t)
        return X, Y

    def inverse(self, X, Y):
        raise NotImplementedError("the map lens renders with the forward splat only")


def make_lens(cfg, geo=None):
    if cfg.lens == "fisheye":
        return FisheyeLens(cfg.width, cfg.height, cfg.fov)
    if cfg.lens == "cylindrical":
        if geo is None:
            raise ValueError("the cylindrical map needs the spacecraft geometry (MapGeo)")
        return MapLens(geo, cfg.width, cfg.height)
    raise ValueError("lens must be 'fisheye' or 'cylindrical'")
