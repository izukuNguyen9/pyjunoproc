"""Find (and optionally download) the NAIF Juno kernels a JunoCam frame needs, driven by its metadata.

Layout under kernel_dir mirrors NAIF:  ck/ fk/ ik/ lsk/ pck/ sclk/ spk/
Selection uses only UTC dates from the metadata and the dates encoded in CK file names,
so it needs no SPICE call and can run before any kernel is loaded.

Base kernels : the names kmgill pins (juno_v12.tf, juno_junocam_v03.ti, ...) when present, otherwise the
               highest version found. LSK and SCLK always take the newest (they are cumulative).
CK           : reconstructed (juno_sc_rec_YYMMDD_YYMMDD_vNN.bc) overlapping [START_TIME, STOP_TIME];
               highest vNN per date range. If reconstructed data do not cover the frame (they lag the
               mission by weeks) and predicted_fallback is on, predicted (juno_sc_raw_*) is used and logged."""
from ._log import stderr_log
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta

NAIF_URL = "https://naif.jpl.nasa.gov/pub/naif/JUNO/kernels"
# LSK / SCLK are also published in the PDS archive; used when the main directory has no matching file
PDS_URL = "https://naif.jpl.nasa.gov/pub/naif/pds/data/jno-j_e_ss-spice-6-v1.0/jnosp_1000/data"
FMT = "%Y-%m-%dT%H:%M:%S.%f"

# category -> (sub-directory, file-name regex, pinned name or None = always newest)
BASE = {
    "pck":  ("pck",  r"^pck\d{5}\.tpc$",             "pck00010.tpc"),
    "fk":   ("fk",   r"^juno_v\d+\.tf$",             "juno_v12.tf"),
    "ik":   ("ik",   r"^juno_junocam_v\d+\.ti$",     "juno_junocam_v03.ti"),
    "lsk":  ("lsk",  r"^.+\.tls$",                    None),      # any leap-second kernel; newest number wins
    "sclk": ("sclk", r"^jno_sclkscet[._]\d+\.tsc$",   None),      # JUNO clock only (see pick_base: never e.g. Cassini's cas00172.tsc)
    "spk":  ("spk",  r"^juno_struct_v\d+\.bsp$",     "juno_struct_v04.bsp"),
}
CK_REC = re.compile(r"^juno_sc_rec_(\d{6})_(\d{6})_v(\d+)\.bc$")
CK_PRE = re.compile(r"^juno_sc_raw_(\d{6})_(\d{6})\.bc$")
SPK_TRAJ = re.compile(r"^spk_(rec|pre)_(\d{6})_(\d{6})_(\d{6})(?:_\w+)?\.bsp$")      # Juno trajectory (needed for map projection)


@dataclass
class Plan:
    base: list = field(default_factory=list)      # absolute paths, load order
    cks: list = field(default_factory=list)       # absolute paths, load order (later wins)
    ck_kind: str = ""                             # "reconstructed" | "predicted"
    notes: list = field(default_factory=list)


def _numkey(name):
    return tuple(int(x) for x in re.findall(r"\d+", name))


def pick_base(names, cat):
    """Pinned name if listed, else the highest-numbered match, else None."""
    sub, rx, pinned = BASE[cat]
    if pinned and pinned in names:
        return pinned
    hits = [n for n in names if re.match(rx, n, re.IGNORECASE)]
    if not hits and cat == "sclk":                       # other Juno-named clock kernels, but never another mission's (cas*, ...)
        hits = [n for n in names if re.match(r"^juno?_.*\.tsc$", n, re.IGNORECASE)]
    return max(hits, key=_numkey) if hits else None


def _ck_entries(names, predicted):
    rx = CK_PRE if predicted else CK_REC
    out = []
    for n in names:
        m = rx.match(n)
        if m:
            d1 = datetime.strptime(m.group(1), "%y%m%d")
            d2 = datetime.strptime(m.group(2), "%y%m%d") + timedelta(days=1)   # file end + 1 day (kmgill slack)
            ver = int(m.group(3)) if not predicted else 0
            out.append((d1, d2, ver, n))
    return out


def select_cks(names, start, stop, predicted=False):
    """CK files overlapping [start, stop] (datetimes, UTC); highest version per date range.
    Returns (file names sorted by start date, fully_covered)."""
    best = {}
    for d1, d2, ver, n in _ck_entries(names, predicted):
        if d1 <= stop and start <= d2:
            k = (d1, d2)
            if k not in best or ver > best[k][0]:
                best[k] = (ver, n)
    keys = sorted(best)
    files = [best[k][1] for k in keys]

    def covered(t):
        return any(a <= t <= b for a, b in keys)
    return files, bool(keys) and covered(start) and covered(stop)


def select_traj_spk(names, start, stop):
    """Juno trajectory SPK covering [start, stop]: reconstructed (spk_rec_*) preferred over predicted (spk_pre_*), newest
    creation date first. Returns a file name or None."""
    best = None
    for n in names:
        m = SPK_TRAJ.match(n)
        if not m:
            continue
        d1 = datetime.strptime(m.group(2), "%y%m%d")
        d2 = datetime.strptime(m.group(3), "%y%m%d") + timedelta(days=1)
        if d1 <= start and stop <= d2:
            key = (m.group(1) == "rec", m.group(4))
            if best is None or key > best[0]:
                best = (key, n)
    return best[1] if best else None


# ---------------------------------------------------------------- network
def parse_listing(html):
    """File names from an Apache/NAIF directory index page."""
    names = []
    for h in re.findall(r'href="([^"]+)"', html):
        if h.startswith(("?", "/", "#")) or h.endswith("/") or "://" in h:
            continue
        names.append(h)
    return names


def list_remote(sub, base_url=NAIF_URL, timeout=60, retries=3):
    url = f"{base_url.rstrip('/')}/{sub}/"
    req = urllib.request.Request(url, headers={"User-Agent": "pyjunoproc"})
    for k in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return parse_listing(r.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError) as e:            # a dropped connection is retried; a refusal (HTTP 403/404) is not
            if k == retries or (isinstance(e, urllib.error.HTTPError) and e.code in (403, 404)):
                raise
            time.sleep(2 * k)


def download(url, dest, log=stderr_log, retries=3):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    for k in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pyjunoproc"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                size = int(r.headers.get("Content-Length") or 0)
                log(f"  downloading {os.path.basename(dest)} ({size / 1e6:.1f} MB)" if size else f"  downloading {os.path.basename(dest)}")
                shutil.copyfileobj(r, f, 1 << 20)
            os.replace(tmp, dest)
            return dest
        except (urllib.error.URLError, OSError) as e:
            if os.path.exists(tmp):
                os.remove(tmp)
            if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                raise RuntimeError(f"Download failed: {url}: HTTP {e.code}") from e
            if k == retries:
                raise RuntimeError(f"Download failed: {url}: {e}") from e
            time.sleep(2 * k)


def _local(kernel_dir, sub):
    p = os.path.join(kernel_dir, sub)
    return os.listdir(p) if os.path.isdir(p) else []


GENERIC_LSK_URL = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels"


def _fetch_base(cat, sub, kernel_dir, base_url, remote, log):
    """Download the base kernel of one category. LSK/SCLK are tried at several NAIF locations; every failure is
    recorded so the final error says what was tried. Returns (name or None, source url, list of notes)."""
    sources = [base_url]
    if cat in ("lsk", "sclk"):
        sources.append(PDS_URL)
    if cat == "lsk":
        sources.append(GENERIC_LSK_URL)
    tried = []
    for k, src in enumerate(sources):
        try:
            names = remote(sub) if k == 0 else list_remote(sub, src)
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as e:
            tried.append(f"{src}/{sub}/ unreachable ({e})")
            continue
        name = pick_base(names, cat)
        if name is None:
            tried.append(f"{src}/{sub}/ listed {len(names)} files, none usable (e.g. {names[:3]})")
            continue
        try:
            download(f"{src.rstrip('/')}/{sub}/{name}", os.path.join(kernel_dir, sub, name), log)
        except RuntimeError as e:
            tried.append(str(e))
            continue
        return name, src, tried
    if cat == "lsk":                                                # certain location of the standard LSK
        try:
            download(f"{GENERIC_LSK_URL}/lsk/naif0012.tls", os.path.join(kernel_dir, "lsk", "naif0012.tls"), log)
            return "naif0012.tls", GENERIC_LSK_URL, tried
        except RuntimeError as e:
            tried.append(str(e))
    return None, base_url, tried


# ---------------------------------------------------------------- main entry
def resolve(start_time, stop_time, kernel_dir, predicted=False, predicted_fallback=True,
            fetch=True, base_url=NAIF_URL, log=stderr_log, traj=False):
    """start_time / stop_time: metadata strings (ISO, UTC). Returns a Plan with absolute local paths.
    With fetch=False only the local directory is searched. traj=True also selects the Juno trajectory SPK (needed to place
    the spacecraft for a map projection)."""
    start, stop = datetime.strptime(start_time, FMT), datetime.strptime(stop_time, FMT)
    plan = Plan()
    remote_cache = {}

    def remote(sub):
        if sub not in remote_cache:
            try:
                remote_cache[sub] = list_remote(sub, base_url)
            except (urllib.error.URLError, OSError) as e:
                raise RuntimeError(f"Cannot reach {base_url}/{sub}/ ({e}). Put the kernels in {kernel_dir} by hand "
                                   f"and use fetch_kernels=False in a --config file.") from e
        return remote_cache[sub]

    # base kernels
    missing = []
    tried_notes = []
    for cat, (sub, _rx, _pin) in BASE.items():
        name = pick_base(_local(kernel_dir, sub), cat)
        if name is None and fetch:
            name, src, tried = _fetch_base(cat, sub, kernel_dir, base_url, remote, log)
            if name is None:
                tried_notes.append(f"{sub}/: " + "; ".join(tried))
        if name is None:
            missing.append(f"{sub}/ ({cat})")
        else:
            plan.base.append(os.path.join(kernel_dir, sub, name))
    if missing:
        have = {sub: sorted(_local(kernel_dir, sub)) for sub in BASE if sub in [m.split("/")[0] for m in missing]}
        raise FileNotFoundError(f"Base kernels not found in {kernel_dir}: {', '.join(missing)}"
                                + ("" if fetch else " (fetch_kernels is off)")
                                + (f". Tried: {' | '.join(tried_notes)}" if tried_notes else "")
                                + f". Files present there: {have}. Put one .tls (LSK) and one .tsc (SCLK) file in "
                                  f"{kernel_dir}/lsk and /sclk by hand if the server cannot be reached.")

    if traj:                                                          # trajectory SPK for the spacecraft position
        local = _local(kernel_dir, "spk")
        name = select_traj_spk(local, start, stop)
        if name is None and fetch:
            name = select_traj_spk(remote("spk"), start, stop)
            if name:
                download(f"{base_url.rstrip('/')}/spk/{name}", os.path.join(kernel_dir, "spk", name), log)
        if name is not None:
            plan.base.append(os.path.join(kernel_dir, "spk", name))
        else:                                                         # a trajectory kernel placed by hand under another name
            extra = [n for n in local if n.lower().endswith(".bsp") and not n.lower().startswith("juno_struct")]
            if not extra:
                raise FileNotFoundError(f"No Juno trajectory SPK (spk_rec_*.bsp / spk_pre_*.bsp) covers {start_time} .. {stop_time}"
                                        f"{'' if fetch else ' in the local spk/ folder (fetch_kernels is off)'}; a map projection needs it")
            plan.base.extend(os.path.join(kernel_dir, "spk", n) for n in sorted(extra))
            plan.notes.append("trajectory SPK taken from the files found in spk/: " + ", ".join(sorted(extra)))

    if traj:                                                          # satellite ephemerides (jup*.bsp), only if the user put them in spk/
        sats = sorted(n for n in _local(kernel_dir, "spk") if re.match(r"^jup\d+.*\.bsp$", n.lower()))
        if sats:
            plan.base.extend(os.path.join(kernel_dir, "spk", n) for n in sats)
            plan.notes.append("satellite ephemeris found in spk/: " + ", ".join(sats))

    # CK: reconstructed first, predicted as fallback
    order = [True] if predicted else ([False, True] if predicted_fallback else [False])
    for pre in order:
        kind = "predicted" if pre else "reconstructed"
        files, ok = select_cks(_local(kernel_dir, "ck"), start, stop, pre)
        if not ok and fetch:
            rfiles, rok = select_cks(remote("ck"), start, stop, pre)
            if rok or len(rfiles) > len(files):
                files, ok = rfiles, rok
        if ok:
            for n in files:
                dest = os.path.join(kernel_dir, "ck", n)
                if not os.path.exists(dest):
                    download(f"{base_url.rstrip('/')}/ck/{n}", dest, log)
                plan.cks.append(dest)
            plan.ck_kind = kind
            if pre and not predicted:
                plan.notes.append("No reconstructed CK covers this frame yet; using PREDICTED pointing "
                                  "(expect larger registration errors).")
            return plan
    raise FileNotFoundError(
        f"No {'predicted' if predicted else 'reconstructed/predicted'} CK covers {start_time} .. {stop_time}"
        + ("" if fetch else " in the local ck/ folder (fetch_kernels is off)"))
