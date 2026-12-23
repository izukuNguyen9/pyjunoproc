"""PDS/MissionJuno JunoCam *-Metadata.json reader (only the fields the pipeline needs)."""
import json
import re
from dataclasses import dataclass
from datetime import datetime


def _num(s):
    """'0.370 <s>' -> 0.37 ; also accepts plain numbers."""
    if isinstance(s, (int, float)):
        return float(s)
    return float(re.split(r"\s*<", str(s))[0].replace(":", "."))


@dataclass
class Metadata:
    start_time: str            # ISO, UTC, e.g. 2021-02-21T18:29:46.903
    stop_time: str
    interframe_delay: float    # s
    exposure_ms: float
    sample_bit_mode: str       # SQROOT | LIN1 | LIN8 | LIN16
    filters: list
    pj: str
    target: str
    lines: int
    line_samples: int
    raw: dict

    @property
    def n_triplets(self):
        return self.lines // (128 * 3)


def find_pj(d):
    """Perijove number as a string, from the 'PJ' key, the product id (JNCE_2024034_58C00050_V01 -> 58) or the title
    ('PJ32 South Polar Region'); '' if none of them has one."""
    v = str(d.get("PJ", "")).strip()
    m = re.search(r"\d+", v)
    if m:
        return str(int(m.group()))
    for key in ("PRODUCT_ID", "FILE_NAME"):
        m = re.match(r"JNCE_\d{7}_(\d{2})[A-Z]", str(d.get(key, "")))
        if m:
            return str(int(m.group(1)))
    m = re.search(r"\bPJ\s*(\d+)", str(d.get("TITLE", "")))
    return str(int(m.group(1))) if m else ""


def load_metadata(path):
    with open(path) as f:
        d = json.load(f)
    for k in ("START_TIME", "STOP_TIME", "INTERFRAME_DELAY", "SAMPLE_BIT_MODE_ID"):
        if k not in d:
            raise KeyError(f"{path}: missing {k}")
    # validate the timestamps parse (SPICE str2et accepts the ISO form directly)
    datetime.strptime(d["START_TIME"], "%Y-%m-%dT%H:%M:%S.%f")
    datetime.strptime(d["STOP_TIME"], "%Y-%m-%dT%H:%M:%S.%f")
    return Metadata(
        start_time=d["START_TIME"], stop_time=d["STOP_TIME"],
        interframe_delay=_num(d["INTERFRAME_DELAY"]),
        exposure_ms=_num(d.get("EXPOSURE_DURATION", 0)),
        sample_bit_mode=d["SAMPLE_BIT_MODE_ID"],
        filters=list(d.get("FILTER_NAME", [])),
        pj=find_pj(d), target=d.get("TARGET_NAME", ""),
        lines=int(d["LINES"]), line_samples=int(d["LINE_SAMPLES"]), raw=d,
    )
