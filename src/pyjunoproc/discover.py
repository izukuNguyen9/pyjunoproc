"""Find JunoCam raw images and their metadata JSON on disk (PDS-style *-raw.png + *-Metadata.json).

Metadata files are usually named by a number only (10124-Metadata.json), so a raw image is paired with the metadata that
names it inside: its FILE_NAME (or PRODUCT_ID) is the raw image's name. The two files may live in different folders, and
names such as `...-raw (1).png`, left by a repeated download, or a different letter case still match."""
import json
import os
import re

SKIP_DIRS = {"drive", "sample_data", "kernels", "__pycache__", "node_modules", "site-packages"}
_RAW = re.compile(r"-raw(\s*\(\d+\))?\.png$", re.IGNORECASE)
_META = re.compile(r"-metadata(\s*\(\d+\))?\.json$", re.IGNORECASE)
_COPY = re.compile(r"\s*\(\d+\)$")


def _is_raw(name):
    return _RAW.search(name) is not None


def _is_metadata(name):
    return _META.search(name) is not None


def _key(name):
    """Name of an image without folder, extension, ' (1)' copy mark, '-raw' / '-Metadata' suffix and letter case."""
    stem = os.path.splitext(os.path.basename(str(name)))[0].strip()
    stem = _COPY.sub("", stem)
    stem = re.sub(r"-(raw|metadata)$", "", stem, flags=re.IGNORECASE)
    return _COPY.sub("", stem).lower()


def _walk(root, match, max_depth=5):
    """Files under `root` whose name satisfies `match`, in sorted order; hidden and system folders are skipped."""
    root = os.path.abspath(root)
    base = root.rstrip(os.sep).count(os.sep)
    found = []
    for d, dirs, files in os.walk(root):
        depth = d.count(os.sep) - base
        dirs[:] = [x for x in dirs if not x.startswith(".") and x not in SKIP_DIRS] if depth < max_depth else []
        found += [os.path.join(d, f) for f in files if match(f)]
    return sorted(found)


def _by_image(metadata_files):
    """{image key: metadata path} from the FILE_NAME and PRODUCT_ID inside each metadata file; unreadable files are skipped.
    When a file exists twice ('10652-Metadata.json' and '10652-Metadata (1).json') the original is kept."""
    index = {}
    ordered = sorted(metadata_files, key=lambda p: (bool(_COPY.search(os.path.splitext(os.path.basename(p))[0])), p))
    for m in ordered:
        try:
            with open(m) as f:
                data = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for field in ("FILE_NAME", "PRODUCT_ID"):
            if data.get(field):
                index.setdefault(_key(data[field]), m)
    return index


def discover(search_dir=".", skipped=None):
    """Returns list of (raw_path, metadata_path). Raises FileNotFoundError / ValueError with a clear message.
    Raw images that no metadata file names are left out; if a list is given as `skipped` they are appended to it."""
    raws = _walk(search_dir, _is_raw)
    metas = _walk(search_dir, _is_metadata)
    if not raws:
        raise FileNotFoundError(f"No *-raw.png found under {os.path.abspath(search_dir)} (use -i)")
    if not metas:
        raise FileNotFoundError(f"No *-Metadata.json found under {os.path.abspath(search_dir)} (use -m)")
    index = _by_image(metas)
    pairs = [(r, index[_key(r)]) for r in raws if _key(r) in index]
    if skipped is not None:
        skipped.extend(r for r in raws if _key(r) not in index)
    if not pairs and len(raws) == 1 and len(metas) == 1:      # single pair, names do not agree
        return [(raws[0], metas[0])]
    if not pairs:
        raise ValueError("Found raw images but no metadata file names any of them (FILE_NAME or PRODUCT_ID); give -i and -m explicitly.\n  raw: "
                         + "\n       ".join(raws))
    return pairs


def _expand(items, match, what):
    """Files are kept as given; a folder is searched recursively for files that satisfy `match`."""
    out, seen = [], set()
    for item in items:
        if os.path.isdir(item):
            found = _walk(item, match)
            if not found:
                raise FileNotFoundError(f"No {what} found under {os.path.abspath(item)}")
        else:
            found = [item]
        for path in found:
            key = os.path.abspath(path)
            if key not in seen:
                seen.add(key)
                out.append(path)
    return out


def _metadata_near(raw, cache):
    """Metadata of `raw` next to it, or in the folder above (the usual ImageSet/ + DataSet/ layout)."""
    here = os.path.dirname(os.path.abspath(raw))
    for root in (here, os.path.dirname(here)):
        if root not in cache:
            cache[root] = _by_image(_walk(root, _is_metadata, max_depth=3))
        found = cache[root].get(_key(raw))
        if found:
            return found
    return None


def collect(inputs, metadata=None):
    """Build the (raw, metadata) list of a run from what the user gave to -i and -m.

    Both options take files and/or folders (a folder is searched recursively). Every raw image is paired with the metadata
    that names it (FILE_NAME or PRODUCT_ID), taken from the -m files and folders, or - without -m - from next to the raw file
    or the folder above it. Only if two plain lists of files are renamed so that no name agrees are they paired in the order
    given. Duplicates are dropped. Raises FileNotFoundError / ValueError with a message that names the file."""
    inputs, metadata = list(inputs), list(metadata or [])
    for path in inputs + metadata:
        if not os.path.exists(path):
            raise FileNotFoundError(f"No such file or folder: {path}")
    if metadata and all(os.path.isfile(p) for p in inputs + metadata):
        if len(metadata) != len(inputs):
            raise ValueError("-i and -m must list the same number of files (or give folders, or omit -m)")
        index = _by_image(metadata)
        if all(_key(r) in index for r in inputs):                     # the names agree: pair by name, whatever the order
            return [(r, index[_key(r)]) for r in inputs]
        return list(zip(inputs, metadata))                            # renamed files: pair in the order given
    raws = _expand(inputs, _is_raw, "*-raw.png")
    meta_files = _expand(metadata, _is_metadata, "*-Metadata.json") if metadata else []
    pool = _by_image(meta_files)
    if len(raws) == 1 and len(meta_files) == 1:                       # one pair whose names disagree (renamed files)
        return [(raws[0], pool.get(_key(raws[0]), meta_files[0]))]
    jobs, cache = [], {}
    for raw in raws:
        found = pool.get(_key(raw)) or _metadata_near(raw, cache)
        if not found:
            if metadata:
                raise FileNotFoundError(f"No metadata for {raw}: none of the {len(meta_files)} metadata file(s) given with -m names it "
                                        f"(FILE_NAME or PRODUCT_ID)")
            raise FileNotFoundError(f"No metadata for {raw} found next to it or in the folder above (give -m)")
        jobs.append((raw, found))
    if not jobs:
        raise FileNotFoundError("no images found in the given inputs")
    return jobs


def discover_metadata(root, raw_name):
    """Metadata files under `root` that name the raw image `raw_name`."""
    index = _by_image(_walk(root, _is_metadata, max_depth=3))
    found = index.get(_key(raw_name))
    if found:
        yield found
