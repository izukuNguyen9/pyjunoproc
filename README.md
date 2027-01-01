# pyjunoproc

Turn raw JunoCam images into pictures you can look at.

JunoCam, the camera on NASA's Juno spacecraft, records long strips while the spacecraft spins. pyjunoproc puts those strips back
together: a view of Jupiter or one of its moons, or a flat map of the planet, with the three colour channels lined up and the colour
balanced. It runs from the command line or as a Python library.

It started as a port of Kevin M. Gill's [junocam_processing](https://github.com/kmgill/junocam_processing) and has since gained its own
registration steps, mosaics, map grids and a view for long exposures of moons.

## Installation

You need Python 3.9 or newer.

```bash
git clone https://github.com/izukuNguyen9/pyjunoproc.git
cd pyjunoproc
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e .
pyjunoproc --version
```

`pip install -e ".[fast]"` also installs numba, which speeds up the projection.

## Quick start

1. Pick an image in the [JunoCam gallery](https://www.missionjuno.swri.edu/junocam/processing) and download its image set and data set.
2. Unzip both into one folder.
3. Run:

```bash
pyjunoproc process -v --search-dir <folder> -o out
```

The result is a 16-bit TIFF, `out/<name>-processed.tiff`.

The first run needs a network connection: the SPICE kernels that describe where Juno was and where it was looking (about 50 MB per
image, more for a map) are downloaded from NASA's NAIF server into `./kernels` and reused afterwards.

## Usage

```bash
pyjunoproc process -i X-raw.png -m X-Metadata.json                     # a fisheye view
pyjunoproc process -i X-raw.png -m X-Metadata.json -w 4096             # larger
pyjunoproc process -i X-raw.png -m X-Metadata.json -l cylindrical      # a flat map, north up
pyjunoproc process -i X-raw.png -m X-Metadata.json -g                  # with latitude and longitude lines
pyjunoproc process -i data/raw -m data/metadata -o out                 # whole folders, paired by name
pyjunoproc mosaic  -i data/ -o out                                     # one map from a whole perijove
```

`-v` shows progress and timings, and `-F` gives a quick preview.

### Options

Most images need no options. Short flags are case-sensitive.

| Flag | Meaning |
|---|---|
| `-i`, `--inputs` | Raw `*-raw.png` files or folders that contain them |
| `-m`, `--metadata` | `*-Metadata.json` files or folders (found by name if omitted) |
| `-o`, `--output` | Output folder (next to the raw file if omitted) |
| `--search-dir` | Folder to search when `-i` is omitted |
| `--config` | JSON file with settings; flags on the command line take priority |
| `-d`, `--decorrelated` | Stretch each colour band on its own to bring out colour differences |
| `-v`, `--verbose` | Show progress and timings |
| `-k`, `--kernel-dir` | Where the SPICE kernels are kept |
| `-p`, `--predicted` | Use predicted instead of reconstructed pointing |
| `-F`, `--fast` | Quick preview, without calibration and at half the sampling |
| `-l`, `--lens` | `fisheye` or `cylindrical` |
| `-f`, `--fov` | Fisheye field of view in degrees (fitted if omitted) |
| `-w`, `--width` | Output width in pixels |
| `-H`, `--height` | Output height in pixels |
| `-P`, `--pitch` | Tilt the view up, in degrees |
| `-y`, `--yaw` | Turn the view right, in degrees |
| `-r`, `--roll` | Rotate the view, in degrees |
| `-g`, `--grid` | Draw a latitude and longitude grid |

The other commands (`kernels`, `decompand`, `calibrate`, `infill`, `hpc`, `weights`, `triplet-count`, `center-of-mass`) run single steps.
`pyjunoproc <command> -h` describes each.

Finer settings, such as timing offsets and thresholds, are the fields of `Config` in [`config.py`](src/pyjunoproc/config.py), where each
one is explained. Change them from Python, or list them in a JSON file passed to `--config`, for example `{"kflow": false}`.

## What to expect

**Fisheye views** look along the camera axis, so the planet is not necessarily centred. The picture is cut to the planet and any moons.

**Maps** are cropped to the area with data. A map of a region is narrowed to its middle latitude, so high
latitudes are stretched less (a degree of longitude is then drawn narrower than a degree of latitude). Close to a pole maps switch to
a polar projection on their own. Detail cannot exceed what the
camera recorded: asking for a larger size only adds pixels.

**Mosaics** combine images of one perijove. The size of a mosaic map follows the resolution of its images, up to 6000 px and to
what fits in memory (more images give a smaller map; the log says when this happens); `-w` sets it. Add `-a` to include the data
near the limb and the poles, which is smeared and dim but covers more. For a moon, or any view you do not want as a map, use
`mosaic -l fisheye`; this works best with images taken from far away.

**Moons** need one extra file for good results: a `jup*.bsp` satellite ephemeris from NAIF's
[`generic_kernels/spk/satellites`](https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/), placed in `kernels/spk/`. It is
large, so it is not downloaded automatically. Without it you may see colour fringes.

**Long exposures of a moon**, taken to see the night side lit by Jupiter, have an overexposed day side and often streaks of spilled charge.
These are detected automatically. The picture keeps the brightness of the raw image, with the channels aligned, a partial white balance and
cleaned edges. The overexposed areas and streaks stay, and colours at the edge of the body are cosmetic rather than measured.

Check the terminal for lines starting with `WARNING:`. They tell you when a step could not be done well.

## Python

```python
from pyjunoproc import Config, process_image

result = process_image("X-raw.png", "X-Metadata.json", Config(kernel_dir="kernels"), out_path="out.tiff")
print(result.info["warnings"])
```

## Google Colab

A free CPU runtime is enough. Upload the two zip files of an image to `/content/data`, then:

```
!git clone https://github.com/izukuNguyen9/pyjunoproc.git /content/pyjunoproc
!pip install -q -e "/content/pyjunoproc[fast]"
!unzip -q -o "/content/data/*.zip" -d /content/data
!pyjunoproc process -v --search-dir /content/data -o /content/out
```

## Something wrong? Open an issue

If a run fails or a picture looks wrong, please [open an issue](https://github.com/izukuNguyen9/pyjunoproc/issues). It helps a lot to include:

* the image ID, for example `JNCE_2024165_62C00103_V01`
* the command you ran
* the full terminal output with `-v`
* a screenshot with the problem marked, if it is something you can see
* your operating system and Python version

Ideas and questions are welcome there too.

## Credits

* Kevin M. Gill, [junocam_processing](https://github.com/kmgill/junocam_processing) and [sciimg](https://github.com/kmgill/sciimg):
  the processing chain, camera model and calibration files.
* Bjorn Jonsson: the per-perijove colour corrections, taken from his plots on the
  [Mission Juno Think Tank](https://www.missionjuno.swri.edu/junocam/think-tank?id=81).
* NASA NAIF for the SPICE kernels, and the Juno mission for the images.

## License

[MIT](LICENSE).
