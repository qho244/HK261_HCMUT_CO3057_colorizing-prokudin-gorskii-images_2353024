# Automatic Colorization of the Prokudin-Gorskii Glass Plates via Multi-Scale Channel Alignment

Course assignment — Digital Image Processing and Computer Vision (CO3057), HK261.
Student: Hồ Minh Quốc (2353024). The report is `report.docx`.

Each glass plate holds three exposures taken through blue, green and red filters (top to
bottom). The program splits the plate, finds the translation of G and R relative to B with
a coarse-to-fine search that maximises the zero-mean normalised cross-correlation (ZNCC) of
gradient magnitudes, stacks the channels and post-processes the colour image. Every
alignment routine (Gaussian/Sobel filters, downsampling, SSD/NCC/ZNCC, search, pyramid,
phase correlation, border cropping, colour balance) is written from scratch with NumPy.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.11 on Windows 11 (details in `results/tables/environment.csv`).

## Run

```bash
python run_all.py                 # tests, data download, E1-E9, all figures (about 1.5 hours on 16 threads)
python run_all.py --only tests e6 # selected steps
python -m pytest -q tests         # unit tests only
python -m src.colorize data/plates/emir.jpg -o emir_color.jpg            # one plate
python -m src.colorize data/plates_tif/emir.tif -o emir.jpg --white-balance
```

`run_all.py` downloads the Library of Congress scans listed in `data/SOURCES.csv` into
`data/plates_tif/` (about 35 MB each, not included in the submission). If the download
fails, fetch the `tif_url` of each row by hand into that folder.

## Layout

| Path | Content |
|---|---|
| `src/io_utils.py` | read/write images, split a plate into B, G, R |
| `src/filters.py` | Gaussian kernel, separable convolution, Sobel, gradient magnitude, downsampling, pyramid |
| `src/metrics.py` | SSD, NCC, ZNCC |
| `src/align.py` | exhaustive search, coarse-to-fine pyramid alignment, shift convention |
| `src/phase.py` | phase correlation (FFT), Hann window, parabolic sub-pixel peak |
| `src/postprocess.py` | wrap-around crop, automatic border crop, contrast stretch, gray-world balance |
| `src/synth.py` | synthetic plates with known shifts (also rotation/scale for E4) |
| `src/colorize.py` | command-line pipeline |
| `experiments/` | one script per experiment (E1-E9; `e6_local.py` measures local residuals of the real plates) and the figure scripts |
| `tests/test_align.py` | unit tests |
| `data/` | `SOURCES.csv`, download script, small LoC JPEG plates, colour references, E7 scene images, `ground_truth.csv`, `e6_visual_rating.csv` |
| `results/` | `tables/*.csv`, `figures/*.png`, `images/` (colourised plates, crops), `logs/` |

## Method in one paragraph

The plate is cut into three equal frames (B, G, R from top to bottom). For G and R, a Gaussian
pyramid is built (blur σ = 1, halve until the longer side is at most 500 px). At the coarsest
level every shift within ±10 % of the short side is scored; at each finer level the doubled
estimate is refined within ±2 px. The score is the ZNCC of Sobel gradient magnitudes (after a
σ = 1.5 Gaussian), computed only on the interior of the frame (10 % margin ignored), with
summed-area tables so that a score costs one pass over the pixels. The channels are shifted,
stacked as RGB, cropped (wrap-around rows/columns and plate borders) and contrast-stretched.

## Conventions

* A shift `(dx, dy)` is applied **to** the G or R channel to match B:
  `aligned(x, y) = channel(x - dx, y - dy)`; `dx > 0` moves right, `dy > 0` moves down.
* Library alignment functions (OpenCV) are used **only** in
  `experiments/e8_compare_libraries.py` as a baseline.

## Data and credits

* Glass plates: *Prokudin-Gorskiĭ photograph collection, Library of Congress, Prints and
  Photographs Division* (public domain). Per-plate URLs: `data/SOURCES.csv`.
* `data/reference_colour/`: colour composites of LoC plates taken from a public CS194-26
  student repository, used only as colour sources for synthetic plates — see the README in
  that folder. They are not photographs taken by the student.
* `data/scene_images/`: eight scene-type images used in E7. They were supplied by the student but
  are AI-generated (they carry a generator watermark), so they are **not** camera photographs;
  see the README in that folder.
