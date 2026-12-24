"""Command-line colourisation of a Prokudin-Gorskii plate.

Example:
    python -m src.colorize data/plates/emir.jpg -o results/images/emir.jpg
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

from .align import align_pyramid, apply_shift
from .io_utils import read_gray, save_image, split_plate
from .phase import phase_correlation
from .postprocess import auto_crop, contrast_stretch, crop_wrap, gray_world

METHODS = {
    # name: (metric, feature) for the pyramid aligner, or "phase"
    "zncc-grad": ("zncc", "gradient"),
    "zncc-int": ("zncc", "intensity"),
    "ncc-int": ("ncc", "intensity"),
    "ncc-grad": ("ncc", "gradient"),
    "ssd-int": ("ssd", "intensity"),
    "ssd-grad": ("ssd", "gradient"),
    "phase-grad": "phase",
}


def estimate_shift(mov, ref, method="zncc-grad", **kw):
    """Return (dx, dy) to apply to `mov` so that it matches `ref`."""
    spec = METHODS[method]
    if spec == "phase":
        r = phase_correlation(mov, ref, feature="gradient", sigma_feat=kw.get("sigma_feat", 1.5))
        return int(round(r.dx)), int(round(r.dy))
    metric, feature = spec
    r = align_pyramid(mov, ref, metric=metric, feature=feature, **kw)
    return r.dx, r.dy


@dataclass
class ColorizeResult:
    raw: np.ndarray          # aligned RGB, before any post-processing
    final: np.ndarray        # after enabled post-processing steps
    g_shift: tuple
    r_shift: tuple
    seconds: float
    crops: dict


def colorize(plate: np.ndarray, method="zncc-grad", wrap_crop=True, border_crop=True,
             contrast=True, white_balance=False, **kw) -> ColorizeResult:
    t0 = time.perf_counter()
    b, g, r = split_plate(plate)
    g_shift = estimate_shift(g, b, method, **kw)
    r_shift = estimate_shift(r, b, method, **kw)
    seconds = time.perf_counter() - t0
    rgb = np.dstack([apply_shift(r, *r_shift), apply_shift(g, *g_shift), b])
    out, crops = rgb, {}
    if wrap_crop:
        out, crops["wrap"] = crop_wrap(out, [g_shift, r_shift])
    if border_crop:
        out, crops["border"] = auto_crop(out)
    if contrast:
        out = contrast_stretch(out)
    if white_balance:
        out = gray_world(out)
    return ColorizeResult(rgb, out, g_shift, r_shift, seconds, crops)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plate", help="plate scan (.tif or .jpg), frames stacked B, G, R from top")
    ap.add_argument("-o", "--output", default=None, help="output image path (.jpg)")
    ap.add_argument("--method", default="zncc-grad", choices=sorted(METHODS))
    ap.add_argument("--white-balance", action="store_true", help="apply gray-world white balance")
    ap.add_argument("--no-crop", action="store_true", help="disable automatic border crop")
    args = ap.parse_args(argv)
    res = colorize(read_gray(args.plate), args.method, border_crop=not args.no_crop,
                   white_balance=args.white_balance)
    print(f"G shift (dx, dy) = {res.g_shift}   R shift (dx, dy) = {res.r_shift}   "
          f"alignment time = {res.seconds:.2f} s")
    if args.output:
        save_image(args.output, res.final)
        print("saved", args.output)


if __name__ == "__main__":
    main()
