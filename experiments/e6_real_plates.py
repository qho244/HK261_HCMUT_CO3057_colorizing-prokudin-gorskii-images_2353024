"""E6 - Results on real Prokudin-Gorskii plates (Library of Congress scans).

For every plate in data/SOURCES.csv: estimate the G and R shifts with the main method and
three alternatives, time them, colourise with the main method, save the result and 100 %
crops (centre and four corners). There is no ground truth: agreement between methods is
reported, and the visual rating in data/e6_visual_rating.csv was made by the author by
inspecting the 100 % crops written here.
"""
import time
from pathlib import Path

import numpy as np

from common import DATA, FIGURES, IMAGES, TABLES, estimate, log, plot_style, pool_map, read_csv, write_csv

from src.align import apply_shift
from src.io_utils import read_gray, save_image, split_plate
from src.postprocess import auto_crop, contrast_stretch, crop_wrap

METHODS = ["zncc-grad", "zncc-int", "ssd-int", "phase-grad", "zncc-grad-r15"]  # last one: ablation
OUT = IMAGES / "e6"
CROP = 300


def plate_path(row) -> tuple[Path, str]:
    tif = DATA / "plates_tif" / row["file"]
    if tif.exists():
        return tif, "tif"
    return DATA / "plates" / (Path(row["file"]).stem + ".jpg"), "jpg"


def crops_of(img: np.ndarray, size: int = CROP, inset: float = 0.12) -> dict:
    h, w = img.shape[:2]
    s = min(size, h // 3, w // 3)
    iy, ix = int(inset * h), int(inset * w)
    return {"centre": img[h // 2 - s // 2 : h // 2 + s // 2, w // 2 - s // 2 : w // 2 + s // 2],
            "top-left": img[iy : iy + s, ix : ix + s], "top-right": img[iy : iy + s, w - ix - s : w - ix],
            "bottom-left": img[h - iy - s : h - iy, ix : ix + s],
            "bottom-right": img[h - iy - s : h - iy, w - ix - s : w - ix]}


def colourise(plate, gs, rs):
    b, g, r = split_plate(plate)
    rgb = np.dstack([apply_shift(r, *rs), apply_shift(g, *gs), b])
    rgb, wrap = crop_wrap(rgb, [gs, rs])
    rgb, border = auto_crop(rgb)
    return contrast_stretch(rgb), wrap, border


def task(row):
    stem = Path(row["file"]).stem
    path, kind = plate_path(row)
    t0 = time.perf_counter()
    plate = read_gray(path)
    t_read = time.perf_counter() - t0
    b, g, r = split_plate(plate)
    rows, shifts = [], {}
    for m in METHODS:
        estimate.last_at_bound = False
        gdx, gdy, tg, _ = estimate(m, g, b)
        g_bound = estimate.last_at_bound
        estimate.last_at_bound = False
        rdx, rdy, tr, _ = estimate(m, r, b)
        r_bound = estimate.last_at_bound
        shifts[m] = ((gdx, gdy), (rdx, rdy))
        rows.append(dict(plate=stem, loc_id=row["loc_id"], source=kind, height=plate.shape[0], width=plate.shape[1],
                         method=m, g_dx=gdx, g_dy=gdy, r_dx=rdx, r_dy=rdy, align_seconds=tg + tr,
                         read_seconds=t_read, g_at_bound=g_bound, r_at_bound=r_bound))
    gs, rs = shifts["zncc-grad"]
    t1 = time.perf_counter()
    final, wrap, border = colourise(plate, gs, rs)
    t_post = time.perf_counter() - t1
    save_image(OUT / f"{stem}.jpg", final, max_side=1800)
    for name, c in crops_of(final).items():
        save_image(OUT / "crops" / f"{stem}_{name}.png", c)
    # composites of alternative methods whose estimate differs from the main one by > 2 px
    for m in METHODS[1:]:
        (ag, ar) = shifts[m]
        if max(np.hypot(ag[0] - gs[0], ag[1] - gs[1]), np.hypot(ar[0] - rs[0], ar[1] - rs[1])) > 2:
            alt, _, _ = colourise(plate, ag, ar)
            save_image(OUT / "disagree" / f"{stem}_{m}.jpg", alt, max_side=1800)
            for name, c in crops_of(alt).items():
                save_image(OUT / "disagree" / f"{stem}_{m}_{name}.png", c)
    # naive overlay (no alignment) for comparison
    naive = contrast_stretch(np.dstack([r, g, b]))
    save_image(OUT / "naive" / f"{stem}_naive.jpg", naive, max_side=1200)
    for d in rows:
        d["post_seconds"] = t_post
        d["crop_wrap_tblr"] = " ".join(map(str, wrap))
        d["crop_border_tblr"] = " ".join(map(str, border))
    return rows


def small_jpg_task(row):
    """Main method on the small LoC JPEG (~400 x 1024) for a resolution-consistency check."""
    stem = Path(row["file"]).stem
    plate = read_gray(DATA / "plates" / f"{stem}.jpg")
    b, g, r = split_plate(plate)
    gdx, gdy, tg, _ = estimate("zncc-grad", g, b)
    rdx, rdy, tr, _ = estimate("zncc-grad", r, b)
    return dict(plate=stem, height=plate.shape[0], width=plate.shape[1], g_dx=gdx, g_dy=gdy, r_dx=rdx, r_dy=rdy,
                align_seconds=tg + tr)


def run():
    sources = read_csv(DATA / "SOURCES.csv")
    log(f"E6: {len(sources)} plates")
    rows = [r for rs in pool_map(task, sources, processes=1) for r in rs]  # sequential: clean timings
    write_csv(TABLES / "e6_offsets.csv", rows)
    small = pool_map(small_jpg_task, sources, processes=6)
    big = {r["plate"]: r for r in rows if r["method"] == "zncc-grad"}
    for s in small:
        bg = big[s["plate"]]
        f = bg["height"] / s["height"]
        s["scale_to_tif"] = f
        s["tif_minus_scaled_jpg_g"] = float(np.hypot(bg["g_dx"] - f * s["g_dx"], bg["g_dy"] - f * s["g_dy"]))
        s["tif_minus_scaled_jpg_r"] = float(np.hypot(bg["r_dx"] - f * s["r_dx"], bg["r_dy"] - f * s["r_dy"]))
    write_csv(TABLES / "e6_small_jpg.csv", small)
    agreement(rows)
    figures(sources)


def agreement(rows):
    """Distance between each alternative's estimate and the main method's, per plate."""
    by = {}
    for r in rows:
        by.setdefault(r["plate"], {})[r["method"]] = r
    out = []
    for plate, d in by.items():
        main = d["zncc-grad"]
        rec = dict(plate=plate)
        for m in METHODS[1:]:
            o = d[m]
            rec[f"{m}_vs_main_g"] = float(np.hypot(o["g_dx"] - main["g_dx"], o["g_dy"] - main["g_dy"]))
            rec[f"{m}_vs_main_r"] = float(np.hypot(o["r_dx"] - main["r_dx"], o["r_dy"] - main["r_dy"]))
        out.append(rec)
    write_csv(TABLES / "e6_agreement.csv", out)


def figures(sources):
    plt = plot_style()
    from PIL import Image

    stems = [Path(s["file"]).stem for s in sources]
    # gallery
    cols = 5
    rows = (len(stems) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.45 * rows))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, s in zip(axes.ravel(), stems):
        ax.imshow(Image.open(OUT / f"{s}.jpg"))
        ax.set_title(s.replace("_", " "), fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e6_gallery.png", dpi=200)
    plt.close(fig)
    # 100 % crops for selected plates
    for stem in ("emir", "kivach", "schoolboys", "mullah", "market"):
        if not (OUT / "crops" / f"{stem}_centre.png").exists():
            continue
        names = ["top-left", "top-right", "centre", "bottom-left", "bottom-right"]
        fig, axes = plt.subplots(1, 5, figsize=(11, 2.5))
        for ax, n in zip(axes, names):
            ax.imshow(Image.open(OUT / "crops" / f"{stem}_{n}.png"))
            ax.set_title(n, fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(FIGURES / f"fig_e6_crops_{stem}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    run()
