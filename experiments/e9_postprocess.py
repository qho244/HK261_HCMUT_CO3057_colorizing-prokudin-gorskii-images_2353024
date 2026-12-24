"""E9 - Does each post-processing step help? Uses the shifts found in E6 (no re-alignment)
and shows the image after each step: aligned -> wrap crop -> automatic border crop ->
contrast stretch -> gray-world white balance."""
from pathlib import Path

import numpy as np

from common import DATA, FIGURES, IMAGES, TABLES, log, plot_style, read_csv, write_csv
from e6_real_plates import plate_path

from src.align import apply_shift
from src.io_utils import read_gray, save_image, split_plate
from src.postprocess import auto_crop, contrast_stretch, crop_wrap, gray_world

PLATES = ["emir", "kivach", "peonies", "church"]
OUT = IMAGES / "e9"
STEPS = ["aligned", "wrap crop", "border crop", "contrast", "white balance"]


def stages(plate, gs, rs):
    b, g, r = split_plate(plate)
    s0 = np.dstack([apply_shift(r, *rs), apply_shift(g, *gs), b])
    s1, _ = crop_wrap(s0, [gs, rs])
    s2, _ = auto_crop(s1)
    s3 = contrast_stretch(s2)
    s4 = gray_world(s3)
    return [s0, s1, s2, s3, s4]


def channel_stats(img):
    m = img.reshape(-1, 3).mean(0)
    p1, p99 = np.percentile(img, [1, 99])
    return dict(mean_r=float(m[0]), mean_g=float(m[1]), mean_b=float(m[2]), p1=float(p1), p99=float(p99),
                height=img.shape[0], width=img.shape[1])


def run():
    offs = {r["plate"]: r for r in read_csv(TABLES / "e6_offsets.csv") if r["method"] == "zncc-grad"}
    src = {Path(r["file"]).stem: r for r in read_csv(DATA / "SOURCES.csv")}
    rows = []
    for stem in PLATES:
        if stem not in offs:
            continue
        log(f"E9: {stem}")
        o = offs[stem]
        gs, rs = (int(o["g_dx"]), int(o["g_dy"])), (int(o["r_dx"]), int(o["r_dy"]))
        plate = read_gray(plate_path(src[stem])[0])
        for name, img in zip(STEPS, stages(plate, gs, rs)):
            save_image(OUT / f"{stem}_{name.replace(' ', '_')}.jpg", img, max_side=700)
            rows.append(dict(plate=stem, step=name, **channel_stats(img)))
    write_csv(TABLES / "e9_steps.csv", rows)
    figure()


def figure():
    plt = plot_style()
    from PIL import Image

    plates = [p for p in PLATES if (OUT / f"{p}_aligned.jpg").exists()]
    fig, axes = plt.subplots(len(plates), len(STEPS), figsize=(11, 2.4 * len(plates)))
    for i, p in enumerate(plates):
        for j, s in enumerate(STEPS):
            ax = axes[i, j]
            ax.imshow(Image.open(OUT / f"{p}_{s.replace(' ', '_')}.jpg"))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if i == 0:
                ax.set_title(s, fontsize=9)
            if j == 0:
                ax.set_ylabel(p, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e9_postprocess.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    run()
