"""E7 - Scene-type case study (protocol of Section 6.2 of the spec).

NOTE ON DATA: the eight images in data/scene_images/ were supplied by the student under the
file names of the spec's scene list. They are NOT camera photographs: every file carries the
visible sparkle watermark of an AI image generator and has no camera metadata (see
data/scene_images/README.md). They are used only as colour sources with a known ground truth.
They are stored with 4:4:4 JPEG sampling and have no inherent channel misregistration, which
makes them a useful cross-check of the residual found with the plate-derived references in E1.
Synthetic plate: shift <= 3 % of the short side, gain 0.8-1.2, offset +-0.05, Gaussian noise
sigma 0.01, black border; three fixed seeds; full resolution (frames about 2,300 x 3,100 px).
"""
import numpy as np

from common import (DATA, FIGURES, IMAGES, METHOD_LABELS, TABLES, error, estimate, log, plot_style, pool_map,
                    read_csv, seed_for, summarise, write_csv)

from src.align import apply_shift
from src.io_utils import read_rgb, save_image, split_plate
from src.postprocess import contrast_stretch, crop_wrap
from src.synth import SynthConfig, make_plate, prepare_reference

CASES = [  # (case id, scene type, file in data/scene_images)
    ("01_building", "building, many edges", "my_01_building.jpg"),
    ("02_portrait", "portrait, smooth surfaces", "my_02_portrait.jpg"),
    ("03_flat", "large flat sky / water", "my_03_flat.jpg"),
    ("04_repetitive", "repetitive pattern", "my_04_repetitive.jpg"),
    ("05_red_blue", "saturated red and blue", "my_05_red_blue.jpg"),
    ("06_lowlight", "low light", "my_06_lowlight.jpg"),
    ("07_foliage", "dense foliage", "my_07_foliage.jpg"),
    ("08_free", "free choice (park)", "my_08_free.jpg"),
]
METHODS = ["zncc-grad", "zncc-int", "ssd-int", "phase-grad"]
SEEDS = [0, 1, 2]
OUT = IMAGES / "e7"


def make_case(case_idx: int, seed: int):
    _, _, fname = CASES[case_idx]
    rgb = prepare_reference(read_rgb(DATA / "scene_images" / fname), crop_frac=0.0, n_down=0)
    return make_plate(rgb, seed_for(7, case_idx, seed), SynthConfig())


def task(args):
    case_idx, seed = args
    cid, scene, ref = CASES[case_idx]
    plate, gt, frames = make_case(case_idx, seed)
    b, g, r = split_plate(plate)
    rows, main = [], None
    for m in METHODS:
        est = {}
        for name, ch in (("G", g), ("R", r)):
            dx, dy, sec, _ = estimate(m, ch, b)
            est[name] = (dx, dy)
            gtc = gt[name.lower()]
            rows.append(dict(case=cid, scene=scene, reference=ref, seed=seed, channel=name, method=m,
                             gt_dx=gtc[0], gt_dy=gtc[1], est_dx=dx, est_dy=dy, error_px=error((dx, dy), gtc),
                             seconds=sec, frame_h=b.shape[0], frame_w=b.shape[1]))
        if m == "zncc-grad":
            main = est
    if seed == 0:
        save_image(OUT / f"{cid}_plate.jpg", plate, max_side=1400)
        naive = contrast_stretch(np.dstack([r, g, b]))
        save_image(OUT / f"{cid}_naive.jpg", naive, max_side=900)
        rgb = np.dstack([apply_shift(r, *main["R"]), apply_shift(g, *main["G"]), b])
        rgb, _ = crop_wrap(rgb, [main["G"], main["R"]])
        rgb = contrast_stretch(rgb)
        save_image(OUT / f"{cid}_result.jpg", rgb, max_side=900)
        h, w = rgb.shape[:2]
        s = 280
        save_image(OUT / f"{cid}_crop.png", rgb[h // 2 - s // 2 : h // 2 + s // 2, w // 2 - s // 2 : w // 2 + s // 2])
    return rows, dict(case=cid, reference=ref, seed=seed, g_dx=gt["g"][0], g_dy=gt["g"][1],
                      r_dx=gt["r"][0], r_dy=gt["r"][1], frame_h=b.shape[0], frame_w=b.shape[1])


def run():
    tasks = [(i, s) for i in range(len(CASES)) for s in SEEDS]
    log(f"E7: {len(tasks)} full-resolution plates")
    res = pool_map(task, tasks, processes=6)
    rows = [r for rs, _ in res for r in rs]
    write_csv(TABLES / "e7_raw.csv", rows)
    write_csv(DATA / "ground_truth.csv", [g for _, g in res])
    summ = summarise(rows, ["case", "method"])
    order = {m: i for i, m in enumerate(METHODS)}
    summ.sort(key=lambda d: (d["case"], order[d["method"]]))
    write_csv(TABLES / "e7_summary.csv", summ)
    write_csv(TABLES / "e7_by_method.csv", sorted(summarise(rows, ["method"]), key=lambda d: order[d["method"]]))
    figures()


def figures():
    plt = plot_style()
    from PIL import Image

    for part, cases in enumerate((CASES[:4], CASES[4:])):
        fig, axes = plt.subplots(len(cases), 4, figsize=(10, 2.55 * len(cases)),
                                 gridspec_kw={"width_ratios": [0.42, 1, 1, 1]})
        for row, (cid, scene, ref) in enumerate(cases):
            for col, (suffix, title) in enumerate((("plate", "synthetic plate"), ("naive", "no alignment"),
                                                   ("result", "aligned (ZNCC / gradient)"), ("crop", "100 % crop"))):
                ax = axes[row, col]
                p = OUT / f"{cid}_{suffix}.{'png' if suffix == 'crop' else 'jpg'}"
                ax.imshow(Image.open(p), cmap="gray" if suffix == "plate" else None)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if row == 0:
                    ax.set_title(title, fontsize=9)
                if col == 0:
                    ax.set_ylabel(scene.replace(", ", ",\n"), fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"fig_e7_cases_{part + 1}.png", dpi=200)
        plt.close(fig)
    # error by case for each method
    summ = read_csv(TABLES / "e7_summary.csv")
    from common import SERIES

    fig, ax = plt.subplots(figsize=(9, 3.2))
    width = 0.2
    for k, m in enumerate(METHODS):
        d = [x for x in summ if x["method"] == m]
        xs = np.arange(len(d)) + (k - 1.5) * width
        ax.bar(xs, [float(x["mean_error_px"]) for x in d], width * 0.9, color=SERIES[k], label=METHOD_LABELS[m])
    ax.set_yscale("symlog", linthresh=2)
    ax.axhline(2, color="#666666", lw=0.8, ls="--")
    ax.set_xticks(range(len(CASES)), [c[0][3:].replace("_", " ") for c in CASES], fontsize=8)
    ax.set_ylabel("mean error, px (symlog)")
    ax.legend(fontsize=8, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e7_errors.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
