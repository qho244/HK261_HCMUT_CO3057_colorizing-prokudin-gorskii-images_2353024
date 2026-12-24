"""E2 - How much does the image pyramid help?

Frames of 400, 800 and 1600 px (square, cut from the colour references at 1/4, 1/2 and
full resolution), shift <= 3 % of the side. Single-scale exhaustive search uses a radius
that just covers the largest possible shift (ceil(0.03 S) + 2); the pyramid uses the
default settings. Both use ZNCC on gradient magnitude.
Because single-scale search at 1600 px costs ~10^4 evaluations per channel, the
single-scale arm uses one seed per image; the pyramid arm uses all three.
"""
import math

from common import (FIGURES, REFERENCE_NAMES, SEEDS, SERIES, TABLES, TEXT2, error, estimate, log,
                    plot_style, pool_map, read_csv, reference, seed_for, summarise, write_csv)

from src.io_utils import split_plate
from src.synth import SynthConfig, make_plate

SIZES = {400: 2, 800: 1, 1600: 0}  # frame side -> number of downsamplings of the reference
IMAGES = list(range(8))


def task(args):
    size, img_idx, seed, mode = args
    src = reference(REFERENCE_NAMES[img_idx], n_down=SIZES[size])
    rng = seed_for(2, img_idx, seed, size)
    plate, gt, _ = make_plate(src, rng, SynthConfig(), frame_size=(size, size))
    b, g, r = split_plate(plate)
    rows = []
    for name, ch in (("G", g), ("R", r)):
        if mode == "single":
            radius = math.ceil(0.03 * size) + 2
            dx, dy, sec, n = estimate("zncc-grad", ch, b, single_scale=True, radius=radius)
        else:
            dx, dy, sec, n = estimate("zncc-grad", ch, b)
        gtc = gt[name.lower()]
        rows.append(dict(size=size, mode=mode, image=REFERENCE_NAMES[img_idx], seed=seed, channel=name,
                         gt_dx=gtc[0], gt_dy=gtc[1], est_dx=dx, est_dy=dy, error_px=error((dx, dy), gtc),
                         seconds=sec, n_evals=n))
    return rows


def run():
    tasks = [(s, i, seed, "pyramid") for s in SIZES for i in IMAGES for seed in SEEDS]
    tasks += [(s, i, SEEDS[0], "single") for s in SIZES for i in IMAGES]
    tasks.sort(key=lambda t: -(t[0] * (t[3] == "single")))  # longest jobs first
    log(f"E2: {len(tasks)} plates")
    rows = [r for rs in pool_map(task, tasks) for r in rs]
    rows.sort(key=lambda r: (r["mode"], r["size"], r["image"], r["seed"], r["channel"]))
    write_csv(TABLES / "e2_raw.csv", rows)
    summ = summarise(rows, ["mode", "size"])
    # the single-scale arm only has seed 0: summarise the pyramid on exactly the same plates as well
    same = [dict(r, mode="pyramid_seed0") for r in rows if r["mode"] == "pyramid" and r["seed"] == SEEDS[0]]
    summ += summarise(same, ["mode", "size"])
    for d in summ:
        ev = [int(r["n_evals"]) for r in rows
              if r["mode"] == d["mode"].replace("_seed0", "") and r["size"] == d["size"]]
        d["evals_per_channel"] = sum(ev) / len(ev)
    summ.sort(key=lambda d: (d["mode"], int(d["size"])))
    write_csv(TABLES / "e2_summary.csv", summ)
    # does the pyramid return exactly the same shift as exhaustive search on the same plate?
    est = {(r["mode"], r["size"], r["image"], r["seed"], r["channel"]): (r["est_dx"], r["est_dy"]) for r in rows}
    agree = []
    for size in SIZES:
        keys = [k for k in est if k[0] == "single" and k[1] == size]
        same = sum(est[("pyramid",) + k[1:]] == est[k] for k in keys)
        agree.append(dict(size=size, compared=len(keys), identical_estimates=same))
    write_csv(TABLES / "e2_agreement.csv", agree)
    figure()


def figure():
    plt = plot_style()
    summ = read_csv(TABLES / "e2_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3))
    for k, (mode, label) in enumerate((("single", "single-scale exhaustive"),
                                       ("pyramid_seed0", "pyramid (coarse-to-fine)"))):
        d = [x for x in summ if x["mode"] == mode]
        xs = [int(x["size"]) for x in d]
        axes[0].plot(xs, [float(x["mean_seconds"]) for x in d], "o-", color=SERIES[k], label=label)
        axes[1].plot(xs, [100 * float(x["success_rate"]) for x in d], "o-", color=SERIES[k], label=label)
        last = d[-1]
        axes[0].annotate(f"{float(last['mean_seconds']):.2f} s", (int(last["size"]), float(last["mean_seconds"])),
                         textcoords="offset points", xytext=(6, -3), fontsize=8, color=TEXT2)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks([400, 800, 1600], ["400", "800", "1600"])
    axes[0].set_xlabel("frame side, px")
    axes[0].set_ylabel("time per channel, s (log)")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks([400, 800, 1600], ["400", "800", "1600"])
    axes[1].set_ylim(0, 105)
    axes[1].set_xlabel("frame side, px")
    axes[1].set_ylabel("success rate (<= 2 px), %")
    axes[1].set_title("same 16 plates: identical estimates", fontsize=9)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e2_pyramid.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
