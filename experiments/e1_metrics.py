"""E1 - Which similarity measure and feature work best?

13 colour references x 3 seeds -> synthetic plates (default recipe: shift <= 3 % of the
short side, gain 0.8-1.2, offset +-0.05, noise sigma 0.01, black border). Every method
runs inside the same coarse-to-fine pyramid (stop at 500 px, coarse radius 10 % of the coarsest level, fine radius 2), except phase
correlation, which is a single global FFT estimate.
"""
from common import (FIGURES, METHOD_LABELS, REFERENCE_NAMES, SEEDS, SERIES, TABLES, TEXT2, error,
                    estimate, log, plot_style, pool_map, read_csv, reference, seed_for, summarise,
                    write_csv)

from src.io_utils import split_plate
from src.synth import SynthConfig, make_plate

METHODS = ["ssd-int", "ssd-grad", "ncc-int", "ncc-grad", "zncc-int", "zncc-grad", "phase-int", "phase-grad"]


def plate_for(img_idx: int, seed: int, cfg: SynthConfig | None = None, exp: int = 1, cond: int = 0):
    rng = seed_for(exp, img_idx, seed, cond)
    return make_plate(reference(REFERENCE_NAMES[img_idx]), rng, cfg or SynthConfig())


def task(args):
    img_idx, seed = args
    plate, gt, _ = plate_for(img_idx, seed)
    b, g, r = split_plate(plate)
    rows = []
    for m in METHODS:
        for name, ch in (("G", g), ("R", r)):
            dx, dy, sec, n = estimate(m, ch, b)
            gtc = gt[name.lower()]
            rows.append(dict(image=REFERENCE_NAMES[img_idx], seed=seed, channel=name, method=m,
                             gt_dx=gtc[0], gt_dy=gtc[1], est_dx=dx, est_dy=dy,
                             error_px=error((dx, dy), gtc), seconds=sec, frame_h=b.shape[0], frame_w=b.shape[1]))
    return rows


def run():
    tasks = [(i, s) for i in range(len(REFERENCE_NAMES)) for s in SEEDS]
    log(f"E1: {len(tasks)} plates x {len(METHODS)} methods x 2 channels")
    rows = [r for rs in pool_map(task, tasks) for r in rs]
    write_csv(TABLES / "e1_raw.csv", rows)
    summ = summarise(rows, ["method"])
    order = {m: i for i, m in enumerate(METHODS)}
    summ.sort(key=lambda d: order[d["method"]])
    for d in summ:
        d["label"] = METHOD_LABELS[d["method"]]
    write_csv(TABLES / "e1_summary.csv", summ)
    source_bias(rows)
    figure()


def source_bias(rows):
    """Per reference and channel: is the residual (est - gt) identical for all seeds?
    A seed-independent residual cannot come from the random shift, gain or noise; it
    reveals misregistration already present in the colour reference itself."""
    out = []
    for img in REFERENCE_NAMES:
        for ch in ("G", "R"):
            rec = dict(image=img, channel=ch)
            for m in ("zncc-grad", "phase-grad", "ssd-grad", "phase-int"):
                res = sorted({(int(r["est_dx"]) - int(r["gt_dx"]), int(r["est_dy"]) - int(r["gt_dy"]))
                              for r in rows if r["image"] == img and r["channel"] == ch and r["method"] == m})
                rec[f"{m}_residuals"] = " ".join(f"({a},{b})" for a, b in res)
                rec[f"{m}_seed_independent"] = len(res) == 1
            out.append(rec)
    write_csv(TABLES / "e1_source_bias.csv", out)


def figure():
    plt = plot_style()
    summ = read_csv(TABLES / "e1_summary.csv")
    labels = [d["label"] for d in summ]
    succ = [100 * float(d["success_rate"]) for d in summ]
    med = [float(d["mean_error_px"]) for d in summ]
    colours = [SERIES[0] if d["method"] == "zncc-grad" else "#9fb9d9" for d in summ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    y = range(len(labels))
    axes[0].barh(y, succ, color=colours, height=0.62)
    for i, v in enumerate(succ):
        axes[0].text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8, color=TEXT2)
    axes[0].set_xlim(0, 112)
    axes[0].set_xlabel("success rate (error <= 2 px), %")
    axes[0].set_yticks(list(y), labels)
    axes[0].invert_yaxis()
    axes[1].barh(y, med, color=colours, height=0.62)
    for i, v in enumerate(med):
        axes[1].text(v + 0.04, i, f"{v:.2f}", va="center", fontsize=8, color=TEXT2)
    axes[1].set_xlim(0, max(med) * 1.25 + 0.1)
    axes[1].set_xlabel("mean error, px")
    axes[0].grid(axis="y", visible=False)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e1_methods.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
