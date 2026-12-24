"""E4 - When does the translation-only model break? G is rotated by +theta (scaled by s)
and R by -theta (scaled by 1/s) about the frame centre; error is the translation error at
the centre, where the true displacement is exactly the ground-truth shift."""
import numpy as np

from common import FIGURES, IMAGES, METHOD_LABELS, SERIES, TABLES, plot_style, read_csv, summarise, write_csv
from synthetic_runner import plate_for, run_conditions

from src.align import apply_shift
from src.io_utils import save_image, split_plate
from src.postprocess import contrast_stretch, crop_wrap
from src.synth import SynthConfig

METHODS = ["zncc-grad", "phase-grad"]
ROT = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
SCALE = [0.97, 0.98, 0.99, 1.0, 1.01, 1.02, 1.03]


def run():
    conds = [("rotation_deg", v, {"rotation_deg": v}, {}) for v in ROT]
    conds += [("scale", v, {"scale": v}, {}) for v in SCALE]
    rows = run_conditions(4, conds, METHODS)
    write_csv(TABLES / "e4_raw.csv", rows)
    write_csv(TABLES / "e4_summary.csv", summarise(rows, ["variable", "value", "method"]))
    worst_residual()
    failure_example()
    figure()


def worst_residual():
    """Largest misregistration left inside the scoring region after applying the estimated
    translation. For a frame warped by A = R(-theta)/s about its centre c, a point p is
    displaced by (A - I)(p - c); after the translation estimate the residual is
    (A - I)(p - c) - (u_est - u_gt). The maximum over the four corners of Omega (10 %
    margin) is what a viewer sees as colour fringes in the corners."""
    import math

    from common import REFERENCE_NAMES, reference, summarise as _s  # noqa: F401
    from src.synth import SynthConfig

    cfg = SynthConfig()
    sizes = {}
    for name in REFERENCE_NAMES:
        H, W = reference(name).shape[:2]
        m = int(math.ceil(cfg.max_shift_frac * min(H, W))) + 2
        sizes[name] = (H - 2 * m, W - 2 * m)
    rows = read_csv(TABLES / "e4_raw.csv")
    out = []
    for r in rows:
        h, w = sizes[r["image"]]
        v = float(r["value"])
        sign = 1 if r["channel"] == "G" else -1
        th = math.radians(sign * v) if r["variable"] == "rotation_deg" else 0.0
        s = (v if sign > 0 else 1 / v) if r["variable"] == "scale" else 1.0
        c, sn = math.cos(th), math.sin(th)
        ex = float(r["est_dx"]) - float(r["gt_dx"])
        ey = float(r["est_dy"]) - float(r["gt_dy"])
        worst = 0.0
        for px in (-(0.4 * w), 0.4 * w):
            for py in (-(0.4 * h), 0.4 * h):
                # (A - I)(p - c): displacement of the warped content at this corner
                ax = (c * px + sn * py) / s - px
                ay = (-sn * px + c * py) / s - py
                worst = max(worst, math.hypot(ax - ex, ay - ey))
        out.append(dict(variable=r["variable"], value=r["value"], method=r["method"], worst=worst))
    summ = []
    for key in sorted({(o["variable"], o["value"], o["method"]) for o in out}):
        vals = [o["worst"] for o in out if (o["variable"], o["value"], o["method"]) == key]
        summ.append(dict(variable=key[0], value=key[1], method=key[2], n=len(vals),
                         mean_worst_residual_px=sum(vals) / len(vals), max_worst_residual_px=max(vals)))
    write_csv(TABLES / "e4_worst_residual.csv", summ)


def failure_example():
    """Colour composite of a 2-degree plate aligned at the centre: fringes grow towards the corners."""
    from common import estimate

    cfg = SynthConfig(rotation_deg=2.0)
    plate, gt, _ = plate_for(3, 0, cfg, 4, 99)  # 'harvesters', a dedicated condition index
    b, g, r = split_plate(plate)
    gs = estimate("zncc-grad", g, b)[:2]
    rs = estimate("zncc-grad", r, b)[:2]
    rgb = np.dstack([apply_shift(r, *rs), apply_shift(g, *gs), b])
    rgb, _ = crop_wrap(rgb, [gs, rs])
    rgb = contrast_stretch(rgb)
    h, w = rgb.shape[:2]
    c = 220
    centre = rgb[h // 2 - c // 2 : h // 2 + c // 2, w // 2 - c // 2 : w // 2 + c // 2]
    m = int(0.08 * min(h, w))
    corner = rgb[m : m + c, m : m + c]
    save_image(IMAGES / "e4_rotation_full.jpg", rgb, max_side=900)
    save_image(IMAGES / "e4_rotation_centre.png", centre)
    save_image(IMAGES / "e4_rotation_corner.png", corner)


def figure():
    plt = plot_style()
    summ = read_csv(TABLES / "e4_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
    for ax, var, label in ((axes[0], "rotation_deg", "rotation of G/R, degrees"),
                           (axes[1], "scale", "scale of G (R gets 1/s)")):
        for k, m in enumerate(METHODS):
            d = sorted([x for x in summ if x["variable"] == var and x["method"] == m], key=lambda x: float(x["value"]))
            ax.plot([float(x["value"]) for x in d], [100 * float(x["success_rate"]) for x in d], "o-",
                    color=SERIES[k], label=METHOD_LABELS[m])
        ax.set_xlabel(label)
        ax.set_ylabel("success rate (<= 2 px), %")
        ax.set_ylim(-3, 103)
    axes[0].legend(fontsize=8, loc="upper right")
    from PIL import Image

    im = Image.open(IMAGES / "e4_rotation_full.jpg")
    axes[2].imshow(im)
    axes[2].set_title("2 deg rotation, aligned at the centre", fontsize=9)
    axes[2].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e4_model_limits.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
