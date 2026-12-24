"""E6b - Local residual misregistration of the real plates after global alignment.

A global translation is exact only if the three frames differ by a pure shift. To measure
how far each plate departs from that model, the channels are aligned with the main method's
shifts (results/tables/e6_offsets.csv) and, in a 3 x 3 grid of 512 x 512 regions centred at
15 %, 50 % and 85 % of the frame height and width, the remaining shift u of G and R relative
to B is estimated by an exhaustive ZNCC/gradient search of radius 10 px (u is the shift that
still has to be applied to the channel, same convention as the global search).

A regional estimate is *reliable* if its ZNCC score is at least 0.3 and it does not lie on the
edge of the search window (flat sky or water gives no usable peak). From the reliable regions
of a channel (at least 5) a similarity field  u(p) = M (p - c) + t,  M = [[a, -b], [b, a]],  is
fitted by least squares (p = region centre, c = frame centre): the channel must additionally be
scaled by about 1 + a and rotated by about b radians to match B. The rms of the fit is what no
similarity transform explains (scene motion, local plate distortion).

Check of the explanation: each channel is then warped by the fitted field,
corrected(x) = channel(x - u(x)), and the regional residuals are measured again.
"""
import numpy as np

from common import DATA, FIGURES, IMAGES, TABLES, log, plot_style, pool_map, read_csv, write_csv

from src.align import align_single_scale, apply_shift
from src.io_utils import read_gray, save_image, split_plate
from src.postprocess import contrast_stretch
from src.synth import warp_affine

SIZE, RADIUS, MIN_SCORE, MIN_REGIONS = 512, 10, 0.3, 5
POS = (0.15, 0.50, 0.85)
NAMES = {0.15: "top", 0.50: "mid", 0.85: "bottom"}, {0.15: "left", 0.50: "centre", 0.85: "right"}
FIG_PLATES = ("emir", "tilework")
OUT = IMAGES / "e6_local"


def measure(b, chans, stem, stage):
    h, w = b.shape
    out = []
    for fy in POS:
        for fx in POS:
            cy, cx = int(fy * h), int(fx * w)
            sl = (slice(cy - SIZE // 2, cy + SIZE // 2), slice(cx - SIZE // 2, cx + SIZE // 2))
            rec = dict(plate=stem, stage=stage, region=f"{NAMES[0][fy]}-{NAMES[1][fx]}",
                       px=cx - (w - 1) / 2, py=cy - (h - 1) / 2)
            for ch, img in chans.items():
                res = align_single_scale(img[sl], b[sl], radius=RADIUS, metric="zncc", feature="gradient")
                rec[f"{ch}_dx"], rec[f"{ch}_dy"], rec[f"{ch}_score"] = res.dx, res.dy, float(res.score)
                rec[f"{ch}_reliable"] = bool(res.score >= MIN_SCORE and max(abs(res.dx), abs(res.dy)) < RADIUS)
            out.append(rec)
    return out


def fit_similarity(recs, ch):
    """Least-squares fit of u = [[a,-b],[b,a]] p + t to the reliable regional residuals."""
    rel = [r for r in recs if r[f"{ch}_reliable"]]
    if len(rel) < MIN_REGIONS:
        return None
    A, y = [], []
    for r in rel:
        A += [[r["px"], -r["py"], 1, 0], [r["py"], r["px"], 0, 1]]
        y += [r[f"{ch}_dx"], r[f"{ch}_dy"]]
    A, y = np.asarray(A, float), np.asarray(y, float)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ sol - y) ** 2) * 2))  # rms length of the 2-D residual vectors
    return dict(a=sol[0], b=sol[1], tx=sol[2], ty=sol[3], n=len(rel), rms=rms)


def crop_rgb(chans, b, fy, fx, s=240):
    h, w = b.shape
    cy, cx = int(fy * h), int(fx * w)
    sl = (slice(cy - s // 2, cy + s // 2), slice(cx - s // 2, cx + s // 2))
    return contrast_stretch(np.dstack([chans["r"][sl], chans["g"][sl], b[sl]]))


def task(args):
    stem, gs, rs = args
    b, g, r = split_plate(read_gray(DATA / "plates_tif" / f"{stem}.tif"))
    chans = {"g": apply_shift(g, *gs), "r": apply_shift(r, *rs)}
    before = measure(b, chans, stem, "translation")
    fits, corrected = {}, dict(chans)
    for ch in ("g", "r"):
        f = fit_similarity(before, ch)
        fits[ch] = f
        if f is not None:
            # corrected(x) = channel(x - u(x)) = channel((I - M)(x - c) + c - t)
            A = [[1 - f["a"], f["b"]], [-f["b"], 1 - f["a"]]]
            corrected[ch] = warp_affine(chans[ch], A, (-f["tx"], -f["ty"]))
    after = measure(b, corrected, stem, "similarity") if all(fits.values()) else []
    if stem in FIG_PLATES:
        for tag, cs in (("translation", chans), ("similarity", corrected)):
            for fy, fx, name in ((0.15, 0.15, "top-left"), (0.5, 0.5, "centre"), (0.85, 0.85, "bottom-right")):
                save_image(OUT / f"{stem}_{tag}_{name}.png", crop_rgb(cs, b, fy, fx))
    return before + after, stem, fits


def summary_row(stem, recs, fits):
    rec = dict(plate=stem)
    for stage in ("translation", "similarity"):
        rs = [r for r in recs if r["stage"] == stage]
        for ch in ("g", "r"):
            mags = [float(np.hypot(r[f"{ch}_dx"], r[f"{ch}_dy"])) for r in rs if r[f"{ch}_reliable"]]
            key = "" if stage == "translation" else "after_"
            rec[f"{ch}_{key}reliable_regions"] = len(mags)
            rec[f"{ch}_{key}max_px"] = max(mags) if mags else float("nan")
            rec[f"{ch}_{key}mean_px"] = float(np.mean(mags)) if mags else float("nan")
    for ch in ("g", "r"):
        f = fits[ch]
        rec[f"{ch}_corr_scale_pct"] = 100 * f["a"] if f else float("nan")
        rec[f"{ch}_corr_rot_deg"] = float(np.degrees(f["b"])) if f else float("nan")
        rec[f"{ch}_fit_rms_px"] = f["rms"] if f else float("nan")
    return rec


def figure():
    plt = plot_style()
    from PIL import Image

    names = ("top-left", "centre", "bottom-right")
    fig, axes = plt.subplots(len(FIG_PLATES) * 2, 3, figsize=(7.2, 2.45 * 2 * len(FIG_PLATES)))
    for i, stem in enumerate(FIG_PLATES):
        for j, tag in enumerate(("translation", "similarity")):
            for k, n in enumerate(names):
                ax = axes[2 * i + j, k]
                ax.imshow(Image.open(OUT / f"{stem}_{tag}_{n}.png"))
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                if k == 0:
                    ax.set_ylabel(f"{stem}\n{'translation only' if j == 0 else '+ fitted similarity'}", fontsize=8)
                if i == 0 and j == 0:
                    ax.set_title(n, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e6_similarity.png", dpi=200)
    plt.close(fig)


def run():
    offs = [o for o in read_csv(TABLES / "e6_offsets.csv") if o["method"] == "zncc-grad"]
    tasks = [(o["plate"], (int(o["g_dx"]), int(o["g_dy"])), (int(o["r_dx"]), int(o["r_dy"]))) for o in offs]
    log(f"E6b: local residuals on {len(tasks)} plates x {len(POS) ** 2} regions")
    res = pool_map(task, tasks, processes=4)
    rows = [r for rs, _, _ in res for r in rs]
    write_csv(TABLES / "e6_local_residuals.csv", rows)
    write_csv(TABLES / "e6_local_summary.csv", [summary_row(stem, recs, fits) for recs, stem, fits in res])
    figure()


if __name__ == "__main__":
    run()
