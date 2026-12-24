"""E8 - Comparison with library implementations (OpenCV), used ONLY here as a baseline.

Library calls: cv2.phaseCorrelate (with cv2.createHanningWindow) and
cv2.findTransformECC (MOTION_TRANSLATION), started either from the identity or from the
phaseCorrelate estimate (the usual library pipeline: global FFT estimate, then ECC), with an
input mask that ignores the same 10 % margin as the project's scoring region. Their sign
conventions are calibrated once on a known shift so that every method reports the
project convention (dx, dy applied to the moving channel). Same plates as E1.
"""
import time

import cv2
import numpy as np

from common import (FIGURES, METHOD_LABELS, REFERENCE_NAMES, SEEDS, SERIES, TABLES, TEXT2, error, estimate, log,
                    plot_style, pool_map, read_csv, summarise, write_csv)
from e1_metrics import plate_for

from src.align import apply_shift
from src.io_utils import split_plate

LABELS = dict(METHOD_LABELS, **{"cv-phase": "OpenCV phaseCorrelate", "cv-ecc": "OpenCV ECC, identity start",
                                "cv-phase-ecc": "OpenCV phaseCorrelate + ECC"})
METHODS = ["zncc-grad", "phase-grad", "cv-phase", "cv-ecc", "cv-phase-ecc"]


def cv_phase(mov, ref):
    win = cv2.createHanningWindow(ref.shape[::-1], cv2.CV_32F)
    (sx, sy), _ = cv2.phaseCorrelate(np.float32(ref), np.float32(mov), win)
    return SIGN["phase"] * sx, SIGN["phase"] * sy


def cv_ecc(mov, ref, init=(0.0, 0.0)):
    warp = np.eye(2, 3, dtype=np.float32)
    warp[0, 2], warp[1, 2] = SIGN["ecc"] * init[0], SIGN["ecc"] * init[1]
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    h, w = ref.shape
    my, mx = int(0.1 * h), int(0.1 * w)
    mask = np.zeros((h, w), np.uint8)
    mask[my:h - my, mx:w - mx] = 255  # same interior region as the project's scores
    try:
        _, warp = cv2.findTransformECC(np.float32(ref), np.float32(mov), warp, cv2.MOTION_TRANSLATION, crit, mask, 5)
    except cv2.error:
        return float("nan"), float("nan")
    return SIGN["ecc"] * float(warp[0, 2]), SIGN["ecc"] * float(warp[1, 2])


def _calibrate():
    """Find the sign that maps each library's output to the project convention."""
    rng = np.random.default_rng(0)
    ref = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 3)
    mov = apply_shift(ref, -5, -3)  # the aligner must answer (+5, +3)
    win = cv2.createHanningWindow((256, 256), cv2.CV_32F)
    (sx, _), _ = cv2.phaseCorrelate(ref, mov, win)
    w = np.eye(2, 3, dtype=np.float32)
    _, w = cv2.findTransformECC(ref, mov, w, cv2.MOTION_TRANSLATION,
                                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6), None, 5)
    return {"phase": 1 if sx > 0 else -1, "ecc": 1 if w[0, 2] > 0 else -1}


SIGN = _calibrate()


def task(args):
    img_idx, seed = args
    plate, gt, _ = plate_for(img_idx, seed)
    b, g, r = split_plate(plate)
    rows = []
    for m in METHODS:
        for name, ch in (("G", g), ("R", r)):
            t0 = time.perf_counter()
            if m == "cv-phase":
                dx, dy = cv_phase(ch, b)
            elif m == "cv-ecc":
                dx, dy = cv_ecc(ch, b)
            elif m == "cv-phase-ecc":
                dx, dy = cv_ecc(ch, b, init=cv_phase(ch, b))
            else:
                dx, dy = estimate(m, ch, b)[:2]
            sec = time.perf_counter() - t0
            gtc = gt[name.lower()]
            e = error((dx, dy), gtc) if np.isfinite(dx) else float("inf")
            rows.append(dict(image=REFERENCE_NAMES[img_idx], seed=seed, channel=name, method=m, gt_dx=gtc[0],
                             gt_dy=gtc[1], est_dx=round(dx, 2) if np.isfinite(dx) else "nan",
                             est_dy=round(dy, 2) if np.isfinite(dy) else "nan", error_px=min(e, 1e4), seconds=sec))
    return rows


def run():
    log(f"E8: sign calibration {SIGN}")
    tasks = [(i, s) for i in range(len(REFERENCE_NAMES)) for s in SEEDS]
    rows = [r for rs in pool_map(task, tasks, processes=6) for r in rs]
    write_csv(TABLES / "e8_raw.csv", rows)
    summ = summarise(rows, ["method"])
    order = {m: i for i, m in enumerate(METHODS)}
    summ.sort(key=lambda d: order[d["method"]])
    for d in summ:
        d["label"] = LABELS[d["method"]]
    write_csv(TABLES / "e8_summary.csv", summ)
    figure()


def figure():
    plt = plot_style()
    summ = read_csv(TABLES / "e8_summary.csv")
    labels = [d["label"] for d in summ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    y = np.arange(len(labels))
    cols = [SERIES[0] if d["method"] in ("zncc-grad", "phase-grad") else SERIES[1] for d in summ]
    sr = [100 * float(d["success_rate"]) for d in summ]
    tm = [float(d["mean_seconds"]) for d in summ]
    axes[0].barh(y, sr, color=cols, height=0.6)
    axes[1].barh(y, tm, color=cols, height=0.6)
    for i in range(len(y)):
        axes[0].text(sr[i] + 1, i, f"{sr[i]:.1f}%", va="center", fontsize=8, color=TEXT2)
        axes[1].text(tm[i] * 1.03, i, f"{tm[i]:.2f} s", va="center", fontsize=8, color=TEXT2)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 115)
    axes[0].set_xlabel("success rate (<= 2 px), %")
    axes[1].set_xlabel("mean time per channel, s")
    axes[1].set_xlim(0, max(tm) * 1.3)
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_e8_libraries.png")
    plt.close(fig)


if __name__ == "__main__":
    run()
