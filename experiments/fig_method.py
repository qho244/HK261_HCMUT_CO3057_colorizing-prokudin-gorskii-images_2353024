"""Figures for the introduction and method chapters (computed from real data)."""
import numpy as np

from common import (DATA, FIGURES, SERIES, TABLES, TEXT, TEXT2, plot_style, reference, seed_for, write_csv)
from e6_real_plates import plate_path

from src.align import align_pyramid
from src.filters import build_pyramid, gradient_magnitude
from src.io_utils import read_gray, split_plate
from src.phase import phase_correlation
from src.postprocess import contrast_stretch
from src.synth import SynthConfig, make_plate


def small(img, step):
    return img[::step, ::step]


def fig_problem(plt, plate):
    """F1: raw plate, its three frames and the naive overlay."""
    b, g, r = split_plate(plate)
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 4.2), gridspec_kw={"width_ratios": [0.42, 1, 1]})
    axes[0].imshow(small(plate, 8), cmap="gray")
    for k, lab in enumerate(("B", "G", "R")):
        axes[0].text(-40, (k + 0.5) * plate.shape[0] / 24, lab, fontsize=10, color=TEXT, ha="right", va="center")
    axes[0].set_title("glass plate scan\n(top to bottom: B, G, R)", fontsize=9)
    axes[1].imshow(contrast_stretch(np.dstack([small(r, 4), small(g, 4), small(b, 4)])))
    axes[1].set_title("naive overlay, no alignment", fontsize=9)
    h, w = b.shape
    cy, cx, s = int(0.32 * h), int(0.5 * w), 420
    crop = np.dstack([r[cy:cy + s, cx - s // 2:cx + s // 2], g[cy:cy + s, cx - s // 2:cx + s // 2],
                      b[cy:cy + s, cx - s // 2:cx + s // 2]])
    axes[2].imshow(contrast_stretch(crop))
    axes[2].set_title("100 % crop of the overlay: colour fringes", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_f1_problem.png", dpi=200)
    plt.close(fig)


def fig_channels(plt, plate):
    """F2: intensity of B, G, R and their gradient magnitudes (Emir)."""
    b, g, r = split_plate(plate)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2))
    for k, (ch, lab) in enumerate(((b, "B"), (g, "G"), (r, "R"))):
        s = small(ch, 4)
        axes[0, k].imshow(s, cmap="gray", vmin=0, vmax=1)
        axes[0, k].set_title(f"{lab} intensity", fontsize=9)
        gm = gradient_magnitude(s, 1.5)
        axes[1, k].imshow(gm, cmap="gray", vmin=0, vmax=np.percentile(gm, 99))
        axes[1, k].set_title(f"{lab} gradient magnitude", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_f2_channels.png", dpi=200)
    plt.close(fig)


def fig_pipeline(plt):
    """F3: processing pipeline."""
    steps = ["read scan\nfloat32 [0,1]", "split into\nB, G, R", "pyramid search\nG->B, R->B\n(ZNCC on gradient)",
             "shift G, R\nstack RGB", "crop wrap +\nauto border crop", "contrast stretch\n(white balance opt.)",
             "save JPG +\noffsets.csv"]
    fig, ax = plt.subplots(figsize=(11, 1.6))
    ax.set_xlim(0, len(steps))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, s in enumerate(steps):
        main = i == 2
        ax.add_patch(plt.Rectangle((i + 0.06, 0.12), 0.84, 0.76, facecolor="#e9f1fb" if main else "#f4f4f4",
                                   edgecolor=SERIES[0] if main else "#9a9a9a", lw=1.4 if main else 0.8))
        ax.text(i + 0.48, 0.5, s, ha="center", va="center", fontsize=8, color=TEXT)
        if i < len(steps) - 1:
            ax.annotate("", (i + 1.06, 0.5), (i + 0.9, 0.5), arrowprops=dict(arrowstyle="->", color=TEXT2, lw=1))
    fig.savefig(FIGURES / "fig_f3_pipeline.png", dpi=220)
    plt.close(fig)


def fig_pyramid(plt, b, g):
    """F4: pyramid levels of G with the search window drawn to scale (Emir)."""
    res = align_pyramid(g, b)
    levels = build_pyramid(g, 500)
    L = len(levels) - 1
    fig, axes = plt.subplots(1, L + 1, figsize=(10.5, 3.0), gridspec_kw={"width_ratios": [1] * (L + 1)})
    trace = {k: (dy, dx) for k, dy, dx in res.trace}
    for ax, k in zip(axes, range(L, -1, -1)):
        im = levels[k]
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        h, w = im.shape
        dy, dx = trace[k]
        rad = res.coarse_radius if k == L else 2
        cy, cx = h / 2, w / 2
        if k == L:
            centre = (0, 0)
        else:
            pdy, pdx = trace[k + 1]
            centre = (2 * pdy, 2 * pdx)
        box = plt.Rectangle((cx + centre[1] - rad, cy + centre[0] - rad), 2 * rad + 1, 2 * rad + 1, fill=False,
                            edgecolor=SERIES[1], lw=1.2)
        ax.add_patch(box)
        ax.plot(cx + dx, cy + dy, "+", color=SERIES[0], ms=7, mew=1.5)
        ax.set_title(f"level {k}: {w} x {h}\nsearch +-{rad} -> (dx, dy) = ({dx}, {dy})", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_f4_pyramid.png", dpi=200)
    plt.close(fig)
    return res


def fig_surfaces(plt, b, r):
    """F5/F6: score surfaces at the coarsest level (ZNCC, intensity vs gradient) and the
    full-resolution phase-correlation surface (Emir, R -> B)."""
    out = {}
    for feat in ("intensity", "gradient"):
        res = align_pyramid(r, b, metric="zncc", feature=feat, keep_map=True)
        out[feat] = res
    ph = phase_correlation(r, b, feature="gradient", keep_surface=True)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, feat in zip(axes[:2], ("intensity", "gradient")):
        m = out[feat].coarse_map
        R = out[feat].coarse_radius
        im = ax.imshow(m, cmap="viridis", extent=(-R - 0.5, R + 0.5, R + 0.5, -R - 0.5))
        k, dy, dx = out[feat].trace[0]
        ax.plot(dx, dy, "o", mfc="none", mec="white", ms=9, mew=1.5)
        srt = np.sort(m.ravel())[::-1]
        ax.set_title(f"ZNCC on {feat} (coarsest level)\npeak {srt[0]:.3f}, runner-up gap {srt[0] - second_peak(m):.3f}",
                     fontsize=8)
        ax.set_xlabel("dx (coarse px)")
        ax.set_ylabel("dy (coarse px)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    s = ph.surface
    h, w = s.shape
    win = 160
    cy, cx = h // 2, w // 2
    sub = s[cy - win:cy + win, cx - win:cx + win]
    im = axes[2].imshow(sub, cmap="viridis", extent=(-win - 0.5, win - 0.5, win - 0.5, -win - 0.5))
    axes[2].set_title(f"phase correlation (gradient), full res\npeak at (dx, dy) = ({ph.dx:.0f}, {ph.dy:.0f})",
                      fontsize=8)
    axes[2].set_xlabel("dx (px)")
    axes[2].set_ylabel("dy (px)")
    axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_f5_surfaces.png", dpi=200)
    plt.close(fig)
    rows = [dict(feature=f, level=out[f].trace[0][0], coarse_dy=out[f].trace[0][1], coarse_dx=out[f].trace[0][2],
                 final_dx=out[f].dx, final_dy=out[f].dy, peak=float(np.nanmax(out[f].coarse_map)),
                 second_peak=second_peak(out[f].coarse_map)) for f in out]
    rows.append(dict(feature="phase-gradient", level=0, coarse_dy="", coarse_dx="", final_dx=ph.dx, final_dy=ph.dy,
                     peak=ph.peak, second_peak=""))
    write_csv(TABLES / "fig_f5_surfaces.csv", rows)


def second_peak(m, excl=2):
    """Best score outside a (2*excl+1)^2 neighbourhood of the maximum (peak ambiguity)."""
    m = m.copy()
    i, j = np.unravel_index(int(np.nanargmax(m)), m.shape)
    m[max(0, i - excl):i + excl + 1, max(0, j - excl):j + excl + 1] = -np.inf
    return float(np.nanmax(m))


def fig_synth(plt):
    """F7: how a synthetic plate is generated (onion_church reference)."""
    rgb = reference("onion_church")
    plate, gt, frames = make_plate(rgb, seed_for(1, 8, 0, 0), SynthConfig())
    fig, axes = plt.subplots(1, 5, figsize=(11, 3.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.45]})
    axes[0].imshow(rgb)
    axes[0].set_title("colour reference", fontsize=9)
    for ax, k, lab in zip(axes[1:4], ("b", "g", "r"), ("B", "G", "R")):
        ax.imshow(frames[k], cmap="gray", vmin=0, vmax=1)
        sh = "(0, 0)" if k == "b" else str(gt[k])
        ax.set_title(f"{lab} frame, shift {sh}\ngain/offset, noise, border", fontsize=8)
    axes[4].imshow(plate, cmap="gray", vmin=0, vmax=1)
    axes[4].set_title("stacked plate", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_f7_synthetic.png", dpi=200)
    plt.close(fig)


def run():
    from common import read_csv

    plt = plot_style()
    row = [r for r in read_csv(DATA / "SOURCES.csv") if r["file"] == "emir.tif"][0]
    plate = read_gray(plate_path(row)[0])
    b, g, r = split_plate(plate)
    fig_problem(plt, plate)
    fig_channels(plt, plate)
    fig_pipeline(plt)
    fig_pyramid(plt, b, g)
    fig_surfaces(plt, b, r)
    fig_synth(plt)


if __name__ == "__main__":
    run()
