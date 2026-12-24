"""Translation search: exhaustive single-scale search and coarse-to-fine pyramid search.

Convention (used everywhere in this project): the returned shift u = (dx, dy) is
applied TO the moving channel so that  aligned(x, y) = mov(x - dx, y - dy)  matches
the reference channel. dx > 0 moves the channel right, dy > 0 moves it down.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .filters import build_pyramid, gradient_magnitude
from .metrics import METRICS


# --------------------------------------------------------------------- features
def compute_feature(img: np.ndarray, feature: str, sigma: float = 1.5) -> np.ndarray:
    if feature == "intensity":
        return img.astype(np.float32, copy=False)
    if feature == "gradient":
        return gradient_magnitude(img, sigma)
    raise ValueError(f"unknown feature {feature!r}")


# --------------------------------------------------------------------- scoring
def window_for_shift(shape: tuple[int, int], dy: int, dx: int, margin: float):
    """Scoring region Omega for one candidate shift.

    Omega is the interior of the reference (a fraction `margin` removed from each
    side), intersected with the part where the shifted channel is defined, so no
    wrapped-around pixels are ever compared. While |shift| <= margin the region is
    the same for every candidate. Returns (ref_slices, mov_slices, shrunk).
    """
    h, w = shape
    my, mx = int(round(margin * h)), int(round(margin * w))
    y0, y1 = max(my, dy), min(h - my, h + dy)
    x0, x1 = max(mx, dx), min(w - mx, w + dx)
    shrunk = (y0 != my) or (y1 != h - my) or (x0 != mx) or (x1 != w - mx)
    if y1 - y0 < 8 or x1 - x0 < 8:
        return None, None, True
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - dy, y1 - dy), slice(x0 - dx, x1 - dx)), shrunk


def score_shift(mov_f, ref_f, dy, dx, metric="zncc", margin=0.1):
    rs, ms, shrunk = window_for_shift(ref_f.shape, dy, dx, margin)
    if rs is None:
        return -np.inf, True
    return METRICS[metric](mov_f[ms], ref_f[rs]), shrunk


def summed_area_table(a: np.ndarray) -> np.ndarray:
    """S[i, j] = sum of a[:i, :j] (one extra zero row and column)."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.float64)
    np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1, out=s[1:, 1:])
    return s


def box_sum(s: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    return float(s[y1, x1] - s[y0, x1] - s[y1, x0] + s[y0, x0])


class FastScorer:
    """Scores every candidate on the fixed region Omega with a single pass over the image.

    Expanding the measures over Omega:
      SSD  = (sum J^2 - 2 sum J I + sum I^2) / n
      NCC  = sum J I / sqrt(sum J^2 sum I^2)
      ZNCC = sum J I~ / sqrt(sum J^2 - (sum J)^2 / n),   I~ = (I - mean I) / ||I - mean I||
    (sum I~ = 0, so the mean of J drops out of the numerator). sum J and sum J^2 over the
    shifted window come from summed-area tables in O(1); only the cross term needs a pass.
    The result is mathematically identical to src.metrics; it is only faster.
    """

    def __init__(self, mov_f, ref_f, metric, margin):
        self.metric = metric
        h, w = ref_f.shape
        self.my, self.mx = int(round(margin * h)), int(round(margin * w))
        self.y0, self.y1, self.x0, self.x1 = self.my, h - self.my, self.mx, w - self.mx
        ref = ref_f[self.y0:self.y1, self.x0:self.x1].astype(np.float64)
        self.n = ref.size
        self.mov = mov_f.astype(np.float64)
        self.s1 = summed_area_table(self.mov)
        self.s2 = summed_area_table(self.mov * self.mov)
        if metric == "zncc":
            r = ref - ref.mean()
            self.ref = r / (np.sqrt(np.sum(r * r)) + 1e-12)
        elif metric == "ncc":
            self.ref = ref / (np.sqrt(np.sum(ref * ref)) + 1e-12)
        else:
            self.ref = ref
            self.ref2 = float(np.sum(ref * ref))

    def __call__(self, dy, dx):
        ya, yb, xa, xb = self.y0 - dy, self.y1 - dy, self.x0 - dx, self.x1 - dx
        h, w = self.mov.shape
        if ya < 0 or xa < 0 or yb > h or xb > w:
            return None  # window would leave the image: caller falls back to the generic path
        cross = float(np.einsum("ij,ij->", self.mov[ya:yb, xa:xb], self.ref))
        sj2 = box_sum(self.s2, ya, yb, xa, xb)
        if self.metric == "zncc":
            sj = box_sum(self.s1, ya, yb, xa, xb)
            return cross / (np.sqrt(max(sj2 - sj * sj / self.n, 0.0)) + 1e-12)
        if self.metric == "ncc":
            return cross / (np.sqrt(max(sj2, 0.0)) + 1e-12)
        return -(sj2 - 2.0 * cross + self.ref2) / self.n


def exhaustive_search(mov_f, ref_f, center=(0, 0), radius=15, metric="zncc", margin=0.1,
                      keep_map=False, fast=True):
    """Try every (dy, dx) in [c - r, c + r]^2 and keep the best score.

    `center` and the result are (dy, dx) in this function (row, column order).
    """
    cy, cx = center
    best = (-np.inf, cy, cx)
    shrunk_any = False
    smap = np.full((2 * radius + 1, 2 * radius + 1), np.nan, dtype=np.float64) if keep_map else None
    scorer = FastScorer(mov_f, ref_f, metric, margin) if fast else None
    for i, dy in enumerate(range(cy - radius, cy + radius + 1)):
        for j, dx in enumerate(range(cx - radius, cx + radius + 1)):
            s = scorer(dy, dx) if scorer is not None else None
            if s is None:
                s, shrunk = score_shift(mov_f, ref_f, dy, dx, metric, margin)
                shrunk_any |= shrunk
            if smap is not None:
                smap[i, j] = s
            if s > best[0]:
                best = (s, dy, dx)
    return best, (2 * radius + 1) ** 2, shrunk_any, smap


# --------------------------------------------------------------------- results
@dataclass
class AlignResult:
    dx: int
    dy: int
    score: float
    n_evals: int
    n_levels: int
    shrunk_window: bool = False
    trace: list = field(default_factory=list)  # (level, dy, dx) per level, coarse -> fine
    coarse_map: np.ndarray | None = None
    coarse_radius: int = 0
    at_bound: bool = False  # coarse estimate on the edge of the search window: the true shift may be larger

    @property
    def shift(self) -> tuple[int, int]:
        return self.dx, self.dy


# --------------------------------------------------------------------- aligners
def align_single_scale(mov, ref, radius=15, metric="zncc", feature="gradient", margin=0.1,
                       sigma_feat=1.5, keep_map=False) -> AlignResult:
    """Exhaustive search on the full-resolution image only."""
    mf, rf = compute_feature(mov, feature, sigma_feat), compute_feature(ref, feature, sigma_feat)
    (s, dy, dx), n, shrunk, smap = exhaustive_search(mf, rf, (0, 0), radius, metric, margin, keep_map)
    return AlignResult(dx, dy, s, n, 1, shrunk, [(0, dy, dx)], smap)


def align_pyramid(mov, ref, metric="zncc", feature="gradient", stop_size=500, coarse_radius=None,
                  coarse_frac=0.1, fine_radius=2, margin=0.1, sigma_feat=1.5, sigma_down=1.0,
                  keep_map=False) -> AlignResult:
    """Coarse-to-fine search (Section 5.4 of the report).

    Level L (coarsest, max side <= stop_size): exhaustive search in [-R, R]^2 with
    R = ceil(coarse_frac * short side of level L), so that the search range is the same
    fraction of the image whatever the number of levels (about 10 % by default).
    A fixed R can be forced with coarse_radius (used only for the ablation in E6).
    Level k < L: search [2u^{k+1} - r, 2u^{k+1} + r]^2 around the doubled estimate.
    """
    pm = build_pyramid(mov, stop_size, sigma_down)
    pr = build_pyramid(ref, stop_size, sigma_down)
    L = len(pr) - 1
    R = int(coarse_radius) if coarse_radius is not None else int(np.ceil(coarse_frac * min(pr[L].shape)))
    center, radius = (0, 0), R
    total, shrunk_any, trace, cmap, score = 0, False, [], None, -np.inf
    at_bound = False
    for k in range(L, -1, -1):
        mf = compute_feature(pm[k], feature, sigma_feat)
        rf = compute_feature(pr[k], feature, sigma_feat)
        (score, dy, dx), n, shrunk, smap = exhaustive_search(
            mf, rf, center, radius, metric, margin, keep_map and k == L)
        if k == L:
            cmap = smap
            at_bound = max(abs(dy), abs(dx)) >= R
        total += n
        shrunk_any |= shrunk
        trace.append((k, dy, dx))
        center, radius = (2 * dy, 2 * dx), fine_radius
    if shrunk_any:
        warnings.warn("estimated shift exceeds the ignored margin; scoring window was reduced",
                      RuntimeWarning, stacklevel=2)
    if at_bound:
        warnings.warn("coarse estimate lies on the edge of the search range; the true shift may be larger",
                      RuntimeWarning, stacklevel=2)
    return AlignResult(dx, dy, score, total, L + 1, shrunk_any, trace, cmap, R, at_bound)


def apply_shift(img: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """aligned(x, y) = img(x - dx, y - dy) (circular; wrapped rows/cols are cropped later)."""
    return np.roll(img, (dy, dx), axis=(0, 1))
