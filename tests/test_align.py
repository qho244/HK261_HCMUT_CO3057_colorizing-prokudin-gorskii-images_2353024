"""Unit tests for the from-scratch alignment code (Section 9 of the specification)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.align import align_pyramid, align_single_scale, apply_shift  # noqa: E402
from src.filters import build_pyramid, downsample, gaussian_blur, gaussian_kernel1d, sobel  # noqa: E402
from src.io_utils import split_plate  # noqa: E402
from src.metrics import ncc, ssd, zncc  # noqa: E402
from src.phase import phase_correlation  # noqa: E402
from src.postprocess import crop_wrap, gray_world  # noqa: E402
from src.synth import SynthConfig, make_plate  # noqa: E402


def textured(h=300, w=340, seed=0):
    """Smooth random texture with structure at several scales."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w), np.float32)
    for s in (1, 3, 8):
        img += gaussian_blur(rng.random((h, w)).astype(np.float32), s)
    img -= img.min()
    return img / img.max()


# ---------------------------------------------------------------- metrics
def test_zncc_self_is_one():
    a = textured()
    assert zncc(a, a) == pytest.approx(1.0, abs=1e-6)


def test_zncc_affine_invariance():
    a = textured()
    assert zncc(a, 2 * a + 3) == pytest.approx(1.0, abs=1e-6)


def test_ncc_and_ssd_basic():
    a = textured()
    assert ncc(a, a) == pytest.approx(1.0, abs=1e-6)
    assert ssd(a, a) == 0.0
    assert ssd(a, a + 0.1) < 0.0


# ---------------------------------------------------------------- filters
def test_gaussian_kernel_normalised():
    k = gaussian_kernel1d(1.5)
    assert k.sum() == pytest.approx(1.0, abs=1e-6)
    assert len(k) == 2 * 5 + 1


def test_sobel_sign_convention():
    ramp = np.tile(np.arange(20, dtype=np.float32), (20, 1))  # increases to the right
    gx, gy = sobel(ramp)
    assert gx[10, 10] > 0 and abs(gy[10, 10]) < 1e-5


def test_downsample_shape():
    assert downsample(np.zeros((101, 64), np.float32)).shape == (51, 32)
    assert max(build_pyramid(np.zeros((3000, 2600), np.float32), 500)[-1].shape) <= 500


# ---------------------------------------------------------------- plate split
def test_split_order_bgr():
    plate = np.concatenate([np.full((10, 4), v, np.float32) for v in (0.1, 0.5, 0.9)])
    b, g, r = split_plate(plate)
    assert b.mean() == pytest.approx(0.1) and g.mean() == pytest.approx(0.5) and r.mean() == pytest.approx(0.9)


# ---------------------------------------------------------------- alignment
@pytest.mark.parametrize("dx,dy", [(7, -4), (-12, 9), (0, 0), (3, 13)])
def test_single_scale_recovers_shift(dx, dy):
    ref = textured()
    mov = apply_shift(ref, -dx, -dy)  # mov(p) = ref(p + u)  ->  aligner must return u
    r = align_single_scale(mov, ref, radius=15, metric="zncc", feature="gradient")
    assert (r.dx, r.dy) == (dx, dy)


def test_sign_convention_applying_shift_aligns():
    ref = textured()
    mov = apply_shift(ref, 5, -8)
    r = align_single_scale(mov, ref, radius=15)
    aligned = apply_shift(mov, r.dx, r.dy)
    assert np.allclose(aligned[20:-20, 20:-20], ref[20:-20, 20:-20])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pyramid_on_synthetic_plate(seed):
    rng = np.random.default_rng(seed)
    base = np.dstack([textured(700, 760, seed + k) for k in range(3)])
    base[..., 1] = 0.6 * base[..., 2] + 0.4 * base[..., 1]  # correlated channels
    base[..., 0] = 0.6 * base[..., 2] + 0.4 * base[..., 0]
    plate, gt, _ = make_plate(base, rng, SynthConfig(max_shift_frac=0.05))
    b, g, r = split_plate(plate)
    for name, ch in (("g", g), ("r", r)):
        res = align_pyramid(ch, b, metric="zncc", feature="gradient", stop_size=200)
        assert abs(res.dx - gt[name][0]) <= 1 and abs(res.dy - gt[name][1]) <= 1


def test_pyramid_search_range_scales_with_image():
    """Shift of 8 % of the side: beyond a fixed coarse radius of 15 (15 * 2^2 + 6 = 66 px),
    inside the relative default (10 % of the coarsest level)."""
    ref = textured(1000, 1000, 5)
    dx, dy = 30, 80
    mov = apply_shift(ref, -dx, -dy)
    res = align_pyramid(mov, ref, feature="intensity", stop_size=300)
    assert (res.dx, res.dy) == (dx, dy) and not res.at_bound
    with pytest.warns(RuntimeWarning, match="edge of the search range"):
        fixed = align_pyramid(mov, ref, feature="intensity", stop_size=300, coarse_radius=15)
    assert fixed.at_bound and (fixed.dx, fixed.dy) != (dx, dy)


@pytest.mark.parametrize("dx,dy", [(17, -23), (-40, 6)])
def test_phase_correlation_recovers_shift(dx, dy):
    ref = textured(256, 288)
    mov = apply_shift(ref, -dx, -dy)
    r = phase_correlation(mov, ref, feature="intensity")
    assert (round(r.dx), round(r.dy)) == (dx, dy)


@pytest.mark.parametrize("metric", ["ssd", "ncc", "zncc"])
def test_fast_scorer_matches_direct_formula(metric):
    from src.align import FastScorer, score_shift

    ref = textured(120, 150, 3)
    mov = 0.7 * apply_shift(ref, 4, -3) + 0.1 + 0.01 * textured(120, 150, 9)
    fast = FastScorer(mov, ref, metric, 0.1)
    for dy, dx in [(0, 0), (3, -4), (-5, 7), (8, 2)]:
        direct, shrunk = score_shift(mov, ref, dy, dx, metric, 0.1)
        assert not shrunk
        assert fast(dy, dx) == pytest.approx(direct, rel=1e-6, abs=1e-9)


# ---------------------------------------------------------------- post-processing
def test_crop_wrap_removes_rolled_rows():
    rgb = np.zeros((50, 60, 3), np.float32)
    out, (t, b, l, r) = crop_wrap(rgb, [(3, -5), (-2, 4)])
    assert (t, b, l, r) == (4, 5, 3, 2) and out.shape == (41, 55, 3)


def test_gray_world_equal_means():
    rgb = np.random.default_rng(0).random((20, 20, 3)).astype(np.float32) * [0.5, 0.7, 0.9]
    m = gray_world(rgb).reshape(-1, 3).mean(0)
    assert np.ptp(m) < 1e-3
