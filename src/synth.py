"""Synthetic glass plates with known ground-truth shifts (Section 6 of the report).

Recipe: split B, G, R -> crop G and R at random offsets from a larger image (no wrap)
-> per-channel gain/offset (optional gamma) -> Gaussian noise -> black/white border
-> stack vertically B, G, R. The crop offset of a channel relative to B is exactly
the shift (dx, dy) that the aligner must return for that channel.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .filters import downsample


def warp_similarity(ch: np.ndarray, angle_deg: float = 0.0, scale: float = 1.0, center=None) -> np.ndarray:
    """Rotate/scale a channel about `center` with inverse mapping + bilinear interpolation."""
    if angle_deg == 0 and scale == 1:
        return ch
    h, w = ch.shape
    cy, cx = center if center is not None else ((h - 1) / 2.0, (w - 1) / 2.0)
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yr, xr = yy - cy, xx - cx
    # source = R(-t) (p - c) / scale + c
    xs = (c * xr + s * yr) / scale + cx
    ys = (-s * xr + c * yr) / scale + cy
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    a = ch[y0, x0] * (1 - fx) + ch[y0, x0 + 1] * fx
    b = ch[y0 + 1, x0] * (1 - fx) + ch[y0 + 1, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


def warp_affine(ch: np.ndarray, A, t=(0.0, 0.0), center=None) -> np.ndarray:
    """out(p) = ch(A (p - c) + c + t) with bilinear interpolation (inverse mapping).

    A is a 2 x 2 matrix acting on (x, y) column vectors, t = (tx, ty) a translation in pixels.
    """
    h, w = ch.shape
    cy, cx = center if center is not None else ((h - 1) / 2.0, (w - 1) / 2.0)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xr, yr = xx - cx, yy - cy
    xs = A[0][0] * xr + A[0][1] * yr + cx + t[0]
    ys = A[1][0] * xr + A[1][1] * yr + cy + t[1]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0, y0 = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = xs - x0, ys - y0
    a = ch[y0, x0] * (1 - fx) + ch[y0, x0 + 1] * fx
    b = ch[y0 + 1, x0] * (1 - fx) + ch[y0 + 1, x0 + 1] * fx
    return (a * (1 - fy) + b * fy).astype(np.float32)


def prepare_reference(rgb: np.ndarray, crop_frac: float = 0.12, n_down: int = 1) -> np.ndarray:
    """Remove the border of a colour reference (wrap-around fringes) and downsample n times."""
    h, w = rgb.shape[:2]
    cy, cx = int(crop_frac * h), int(crop_frac * w)
    out = rgb[cy : h - cy, cx : w - cx]
    for _ in range(n_down):
        out = np.stack([downsample(out[..., k]) for k in range(3)], axis=2)
    return out.astype(np.float32)


@dataclass
class SynthConfig:
    max_shift_frac: float = 0.03   # of the short frame side
    shift_magnitude: float | None = None  # if set, |u| is fixed to this fraction (random direction)
    gain_range: tuple = (0.8, 1.2)
    offset_range: float = 0.05
    gamma: float = 1.0             # applied to G and R only (B kept linear)
    gain_ratio: float = 1.0        # extra multiplicative gain on G and R
    noise_sigma: float = 0.01
    border_frac: float = 0.04      # black border width (fraction of short side)
    rotation_deg: float = 0.0      # applied to G and R (R gets the opposite sign)
    scale: float = 1.0             # applied to G and R (R gets 1/scale)


def _random_shift(rng, cfg: SynthConfig, short: int):
    if cfg.shift_magnitude is not None:
        mag = cfg.shift_magnitude * short
        ang = rng.uniform(0, 2 * math.pi)
        return int(round(mag * math.cos(ang))), int(round(mag * math.sin(ang)))
    m = int(round(cfg.max_shift_frac * short))
    return int(rng.integers(-m, m + 1)), int(rng.integers(-m, m + 1))


def _add_border(frame: np.ndarray, rng, frac: float) -> np.ndarray:
    if frac <= 0:
        return frame
    h, w = frame.shape
    out = frame.copy()
    base = frac * min(h, w)
    widths = [max(1, int(round(base * rng.uniform(0.7, 1.3)))) for _ in range(4)]
    t, b, l, r = widths
    out[:t] = 0.03
    out[h - b :] = 0.03
    out[:, :l] = 0.03
    out[:, w - r :] = 0.03
    edge = max(1, int(0.25 * base))  # thin bright band outside the black frame (plate edge)
    out[: min(edge, t)] = 0.95
    out[:, : min(edge, l)] = 0.95
    return out


def make_plate(rgb: np.ndarray, rng: np.random.Generator, cfg: SynthConfig | None = None,
               frame_size: tuple[int, int] | None = None):
    """Return (plate, gt, frames) where gt = {'g': (dx, dy), 'r': (dx, dy)}."""
    cfg = cfg or SynthConfig()
    H, W = rgb.shape[:2]
    if frame_size is None:
        short_guess = min(H, W)
        m = int(math.ceil(max(cfg.max_shift_frac, cfg.shift_magnitude or 0) * short_guess)) + 2
        h, w = H - 2 * m, W - 2 * m
    else:
        h, w = frame_size
    my, mx = (H - h) // 2, (W - w) // 2
    short = min(h, w)
    gt = {}
    frames = {}
    for name, ch_idx, sign in (("b", 2, 0), ("g", 1, 1), ("r", 0, -1)):
        ch = rgb[..., ch_idx]
        if name == "b":
            dx, dy = 0, 0
        else:
            dx, dy = _random_shift(rng, cfg, short)
            dx = int(np.clip(dx, -mx, mx))
            dy = int(np.clip(dy, -my, my))
            gt[name] = (dx, dy)
            if cfg.rotation_deg or cfg.scale != 1:
                sc = cfg.scale if sign > 0 else 1.0 / cfg.scale
                ch = warp_similarity(ch, sign * cfg.rotation_deg, sc,
                                     center=(my + dy + (h - 1) / 2.0, mx + dx + (w - 1) / 2.0))
        frame = ch[my + dy : my + dy + h, mx + dx : mx + dx + w].astype(np.float32)
        if name != "b":
            if cfg.gamma != 1:
                frame = np.power(np.clip(frame, 0, 1), cfg.gamma)
            frame = frame * cfg.gain_ratio
        gain = rng.uniform(*cfg.gain_range)
        off = rng.uniform(-cfg.offset_range, cfg.offset_range)
        frame = gain * frame + off
        if cfg.noise_sigma > 0:
            frame = frame + rng.normal(0, cfg.noise_sigma, frame.shape).astype(np.float32)
        frame = _add_border(np.clip(frame, 0, 1), rng, cfg.border_frac)
        frames[name] = frame
    plate = np.concatenate([frames["b"], frames["g"], frames["r"]], axis=0)
    return plate, gt, frames
