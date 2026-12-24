"""Post-processing of the aligned RGB image (all hand-written)."""
from __future__ import annotations

import numpy as np


def crop_wrap(rgb: np.ndarray, shifts) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Remove rows/columns that np.roll wrapped around. `shifts` = [(dx, dy), ...]."""
    dys = [dy for _, dy in shifts] + [0]
    dxs = [dx for dx, _ in shifts] + [0]
    top, bottom = max(dys), max(-d for d in dys)
    left, right = max(dxs), max(-d for d in dxs)
    h, w = rgb.shape[:2]
    return rgb[top : h - bottom, left : w - right], (top, bottom, left, right)


def _line_is_border(lines: np.ndarray, dark: float, bright: float, chan_diff: float) -> np.ndarray:
    """lines: (n, length, 3). A line is border if it is mostly black, mostly white,
    or the three channels disagree strongly along it (misregistered plate edge)."""
    lum = lines.mean(axis=2)
    mean = lum.mean(axis=1)
    spread = (lines.max(axis=2) - lines.min(axis=2)).mean(axis=1)
    return (mean < dark) | (mean > bright) | (spread > chan_diff)


def auto_crop(rgb: np.ndarray, max_frac: float = 0.10, dark: float = 0.12, bright: float = 0.90,
              chan_diff: float = 0.45, patience: float = 0.15) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Scan inwards from every edge (at most `max_frac` of the size) and drop border lines.

    The cut is placed after the innermost border line found before `patience * scan`
    consecutive clean lines are seen, so isolated dark rows of real content deep
    inside the scan window do not trigger large crops.
    """
    h, w = rgb.shape[:2]

    def scan(get_lines, n_max):
        flags = _line_is_border(get_lines(n_max), dark, bright, chan_diff)
        cut, clean, limit = 0, 0, max(3, int(patience * n_max))
        for i, f in enumerate(flags):
            if f:
                cut, clean = i + 1, 0
            else:
                clean += 1
                if clean >= limit:
                    break
        return cut

    ny, nx = max(1, int(max_frac * h)), max(1, int(max_frac * w))
    top = scan(lambda n: rgb[:n], ny)
    bottom = scan(lambda n: rgb[::-1][:n], ny)
    left = scan(lambda n: rgb[:, :n].transpose(1, 0, 2), nx)
    right = scan(lambda n: rgb[:, ::-1][:, :n].transpose(1, 0, 2), nx)
    return rgb[top : h - bottom, left : w - right], (top, bottom, left, right)


def contrast_stretch(rgb: np.ndarray, lo: float = 1.0, hi: float = 99.0) -> np.ndarray:
    """Linear stretch so that the lo/hi percentiles (over all channels) map to 0/1."""
    a, b = np.percentile(rgb, [lo, hi])
    return np.clip((rgb - a) / max(b - a, 1e-6), 0.0, 1.0)


def gray_world(rgb: np.ndarray) -> np.ndarray:
    """Scale each channel so that the three channel means become equal."""
    means = rgb.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    return np.clip(rgb * (target / np.maximum(means, 1e-6)), 0.0, 1.0)
