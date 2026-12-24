"""Hand-written linear filters: Gaussian blur, Sobel, gradient magnitude, downsampling.

Only NumPy array arithmetic is used; no library filtering routine is called.
"""
from __future__ import annotations

import math

import numpy as np


def gaussian_kernel1d(sigma: float) -> np.ndarray:
    """Normalised 1-D Gaussian kernel with radius ceil(3*sigma)."""
    if sigma <= 0:
        return np.ones(1, dtype=np.float32)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


def convolve1d(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Correlate `img` with a 1-D kernel along `axis` (reflect padding).

    out[i] = sum_t kernel[t] * pad[i + t]. For the symmetric kernels used here
    correlation and convolution coincide; for the antisymmetric Sobel derivative
    the sign convention is handled in `sobel`.
    """
    k = np.asarray(kernel, dtype=np.float32)
    r = len(k) // 2
    if r == 0:
        return img.astype(np.float32, copy=True) * float(k[0])
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img.astype(np.float32, copy=False), pad, mode="reflect")
    n = img.shape[axis]
    out = np.zeros(img.shape, dtype=np.float32)
    for t, w in enumerate(k):
        if w == 0:
            continue
        sl = [slice(None)] * img.ndim
        sl[axis] = slice(t, t + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur: rows first, then columns."""
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    k = gaussian_kernel1d(sigma)
    return convolve1d(convolve1d(img, k, axis=1), k, axis=0)


def sobel(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sobel derivatives (gx, gy), S_x = [[-1,0,1],[-2,0,2],[-1,0,1]], S_y = S_x^T.

    S_x is separable: smoothing [1,2,1] along y times derivative [-1,0,1] along x.
    gx > 0 where intensity increases to the right; gy > 0 where it increases downward.
    """
    smooth = np.array([1.0, 2.0, 1.0], dtype=np.float32)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float32)
    gx = convolve1d(convolve1d(img, deriv, axis=1), smooth, axis=0)
    gy = convolve1d(convolve1d(img, deriv, axis=0), smooth, axis=1)
    return gx, gy


def gradient_magnitude(img: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """M = sqrt(gx^2 + gy^2) of the Gaussian-smoothed image."""
    gx, gy = sobel(gaussian_blur(img, sigma))
    return np.sqrt(gx * gx + gy * gy)


def downsample(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Blur with G_sigma (anti-aliasing), then keep every second row and column."""
    return gaussian_blur(img, sigma)[::2, ::2]


def build_pyramid(img: np.ndarray, stop_size: int = 500, sigma: float = 1.0) -> list[np.ndarray]:
    """Return [I^0, I^1, ..., I^L], halving until max(shape) <= stop_size."""
    levels = [img.astype(np.float32, copy=False)]
    while max(levels[-1].shape) > stop_size and min(levels[-1].shape) >= 32:
        levels.append(downsample(levels[-1], sigma))
    return levels
