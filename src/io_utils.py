"""Image input/output helpers (Pillow / tifffile only read and write pixels)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # the LoC scans are large but trusted


def read_gray(path: str | Path) -> np.ndarray:
    """Read a grayscale plate scan as float32 in [0, 1] (8- or 16-bit input)."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        arr = tifffile.imread(str(path))
    else:
        arr = np.asarray(Image.open(path))
    if arr.ndim == 3:  # some scans are stored as RGB with equal channels
        arr = arr[..., :3].mean(axis=2)
    if arr.dtype == np.uint16:
        out = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        out = arr.astype(np.float32) / 255.0
    else:
        out = arr.astype(np.float32)
        out = (out - out.min()) / max(float(out.max() - out.min()), 1e-12)
    return out


def read_rgb(path: str | Path) -> np.ndarray:
    """Read a colour image as float32 RGB in [0, 1]."""
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def split_plate(plate: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a plate into three equal frames; top-to-bottom order is B, G, R."""
    h = plate.shape[0] // 3
    return plate[:h], plate[h : 2 * h], plate[2 * h : 3 * h]


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def save_image(path: str | Path, img: np.ndarray, quality: int = 92, max_side: int | None = None) -> None:
    """Save a float image in [0, 1] (gray or RGB) as JPEG/PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(to_uint8(img))
    if max_side is not None and max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.LANCZOS)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.save(path, quality=quality)
    else:
        im.save(path)
