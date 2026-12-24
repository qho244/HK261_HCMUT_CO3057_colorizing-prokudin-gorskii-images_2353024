"""Shared helpers for the experiment scripts (data loading, parallel runs, plotting style)."""
from __future__ import annotations

import csv
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from src.align import align_pyramid, align_single_scale  # noqa: E402
from src.io_utils import read_rgb  # noqa: E402
from src.phase import phase_correlation  # noqa: E402
from src.synth import prepare_reference  # noqa: E402

DATA = ROOT / "data"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
IMAGES = RESULTS / "images"
for d in (TABLES, FIGURES, IMAGES):
    d.mkdir(parents=True, exist_ok=True)

# Colour references for the synthetic experiments (LoC plates as colourised in a public
# CS194-26 student repository; train_color.jpg excluded because its R channel is ~4 px off).
REFERENCE_NAMES = ["boy", "emir", "girls", "harvesters", "icon", "lady", "melons", "mosque",
                   "onion_church", "self_portrait", "three_generations", "village", "workshop"]
SEEDS = [0, 1, 2]
SUCCESS_PX = 2.0

# label shown in tables/figures for each method id
METHOD_LABELS = {
    "ssd-int": "SSD / intensity",
    "ssd-grad": "SSD / gradient",
    "ncc-int": "NCC / intensity",
    "ncc-grad": "NCC / gradient",
    "zncc-int": "ZNCC / intensity",
    "zncc-grad": "ZNCC / gradient (main)",
    "phase-int": "Phase corr. / intensity",
    "phase-grad": "Phase corr. / gradient",
    "zncc-grad-r15": "ZNCC / gradient, fixed coarse radius 15",
}

# validated categorical slots (light mode), assigned in fixed order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"


def seed_for(*parts: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(p) for p in parts]))


@lru_cache(maxsize=None)
def reference(name: str, n_down: int = 1) -> np.ndarray:
    """Cropped colour reference, downsampled n_down times (default ~1400 x 1200 px)."""
    rgb = read_rgb(DATA / "reference_colour" / f"{name}_color.jpg")
    return prepare_reference(rgb, crop_frac=0.12, n_down=n_down)


def estimate(method: str, mov, ref, **kw):
    """Run one method; returns (dx, dy, seconds, n_evals)."""
    t0 = time.perf_counter()
    if method.startswith("phase"):
        feat = "gradient" if method.endswith("grad") else "intensity"
        r = phase_correlation(mov, ref, feature=feat, sigma_feat=kw.get("sigma_feat", 1.5))
        return round(r.dx), round(r.dy), time.perf_counter() - t0, 1
    parts = method.split("-")
    metric, feat = parts[0], {"int": "intensity", "grad": "gradient"}[parts[1]]
    if len(parts) == 3 and parts[2].startswith("r"):  # ablation: fixed coarse radius, e.g. zncc-grad-r15
        kw["coarse_radius"] = int(parts[2][1:])
    if kw.pop("single_scale", False):
        r = align_single_scale(mov, ref, radius=kw.pop("radius"), metric=metric, feature=feat, **kw)
        estimate.last_at_bound = False
    else:
        r = align_pyramid(mov, ref, metric=metric, feature=feat, **kw)
        estimate.last_at_bound = r.at_bound
    return r.dx, r.dy, time.perf_counter() - t0, r.n_evals


def error(est, gt) -> float:
    return float(np.hypot(est[0] - gt[0], est[1] - gt[1]))


def pool_map(func, tasks, processes: int | None = None):
    """Run tasks in parallel (spawn-safe on Windows); results keep task order."""
    import multiprocessing as mp
    import warnings

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    processes = processes or max(1, min(12, (os.cpu_count() or 2) - 2))
    if processes == 1 or len(tasks) <= 1:
        return [func(t) for t in tasks]
    with mp.get_context("spawn").Pool(processes) as pool:
        return pool.map(func, tasks, chunksize=1)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarise(rows: list[dict], keys: list[str]) -> list[dict]:
    """Group rows by `keys` and report success rate, mean/median error and mean time."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for k, rs in groups.items():
        e = np.array([float(r["error_px"]) for r in rs])
        t = np.array([float(r["seconds"]) for r in rs])
        d = dict(zip(keys, k))
        d.update(n=len(rs), success_rate=float(np.mean(e <= SUCCESS_PX)), success_rate_3px=float(np.mean(e <= 3.0)), mean_error_px=float(e.mean()),
                 median_error_px=float(np.median(e)), max_error_px=float(e.max()), mean_seconds=float(t.mean()))
        out.append(d)
    return out


def plot_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight",
        "lines.linewidth": 2.0, "lines.markersize": 5,
    })
    return plt


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
