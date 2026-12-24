"""Generic one-variable-at-a-time runner for the synthetic experiments E3-E5."""
from __future__ import annotations

from dataclasses import replace

from common import REFERENCE_NAMES, SEEDS, error, estimate, log, pool_map, reference, seed_for

from src.io_utils import split_plate
from src.synth import SynthConfig, make_plate


def plate_for(img_idx: int, seed: int, cfg: SynthConfig, exp: int, cond: int):
    rng = seed_for(exp, img_idx, seed, cond)
    return make_plate(reference(REFERENCE_NAMES[img_idx]), rng, cfg)


def _task(args):
    exp, cond_idx, variable, value, cfg_kw, align_kw, methods, img_idx, seed = args
    cfg = replace(SynthConfig(), **cfg_kw)
    # the random stream depends on (experiment, image, seed) only: every condition sees the same
    # shifts, gains and noise draws, so only the studied variable changes between conditions
    plate, gt, _ = plate_for(img_idx, seed, cfg, exp, 0)
    b, g, r = split_plate(plate)
    rows = []
    for m in methods:
        for name, ch in (("G", g), ("R", r)):
            dx, dy, sec, n = estimate(m, ch, b, **dict(align_kw))
            gtc = gt[name.lower()]
            rows.append(dict(variable=variable, value=value, method=m, image=REFERENCE_NAMES[img_idx],
                             seed=seed, channel=name, gt_dx=gtc[0], gt_dy=gtc[1], est_dx=dx, est_dy=dy,
                             error_px=error((dx, dy), gtc), seconds=sec, n_evals=n))
    return rows


def run_conditions(exp: int, conditions, methods, images=None, seeds=None):
    """conditions: list of (variable, value, synth_kwargs, align_kwargs)."""
    images = list(range(len(REFERENCE_NAMES))) if images is None else images
    seeds = SEEDS if seeds is None else seeds
    tasks = [(exp, ci, var, val, kw, tuple(sorted(akw.items())), tuple(methods), i, s)
             for ci, (var, val, kw, akw) in enumerate(conditions) for i in images for s in seeds]
    log(f"E{exp}: {len(tasks)} plates, methods={methods}")
    return [r for rs in pool_map(_task, tasks) for r in rs]
