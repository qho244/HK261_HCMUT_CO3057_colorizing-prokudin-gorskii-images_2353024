"""Reproduce every table, figure and image of the report with one command.

    python run_all.py              # everything (downloads the LoC plates if missing)
    python run_all.py --only e1 e6 # selected steps

Steps: unit tests -> data download -> E1..E9 -> method figures -> screenshots.
Outputs go to results/ (tables/*.csv, figures/*.png, images/, logs/).
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
STEPS = [
    ("tests", [PY, "-m", "pytest", "-q", "tests"]),
    ("download", [PY, "data/download_plates.py"]),
    ("e1", [PY, "experiments/e1_metrics.py"]),
    ("e2", [PY, "experiments/e2_pyramid.py"]),
    ("e3", [PY, "experiments/e3_robustness.py"]),
    ("e4", [PY, "experiments/e4_model_limits.py"]),
    ("e5", [PY, "experiments/e5_sensitivity.py"]),
    ("e6", [PY, "experiments/e6_real_plates.py"]),
    ("e6local", [PY, "experiments/e6_local.py"]),
    ("e7", [PY, "experiments/e7_scene_types.py"]),
    ("e8", [PY, "experiments/e8_compare_libraries.py"]),
    ("e9", [PY, "experiments/e9_postprocess.py"]),
    ("figures", [PY, "experiments/fig_method.py"]),
]


def environment() -> dict:
    import numpy

    info = dict(python=platform.python_version(), numpy=numpy.__version__, os=platform.platform(),
                cpu=platform.processor(), logical_cpus=os.cpu_count())
    try:
        if sys.platform == "win32":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name; "
                                  "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)"],
                                 capture_output=True, text=True, timeout=60).stdout.split("\n")
            info["cpu"], info["ram_gb"] = out[0].strip(), out[1].strip()
    except Exception:
        pass
    return info


def step_tail(text: str) -> str:
    """Line shown in the summary: the last progress line of common.log, else the last line."""
    out = [ln for ln in text.strip().splitlines() if ln.strip()]
    logged = [ln for ln in out if ln.startswith("[")]
    return ((logged or out)[-1:] or [""])[0]


def resummarise(logs: Path) -> int:
    """Re-render run_all_summary.txt of the last run (same steps, status and timings) with the
    description column taken from each step's own log by step_tail()."""
    path = logs / "run_all_summary.txt"
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        parts = ln.split()
        if len(parts) >= 4 and parts[3] == "s" and (logs / f"{parts[0]}.txt").exists():
            tail = step_tail((logs / f"{parts[0]}.txt").read_text(encoding="utf-8"))
            ln = f"{parts[0]:9s} {parts[1]:12s} {float(parts[2]):7.1f} s   {tail[:90]}"
        out.append(ln)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="run only these steps: " + " ".join(s for s, _ in STEPS))
    ap.add_argument("--resummarise", action="store_true",
                    help="re-render the summary of the last run from its logs (no step is run)")
    args = ap.parse_args()
    logs = ROOT / "results" / "logs"
    if args.resummarise:
        return resummarise(logs)
    logs.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    env = environment()
    with open(ROOT / "results" / "tables" / "environment.csv", "w", encoding="utf-8") as f:
        f.write("key,value\n" + "".join(f"{k},\"{v}\"\n" for k, v in env.items()))
    summary, failed = [], []
    t_all = time.perf_counter()
    for name, cmd in STEPS:
        if args.only and name not in args.only:
            continue
        t0 = time.perf_counter()
        print(f"==> {name}: {' '.join(Path(c).name if i == 0 else c for i, c in enumerate(cmd))}", flush=True)
        with open(logs / f"{name}.txt", "w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace")
            log.write(proc.stdout)
        tail = [step_tail(proc.stdout)]
        dt = time.perf_counter() - t0
        status = "ok" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
        summary.append(f"{name:9s} {status:12s} {dt:7.1f} s   {tail[0][:90]}")
        print("    " + summary[-1], flush=True)
        if proc.returncode != 0:
            failed.append(name)
    total = time.perf_counter() - t_all
    lines = ["run_all summary", "=" * 60, *summary, "=" * 60, f"total {total / 60:.1f} min;  failed: {failed or 'none'}"]
    (logs / "run_all_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    # screenshots are rendered last so that they show this run's own logs
    if not args.only or "screens" in args.only:
        proc = subprocess.run([PY, "experiments/fig_screens.py"], cwd=ROOT, capture_output=True, text=True)
        print("==> screens:", "ok" if proc.returncode == 0 else "FAILED\n" + proc.stderr[-2000:])
        failed += [] if proc.returncode == 0 else ["screens"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
