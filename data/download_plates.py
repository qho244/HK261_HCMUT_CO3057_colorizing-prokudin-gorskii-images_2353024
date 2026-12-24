"""Download the Prokudin-Gorskii glass-plate scans listed in SOURCES.csv.

Full-resolution TIFFs (~35 MB each) go to data/plates_tif/ (not shipped with the
submission); small JPEG versions (~400x1024) go to data/plates/.
Source: Prokudin-Gorskii photograph collection, Library of Congress,
Prints and Photographs Division (public domain).
"""
import csv
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
UA = {"User-Agent": "Mozilla/5.0 (coursework download script)"}


def remote_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, headers=UA, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except Exception:
        return None


def fetch(url: str, dest: Path, retries: int = 4) -> bool:
    expected = remote_size(url)
    if dest.exists() and dest.stat().st_size > 0 and (expected is None or dest.stat().st_size == expected):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            got = tmp.stat().st_size
            if expected is not None and got != expected:  # truncated transfer
                raise IOError(f"truncated download: {got} of {expected} bytes")
            tmp.replace(dest)
            return True
        except Exception as e:  # network errors are reported, not hidden
            print(f"  retry {k + 1}/{retries} for {url}: {e}", file=sys.stderr)
            time.sleep(3 * (k + 1))
    return False


def main(tif: bool = True) -> int:
    rows = list(csv.DictReader(open(HERE / "SOURCES.csv", encoding="utf-8")))
    failed = []
    for row in rows:
        stem = Path(row["file"]).stem
        ok = fetch(row["jpg_url"], HERE / "plates" / f"{stem}.jpg")
        if tif:
            ok &= fetch(row["tif_url"], HERE / "plates_tif" / row["file"])
        print(("ok    " if ok else "FAILED"), row["file"])
        if not ok:
            failed.append(row["file"])
    if failed:
        print("Could not download:", failed, "- download them by hand from the URLs in SOURCES.csv")
    return len(failed)


if __name__ == "__main__":
    sys.exit(main(tif="--jpg-only" not in sys.argv))
