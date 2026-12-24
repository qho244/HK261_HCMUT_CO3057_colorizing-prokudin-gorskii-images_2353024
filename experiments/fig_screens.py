"""Render terminal outputs, the core code and the folder tree as images for the report.

Every image is drawn from a real file: results/logs/*.txt (written by run_all.py),
src/align.py and the actual directory listing. Nothing is typed by hand.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import FIGURES, ROOT

BG, FG, DIM = (30, 30, 30), (230, 230, 230), (150, 150, 150)


def mono(size=15):
    for name in ("consola.ttf", "DejaVuSansMono.ttf", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def terminal(lines, out: Path, title: str, width_chars=100):
    font = mono()
    lines = [ln[:width_chars] for ln in lines]
    cw = font.getbbox("M")[2]
    lh = 19
    w = cw * width_chars + 40
    h = lh * len(lines) + 60
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 28), fill=(55, 55, 55))
    for i, c in enumerate(((237, 106, 94), (245, 191, 79), (98, 197, 84))):
        d.ellipse((12 + 20 * i, 9, 24 + 20 * i, 21), fill=c)
    d.text((90, 6), title, font=mono(14), fill=DIM)
    for i, ln in enumerate(lines):
        col = (120, 200, 120) if ("passed" in ln or " ok " in ln) else (240, 120, 110) if "FAIL" in ln else FG
        d.text((20, 40 + i * lh), ln, font=font, fill=col)
    im.save(out)


def tree(root: Path, max_files=6):
    skip = {"__pycache__", ".pytest_cache", "plates_tif"}
    lines = [root.name + "/"]

    def walk(p: Path, prefix: str):
        items = sorted([x for x in p.iterdir() if x.name not in skip and not x.name.startswith(".")],
                       key=lambda x: (x.is_file(), x.name))
        dirs = [x for x in items if x.is_dir()]
        files = [x for x in items if x.is_file()]
        shown = files[:max_files]
        entries = dirs + shown
        for i, x in enumerate(entries):
            last = i == len(entries) - 1 and len(files) <= max_files
            lines.append(prefix + ("`-- " if last else "|-- ") + x.name + ("/" if x.is_dir() else ""))
            if x.is_dir() and x.parent.name != "images":
                walk(x, prefix + ("    " if last else "|   "))
        if len(files) > max_files:
            lines.append(prefix + f"`-- ... ({len(files) - max_files} more files)")

    walk(root, "")
    return lines


def code_image(path: Path, start: str, end: str, out: Path):
    from pygments import highlight
    from pygments.formatters import ImageFormatter
    from pygments.lexers import PythonLexer

    src = path.read_text(encoding="utf-8").splitlines()
    i0 = next(i for i, ln in enumerate(src) if ln.startswith(start))
    i1 = next(i for i, ln in enumerate(src) if i > i0 and ln.startswith(end))
    code = "\n".join(src[i0:i1]).rstrip() + "\n"
    fmt = ImageFormatter(font_name="Consolas", font_size=15, line_numbers=True, line_number_start=i0 + 1,
                         style="default", line_pad=3)
    out.write_bytes(highlight(code, PythonLexer(), fmt))


def run():
    logs = ROOT / "results" / "logs"
    if (logs / "tests.txt").exists():
        terminal(["$ python -m pytest -q tests"] + (logs / "tests.txt").read_text(encoding="utf-8").splitlines(),
                 FIGURES / "screen_pytest.png", "unit tests")
    if (logs / "run_all_summary.txt").exists():
        terminal(["$ python run_all.py"] + (logs / "run_all_summary.txt").read_text(encoding="utf-8").splitlines(),
                 FIGURES / "screen_run_all.png", "run_all.py")
    terminal(tree(ROOT), FIGURES / "screen_tree.png", "submission folder", width_chars=60)
    code_image(ROOT / "src" / "align.py", "def align_pyramid", "def apply_shift", FIGURES / "screen_code_align.png")


if __name__ == "__main__":
    run()
