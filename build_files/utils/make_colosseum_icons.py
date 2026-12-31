# SPDX-License-Identifier: GPL-2.0-or-later
"""Makes every picture of the Colosseum logo that the app shows, from assets/branding/colosseum.svg. Edge draws each size from the drawing itself.

    python build_files/utils/make_colosseum_icons.py [folder for a copy of each size as PNG]

Needs Pillow and Microsoft Edge."""
import io
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SIZES = 16, 20, 24, 32, 40, 48, 64, 128, 256
CREAM, DARK = "#FFF4DD", "#20222B"
MARGIN = .08        # of the tile's width, left and right of the logo
LOGO = (ROOT / "assets/branding/colosseum.svg").read_text(encoding="utf-8")
SHAPE = 240 / 400   # height of the logo for its width


def logo(x: float, y: float, width: float, fill: str) -> str:
    """The logo inside another drawing."""
    placed = LOGO.replace('width="400" height="240"', f'x="{x}" y="{y}" width="{width}" height="{width * SHAPE}"')
    return placed.replace(CREAM, fill)


def tile(n: int) -> str:
    wide = n * (1 - 2 * MARGIN)
    return f'<rect width="{n}" height="{n}" rx="{n * .19}" fill="{DARK}"/>' + logo(n * MARGIN, (n - wide * SHAPE) / 2, wide, CREAM)


def page(n: int) -> str:
    """A sheet of paper with a folded corner. The logo is dark, because cream doesn't show on white."""
    line = max(1, n / 128)
    left, top = round(n * .13) + line / 2, round(n * .03) + line / 2
    right, low, fold = n - left, n - top, n * .22
    wide = (right - left) * (1 - MARGIN)
    return (f'<path d="M{left} {top}H{right - fold}L{right} {top + fold}V{low}H{left}Z" fill="#fff" stroke="#8a8d98" stroke-width="{line}" stroke-linejoin="round"/>'
            f'<path d="M{right - fold} {top}V{top + fold}H{right}Z" fill="#d5d7de" stroke="#8a8d98" stroke-width="{line}" stroke-linejoin="round"/>'
            + logo((n - wide) / 2, n * .57 - wide * SHAPE / 2, wide, DARK))


def splash() -> str:
    font = (ROOT / "release/datafiles/fonts/Inter.woff2").as_uri()
    return (f'<style>@font-face{{font-family:Inter;src:url("{font}")}}text{{font-family:Inter;text-anchor:middle;fill:{CREAM}}}</style>'
            f'<rect width="2000" height="1000" fill="{DARK}"/>' + logo(650, 190, 700, CREAM) +
            '<text x="1000" y="770" font-size="120" font-weight="600">Colosseum</text>'
            '<text x="1000" y="850" font-size="40" opacity=".65">Based on Blender</text>')


def photo(drawings: list[tuple[int, int, str]]) -> list[Image.Image]:
    """Each (width, height, drawing) as Edge draws it at just that size."""
    edge = next(p for p in (Path(os.environ[k]) / "Microsoft/Edge/Application/msedge.exe" for k in ("ProgramFiles(x86)", "ProgramFiles")) if p.exists())
    at, boxes, body = 0, [], []
    for w, h, drawing in drawings:
        boxes.append((0, at, w, at + h))
        body.append(f'<svg xmlns="http://www.w3.org/2000/svg" style="position:absolute;left:0;top:{at}px" width="{w}" height="{h}">{drawing}</svg>')
        at += h
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        html, png = Path(tmp) / "logo.html", Path(tmp) / "logo.png"
        html.write_text(f'<!doctype html><meta charset="utf-8"><body style="margin:0;background:transparent">{"".join(body)}', encoding="utf-8")
        subprocess.run([edge, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1", "--allow-file-access-from-files", "--default-background-color=00000000",
                        f"--user-data-dir={tmp}/profile", f"--window-size={max(w for w, _, _ in drawings) + 600},{at + 300}", "--virtual-time-budget=5000", f"--screenshot={png}", html.as_uri()],
                       check=True, capture_output=True, timeout=120)
        whole = Image.open(png).convert("RGBA")
        return [whole.crop(b) for b in boxes]


def png(im: Image.Image) -> bytes:
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue()


def bitmap(im: Image.Image) -> bytes:
    """As Windows keeps the smaller sizes: rows from the bottom up, blue first, then a mask of what is empty."""
    n = im.width
    head = struct.pack("<3I2H6I", 40, n, 2 * n, 1, 32, 0, 0, 0, 0, 0, 0)
    alpha, row = im.getchannel("A").load(), (n + 31) // 32 * 4
    mask = b"".join(sum(1 << (n - 1 - x) for x in range(n) if not alpha[x, y]).__lshift__(row * 8 - n).to_bytes(row, "big") for y in reversed(range(n)))
    return head + im.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes("raw", "BGRA") + mask


def ico(pictures: list[Image.Image]) -> bytes:
    at, heads, bodies = 6 + 16 * len(pictures), [], []
    for im in reversed(pictures):
        body = png(im) if im.width == 256 else bitmap(im)
        heads.append(struct.pack("<4B2H2I", im.width % 256, im.height % 256, 0, 0, 1, 32, len(body), at))
        bodies.append(body)
        at += len(body)
    return struct.pack("<3H", 0, 1, len(pictures)) + b"".join(heads + bodies)


def main():
    drawn = photo([(n, n, draw(n)) for draw in (tile, page) for n in SIZES] + [(2000, 1000, splash())])
    app, file, front = drawn[:len(SIZES)], drawn[len(SIZES):-1], drawn[-1]
    (ROOT / "release/windows/icons/winblender.ico").write_bytes(ico(app))
    (ROOT / "release/windows/icons/winblenderfile.ico").write_bytes(ico(file))
    (ROOT / "release/datafiles/splash.png").write_bytes(png(front.convert("RGB")))
    # The app colours its icons itself, takes how bright they are for how solid, and counts 1600 units for the height of one.
    icon = re.sub(r"\s*<title>.*?</title>", "", LOGO).replace('width="400" height="240"', 'width="1800" height="1080"').replace(CREAM, "#fff")
    (ROOT / "release/datafiles/icons_svg/colosseum.svg").write_text(icon, encoding="utf-8", newline="\n")
    if len(sys.argv) > 1:
        to = Path(sys.argv[1])
        to.mkdir(parents=True, exist_ok=True)
        for name, pictures in (("app", app), ("file", file)):
            for im in pictures:
                im.save(to / f"{name}-{im.width}.png")


if __name__ == "__main__":
    main()
