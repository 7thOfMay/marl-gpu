"""Screenshots every dashboard panel on its own, for the report's figures.

    python -m dashboard.panels            (after python -m dashboard.build)

Opens dashboard.html in headless Chrome in focus mode (#d2.light.d2-strip shows one
panel alone at a readable width), saves a 2x screenshot per panel and crops it to the
panel's card. Output: dashboard/shots/panels/<panel>.png.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
OUT = HERE / "shots" / "panels"
PAGE_BG = (246, 246, 243)  # --page in the light theme
SCALE = 2

# panel id -> (screen, extra option such as the D3 policy, viewport width, viewport height) in CSS px.
# Narrow viewports keep the text large once the image is scaled to the report's text width;
# wide tables get more room so no column is cut.
PANELS = {
    "d1-tiles": ("d1", None, 760, 520), "d1-val": ("d1", None, 900, 520), "d1-train": ("d1", None, 760, 520),
    "d1-ent": ("d1", None, 760, 520), "d1-pl": ("d1", None, 760, 520), "d1-vl": ("d1", None, 760, 520),
    "d1-runs": ("d1", None, 1180, 560),
    "d2-tiles": ("d2", None, 760, 520), "d2-strip": ("d2", None, 900, 600), "d2-load": ("d2", None, 760, 600),
    "d2-valtest": ("d2", None, 900, 560), "d2-table": ("d2", None, 1100, 680),
    "d3-tiles": ("d3", None, 760, 520), "d3-heat": ("d3", "MAPPO", 900, 600),
    "d3-heat-bestfit": ("d3", "BestFit", 900, 600), "d3-queue": ("d3", None, 760, 560),
    "d3-util": ("d3", None, 760, 560), "d3-size": ("d3", None, 760, 700), "d3-peak": ("d3", "MAPPO", 900, 1400),
}


def chrome() -> str:
    for c in (os.environ.get("CHROME"), r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chrome")):
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("Chrome or Edge not found; set CHROME to its path")


def crop_to_card(path: Path, margin: int = 4 * SCALE) -> None:
    """Crops the screenshot to the area that differs from the page background."""
    img = Image.open(path).convert("RGB")
    diff = ImageChops.difference(img, Image.new("RGB", img.size, PAGE_BG)).convert("L")
    box = diff.point(lambda v: 255 if v > 6 else 0).getbbox()
    if box:
        l, t, r, b = box
        img.crop((max(l - margin, 0), max(t - margin, 0), min(r + margin, img.width),
                  min(b + margin, img.height))).save(path)


def main():
    page = (HERE / "dashboard.html").resolve()
    if not page.exists():
        raise FileNotFoundError("build the dashboard first: python -m dashboard.build")
    OUT.mkdir(parents=True, exist_ok=True)
    exe = chrome()
    for name, (screen, option, width, height) in PANELS.items():
        panel = name.replace("-bestfit", "")
        frag = f"{screen}.light.{panel}" + (f".{option}" if option else "")
        target = OUT / f"{name}.png"
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--force-device-scale-factor={SCALE}", f"--window-size={width},{height}",
                        "--virtual-time-budget=6000", f"--screenshot={target}", f"{page.as_uri()}#{frag}"],
                       check=True, capture_output=True)
        crop_to_card(target)
        w, h = Image.open(target).size
        print(f"{name:18s} {w}x{h}")


if __name__ == "__main__":
    main()
