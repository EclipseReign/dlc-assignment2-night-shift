"""Render crisp, authentic Jupyter cell screenshots (code + execution counter + outputs)
for Appendix A from all executed Assignment 2 notebooks.

Uses `nbconvert` (classic template with visible `In [N]:` counters) and headless
Chrome/Edge to render each tagged cell cleanly, then tight-crops whitespace with PIL.
"""

from __future__ import annotations

import copy
import json
import subprocess
import tempfile
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "screenshots"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CUSTOM_CSS = """
<style>
  body { background: #ffffff !important; padding: 10px !important; margin: 0 !important; }
  #notebook-container { box-shadow: none !important; padding: 8px 14px !important; width: 1040px !important; max-width: 1040px !important; margin: 0 !important; }
  div.prompt { min-width: 9ex !important; font-weight: 600 !important; }
  div.output_scroll { height: auto !important; max-height: none !important; overflow: visible !important; box-shadow: none !important; }
  div.output_subarea { max-width: 100% !important; }
  pre { white-space: pre-wrap !important; word-break: break-word !important; font-size: 12px !important; }
  table.dataframe { font-size: 11.5px !important; border-collapse: collapse !important; }
  table.dataframe th, table.dataframe td { padding: 4px 7px !important; }
</style>
"""


def find_browser() -> Path:
    for p in BROWSER_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("No Chromium/Edge browser found for headless screenshot rendering.")


def tight_crop(png_path: Path, pad: int = 16) -> tuple[int, int]:
    im = Image.open(png_path).convert("RGB")
    bg = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, bg)
    bbox = diff.getbbox()
    if bbox:
        box = (
            max(0, bbox[0] - pad),
            max(0, bbox[1] - pad),
            min(im.width, bbox[2] + pad),
            min(im.height, bbox[3] + pad),
        )
        im = im.crop(box)
        im.save(png_path)
    return im.size


def render_cell_png(nb_meta: dict, cell, out_png: Path, browser: Path, height: int = 3200) -> tuple[int, int]:
    mini = nbformat.v4.new_notebook()
    mini.metadata = copy.deepcopy(nb_meta)
    mini.cells = [copy.deepcopy(cell)]

    exporter = HTMLExporter(template_name="classic")
    html_body, _ = exporter.from_notebook_node(mini)
    html_body = html_body.replace("</head>", f"{CUSTOM_CSS}</head>")

    with tempfile.TemporaryDirectory() as td:
        html_file = Path(td) / "cell.html"
        html_file.write_text(html_body, encoding="utf-8")
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size=1120,{height}",
            f"--screenshot={out_png}",
            html_file.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return tight_crop(out_png)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    browser = find_browser()
    print(f"Using headless browser: {browser}")

    manifest = []
    unified = NB_DIR / "DLC_A2_Operation_Night_Shift.ipynb"
    nb_paths = [unified] if unified.exists() else sorted(NB_DIR.glob("0*.ipynb"))
    for nb_path in nb_paths:
        nb = nbformat.read(nb_path, as_version=4)
        for cell in nb.cells:
            tags = cell.get("metadata", {}).get("tags", [])
            for tag in tags:
                if tag.startswith("screenshot_"):
                    short_id = tag.replace("screenshot_", "")
                    out_png = OUT_DIR / f"{short_id}.png"
                    h = 4400 if short_id in ("T4_6", "T2_2", "T4_3", "T5_1") else 3200
                    w, hh = render_cell_png(nb.metadata, cell, out_png, browser, height=h)
                    ec = cell.get("execution_count")
                    print(f"  [{short_id}] {nb_path.name} (In [{ec}]) -> {out_png.name} ({w}x{hh}px)")
                    manifest.append(
                        {
                            "id": short_id,
                            "notebook": nb_path.name,
                            "execution_count": ec,
                            "path": str(out_png.relative_to(ROOT)),
                            "width": w,
                            "height": hh,
                        }
                    )

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Rendered {len(manifest)} cell screenshots -> {OUT_DIR}")


if __name__ == "__main__":
    main()
