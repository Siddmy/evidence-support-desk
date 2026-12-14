"""Render the Mermaid diagrams in docs/ARCHITECTURE.md to SVG and PNG with a local Chromium (no Docker, no network).

    npm pack mermaid && tar xzf mermaid-*.tgz package/dist/mermaid.min.js   # the bundle is not committed (MIT licence)
    MERMAID_JS=package/dist/mermaid.min.js python scripts/render_mermaid.py

CHROMIUM_EXECUTABLE can point at an installed Chromium (otherwise Playwright's own download is used).
The page is built in memory and the bundle is injected from the local file; nothing is fetched.
Output: docs/figures/<name>.svg and .png for each name in NAMES, in the order the diagrams appear.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "ARCHITECTURE.md"
NAMES = ["architecture_local_mermaid", "architecture_production_mermaid"]
PAGE = "<html><body style='margin:0;background:#ffffff'><div id='out' style='display:inline-block;padding:16px'></div></body></html>"


def main() -> int:
    bundle = os.environ.get("MERMAID_JS")
    if not bundle or not Path(bundle).exists():
        print("set MERMAID_JS to the path of mermaid.min.js (see the module docstring)")
        return 2
    blocks = re.findall(r"```mermaid\n(.*?)```", SOURCE.read_text(), flags=re.S)
    if len(blocks) != len(NAMES):
        print(f"expected {len(NAMES)} mermaid blocks in {SOURCE.relative_to(ROOT)}, found {len(blocks)}")
        return 1
    out = ROOT / "docs" / "figures"
    with sync_playwright() as p:
        exe = os.environ.get("CHROMIUM_EXECUTABLE")
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": 2600, "height": 1400}, device_scale_factor=2)
        external: list[str] = []
        page.on("request", lambda r: external.append(r.url) if r.url.startswith("http") else None)
        for name, code in zip(NAMES, blocks, strict=True):
            page.set_content(PAGE)
            page.add_script_tag(path=bundle)
            svg = page.evaluate(
                """async (code) => {
                    mermaid.initialize({startOnLoad: false, securityLevel: 'strict', theme: 'neutral',
                                        fontFamily: 'Arial, Helvetica, sans-serif'});
                    const {svg} = await mermaid.render('diagram', code);
                    document.getElementById('out').innerHTML = svg;  // our own diagram source, rendered by Mermaid in strict mode
                    const el = document.querySelector('#out svg');
                    const box = el.viewBox.baseVal;  // draw at natural size instead of shrinking to the container
                    el.style.maxWidth = 'none';
                    el.setAttribute('width', box.width);
                    el.setAttribute('height', box.height);
                    return svg;
                }""",
                code,
            )
            (out / f"{name}.svg").write_text(svg)
            page.locator("#out").screenshot(path=out / f"{name}.png")
            print(f"wrote docs/figures/{name}.svg and .png")
        browser.close()
    if external:
        print("unexpected network requests:", external)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
