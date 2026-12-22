"""Drive the Pelorus page in headless Chrome and check that odometry runs in the tab.

    python integrations/pelorus/web_proof.py URL OUT_DIR --demo "sbb1"
    python integrations/pelorus/web_proof.py URL OUT_DIR --bag FILE.mcap --config integrations/pelorus/configs/sim_loop.rl

It clicks Run (or loads the bag), waits for the "done" message of the page's worker, and writes
OUT_DIR/NAME.png and OUT_DIR/NAME.json (scan count, last pose, console errors). It needs playwright and a Chrome;
set CHROME to the browser binary if playwright has none of its own.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

# The page hands each worker message to its own handler. This wrapper keeps a copy of the numbers for the check.
SPY = """
window.__m = {scans: 0, last: null, path: [], done: null, errors: [], started: null};
const W = window.Worker;
window.Worker = class extends W {
  constructor(...a) {
    super(...a);
    this.addEventListener('message', (e) => {
      const d = e.data, m = window.__m;
      if (d.type === 'started') m.started = {backend: d.backend, vendor: d.vendor, fallback: d.fallback};
      if (d.type === 'scan') { m.scans++; m.last = Array.from(d.values); m.path.push(Array.from(d.values.slice(0, 8))); }
      if (d.type === 'done') m.done = {clouds: d.clouds, seconds: d.seconds};
      if (d.type === 'error') m.errors.push(d.message);
    });
  }
};
"""


def main() -> None:
    from playwright.sync_api import sync_playwright

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--demo")
    ap.add_argument("--bag")
    ap.add_argument("--config")
    ap.add_argument("--name")
    ap.add_argument("--timeout", type=float, default=300.0, help="s to wait for the end of the replay")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or (args.demo or pathlib.Path(args.bag).stem).replace(" ", "_").lower()
    console = []
    with sync_playwright() as pw:
        chrome = pw.chromium.launch(headless=True, executable_path=os.environ.get("CHROME"),
                                    args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"])
        page = chrome.new_page(viewport={"width": 1440, "height": 810})
        page.add_init_script(SPY)
        page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: console.append(str(e)))
        page.goto(args.url)
        page.wait_for_selector("#demos button")
        if args.demo:
            page.get_by_role("button", name=f"Run the {args.demo} demo").click()
        else:
            page.wait_for_function("document.querySelector('#preset').options.length > 0")
            page.set_input_files("#bag-file", args.bag)
            page.wait_for_selector("#own-options:not([hidden])")
            page.fill("#config", pathlib.Path(args.config).read_text() if args.config else "")
            page.click("#run-own")
        t0 = time.time()
        while time.time() - t0 < args.timeout:
            m = page.evaluate("({d: window.__m.done, e: window.__m.errors})")
            if m["d"] or m["e"]:
                break
            page.wait_for_timeout(500)
        page.wait_for_timeout(1000)
        page.screenshot(path=str(out / f"{name}.png"))
        m = page.evaluate("window.__m")
        chrome.close()
    m["console_errors"] = console
    (out / f"{name}.json").write_text(json.dumps(m))
    print(name, json.dumps({k: m[k] for k in ("started", "scans", "done", "errors", "console_errors")}))
    raise SystemExit(0 if m["done"] and m["scans"] > 0 and not m["errors"] else 1)


if __name__ == "__main__":
    main()
