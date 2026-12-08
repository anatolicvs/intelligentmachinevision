"""Open an SO-101 recording in a real browser engine and take screenshots at two time points (ours).

Headless Chrome (Chrome for Testing) loads a viewer page, waits until the recording is complete, pauses it, moves
the time cursor to each requested step and saves a screenshot. Then it judges the result by program: the page shows
no error, the screenshots are not flat, and the 3D view changes between the two steps (the arm moved).

Two kinds of pages:
  app    the Rerun web viewer of one version, https://app.rerun.io/version/VERSION/?url=RRD_URL (object window._handle)
  site   our page site/index.html, which embeds @rerun-io/web-viewer (object window._viewer)

  RRPY=$IMV_DATA/rerun_web/venv/bin/python   # has Playwright; the browser is a Chrome for Testing binary
  $RRPY -m integrations.rerun_web.check_browser app http://127.0.0.1:9200/episodes/expert_left_10000.rrd \
      --steps 0 150 --out DIR
  $RRPY -m integrations.rerun_web.check_browser site http://127.0.0.1:9200/?episode=expert_left_10000.rrd --out DIR

Set CHROME to the browser binary (default: the headless shell of the iris screenshot tool).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pathlib
import sys
import time
import urllib.parse

import numpy as np

VERSION = "0.37.1"
CHROME = os.environ.get("CHROME", str(pathlib.Path.home() / ".local/share/iris/chrome"))
# Chrome flags. "lna" lets a public page (app.rerun.io) read from 127.0.0.1 without the permission prompt of
# Local Network Access; a visitor who reads from a public host (Hugging Face) does not need it.
FLAGS = {"none": [], "lna": ["--disable-features=LocalNetworkAccessChecks,BlockInsecurePrivateNetworkRequests,"
                             "PrivateNetworkAccessSendPreflights,PrivateNetworkAccessRespectPreflightResults"]}
TIMELINE = "step"

# One small adapter for the two page kinds: the raw WebHandle of app.rerun.io and the WebViewer class of the npm
# package (rerun_js/web-viewer/index.ts of 0.37.1). Both have the same four operations.
ADAPTER = """
() => {
  const v = window._viewer, h = window._handle;
  if (v) return {kind: "WebViewer", rec: () => v.get_active_recording_id(), range: (r, t) => v.get_time_range(r, t),
                 set: (r, t, x) => v.set_current_time(r, t, x), play: (r, p) => v.set_playing(r, p)};
  if (h && h.get_active_recording_id) return {kind: "WebHandle", rec: () => h.get_active_recording_id(),
                 range: (r, t) => h.get_timeline_time_range(r, t), set: (r, t, x) => h.set_time_for_timeline(r, t, x),
                 play: (r, p) => h.set_playing(r, p)};
  return null;
}
"""
STATE_JS = "(tl) => { const a = (%s)(); if (!a) return null; let r = null; try { r = a.rec(); } catch (e) {}" \
           " if (!r) return {kind: a.kind, rec: null}; let range = null; try { range = a.range(r, tl); } catch (e) {}" \
           " return {kind: a.kind, rec: r, range: range}; }" % ADAPTER
SET_JS = "([tl, x]) => { const a = (%s)(); const r = a.rec(); a.play(r, false); a.set(r, tl, x); return r; }" % ADAPTER


def app_url(rrd_url: str, version: str = VERSION) -> str:
    """The pinned web viewer of rerun.io with one recording (docs/content/howto/integrations/embed-web.md:25)."""
    return f"https://app.rerun.io/version/{version}/?url={urllib.parse.quote(rrd_url, safe='')}"


def rerun_io_url(rrd_url: str, version: str | None = VERSION) -> str:
    """The viewer page of rerun.io. With no version it loads the newest viewer (0.45.0 on 2026-12-08)."""
    base = "https://rerun.io/viewer" + (f"/version/{version}" if version else "")
    return f"{base}?url={urllib.parse.quote(rrd_url, safe='')}"


def hf_resolve_url(repo: str, path: str, revision: str = "main") -> str:
    """The download address of a file in a Hugging Face dataset repository."""
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"


def pixels(png: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.int16)


def flat(img: np.ndarray, max_share: float = 0.97) -> bool:
    """True if one color covers nearly the whole picture (an empty or black canvas)."""
    q = (img // 16).reshape(-1, 3)
    _, counts = np.unique(q, axis=0, return_counts=True)
    return bool(counts.max() / len(q) > max_share)


def region_change(a: np.ndarray, b: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """Mean absolute difference (0 to 255) in a box (x0, y0, x1, y1) given as fractions of the picture."""
    h, w = a.shape[:2]
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    return float(np.abs(a[y0:y1, x0:x1] - b[y0:y1, x0:x1]).mean())


def run(page_url: str, steps: list[int], out: pathlib.Path, flags: str, timeout: float, last: int,
        tag: str) -> dict:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    report = {"url": page_url, "flags": FLAGS[flags], "steps": steps, "responses": [], "console_errors": [],
              "shots": []}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=CHROME, args=FLAGS[flags])
        report["browser"] = browser.version
        page = browser.new_page(viewport={"width": 1600, "height": 1000})

        def on_response(resp) -> None:
            if any(resp.url.split("?")[0].endswith(s) for s in (".rrd", ".wasm", "re_viewer.js", "index.js")):
                report["responses"].append({"url": resp.url[:160], "status": resp.status,
                                            "encoding": resp.headers.get("content-encoding", ""),
                                            "length": resp.headers.get("content-length", "")})
        page.on("response", on_response)
        page.on("console", lambda m: report["console_errors"].append(m.text[:300]) if m.type == "error" else None)
        page.on("pageerror", lambda e: report["console_errors"].append(f"pageerror: {e}"[:300]))

        t0 = time.time()
        page.goto(page_url, wait_until="domcontentloaded", timeout=timeout * 1000)
        state, loaded = None, None
        while time.time() - t0 < timeout:
            state = page.evaluate(STATE_JS, TIMELINE)
            if state and state.get("range") and state["range"].get("max", -1) >= last:
                loaded = time.time() - t0
                break
            page.mouse.move(700 + (int(time.time()) % 2), 14)     # a paused viewer repaints after an input event
            time.sleep(0.25)
        report["state"] = state
        report["load_seconds"] = round(loaded, 2) if loaded is not None else None
        if loaded is None:
            page.screenshot(path=str(out / f"{tag}_timeout.png"))
            browser.close()
            report["verdict"] = "timeout: the recording did not load"
            return report
        imgs = []
        for k in steps:
            page.evaluate(SET_JS, [TIMELINE, k])
            for i in range(6):                                      # let the viewer draw the new time
                page.mouse.move(700 + i % 3, 14)                    # the empty top bar: no hover label
                time.sleep(0.4)
            path = out / f"{tag}_step{k:03d}.png"
            png = page.screenshot(path=str(path))
            imgs.append(pixels(png))
            report["shots"].append({"step": k, "png": path.name, "flat": flat(imgs[-1])})
        browser.close()
    # The 3D view fills the upper left of the layout (write_rrd.blueprint): columns 3:2, rows 3:1.
    report["change_3d"] = round(region_change(imgs[0], imgs[-1], (0.0, 0.05, 0.6, 0.7)), 2)
    report["change_cameras"] = round(region_change(imgs[0], imgs[-1], (0.6, 0.05, 1.0, 0.4)), 2)
    ok = (not any(s["flat"] for s in report["shots"]) and report["change_3d"] > 1.0
          and not any("panic" in e.lower() for e in report["console_errors"]))
    report["verdict"] = "ok" if ok else "check the screenshots"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=("app", "rerun-io", "site"))
    parser.add_argument("target", help="app/rerun-io: the .rrd URL. site: the page URL")
    parser.add_argument("--version", default=VERSION)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 150])
    parser.add_argument("--last", type=int, default=300, help="the last step of the recording")
    parser.add_argument("--flags", choices=sorted(FLAGS), default="lna")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    version = None if args.version == "latest" else args.version      # "latest": rerun.io/viewer without a version
    url = {"app": lambda t: app_url(t, args.version), "rerun-io": lambda t: rerun_io_url(t, version),
           "site": lambda t: t}[args.kind](args.target)
    tag = args.tag or f"{args.kind}_{pathlib.PurePosixPath(urllib.parse.urlparse(args.target).path).stem or 'site'}"
    report = run(url, args.steps, args.out, args.flags, args.timeout, args.last, tag)
    (args.out / f"{tag}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report.get(k) for k in ("url", "browser", "load_seconds", "change_3d", "change_cameras",
                                                  "verdict")}, indent=1))
    return 0 if report["verdict"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
