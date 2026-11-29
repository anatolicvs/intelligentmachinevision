"""Draw one Rerun recording in the Rerun web Viewer with a headless browser and save a screenshot (ours).

Plain words: a recording file can be valid and still show the wrong thing. This script starts
`rerun --serve-web`, opens the page in headless Chrome, waits, and saves the browser window.
It also opens the error list of the first view and saves a second picture. Look at both.

Usage (from the repository root):
  PYW=/data/dust/group/it/crystalsfirst/aytac/web_viewer_check/venv/bin/python     # venv with Playwright
  REC=/data/dust/group/it/crystalsfirst/aytac/rp1/recordings
  $PYW integrations/rp1/check_recording_view.py $REC/rp1_24dof_walk.rrd \
      --shot integrations/rp1/figures/rp1_rerun_viewer.png --flags egl

Needs: playwright (Python), the Chrome of the iris skill, and the `rerun` program of the RP1 venv.
Flags: `egl` on a node with a GPU, `software` on a node without one.
The same method, with more checks, is in perception/object_map/check_web_viewer.py.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import signal
import socket
import subprocess
import time
import urllib.parse

GROUP_ROOT = pathlib.Path(os.environ.get("RP1_ROOT", "/data/dust/group/it/crystalsfirst/aytac/rp1"))
RERUN = GROUP_ROOT / "venv" / "bin" / "rerun"
CHROME = pathlib.Path.home() / ".local/share/iris/chrome"
FLAG_SETS = {
    "software": ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"],
    "egl": ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist"],
}
PROBE_JS = """() => {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return null;
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  return info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : 'webgl2';
}"""


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def port_open(port: int) -> bool:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recording", type=pathlib.Path)
    parser.add_argument("--shot", type=pathlib.Path, required=True, help="PNG of the browser window")
    parser.add_argument("--flags", choices=sorted(FLAG_SETS), default="egl")
    parser.add_argument("--wait", type=int, default=30, help="seconds to wait for the data")
    parser.add_argument("--chrome", type=pathlib.Path, default=CHROME)
    args = parser.parse_args()
    from playwright.sync_api import sync_playwright

    web, data = free_port(), free_port()
    server = subprocess.Popen(
        [str(RERUN), "--serve-web", "--bind", "127.0.0.1", "--web-viewer-port", str(web), "--port", str(data),
         str(args.recording.resolve())],
        env={**os.environ, "CI": "1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    try:
        deadline = time.time() + 60
        while not (port_open(web) and port_open(data)):
            if server.poll() is not None or time.time() > deadline:
                raise SystemExit("[rp1_view] the rerun server did not start")
            time.sleep(0.3)
        source = urllib.parse.quote(f"rerun+http://localhost:{data}/proxy", safe="")
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True, executable_path=str(args.chrome),
                                                 args=FLAG_SETS[args.flags])
            page = browser.new_context(viewport={"width": 1600, "height": 900}, device_scale_factor=1,
                                       color_scheme="dark").new_page()
            errors: list[str] = []
            page.on("pageerror", lambda error: errors.append(str(error)[:200]))
            page.goto(f"http://127.0.0.1:{web}?url={source}", wait_until="domcontentloaded", timeout=60_000)
            renderer = page.evaluate(PROBE_JS)
            print(f"[rp1_view] browser {browser.version}, WebGL2 renderer: {renderer}")
            for second in range(args.wait):
                page.wait_for_timeout(1000)
                box = page.locator("canvas").first.bounding_box()
                if box:                                      # a small mouse move makes the Viewer paint a frame
                    page.mouse.move(box["x"] + box["width"] * 0.25 + second % 5, box["y"] + 18)
            args.shot.parent.mkdir(parents=True, exist_ok=True)
            page.screenshot(path=str(args.shot))
            # The first view shows a red mark left of its "?" button if an entity has an error.
            # A click there opens the list. Without a mark the click does nothing.
            page.mouse.click(866, 50)
            page.wait_for_timeout(1500)
            second_shot = args.shot.with_name(args.shot.stem + "_errors.png")
            page.screenshot(path=str(second_shot))
            browser.close()
        print(f"[rp1_view] wrote {args.shot} and {second_shot}; page errors: {errors[:3] or 'none'}")
        raise SystemExit(0 if renderer and not errors else 1)
    finally:
        try:
            os.killpg(server.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


if __name__ == "__main__":
    main()
