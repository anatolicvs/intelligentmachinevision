"""Headless-browser check of the live page (ours): type an instruction, see the stream, see the cube move.

Runs in the Rerun environment of this lesson ($IMV_DATA/rerun_web/venv: Playwright and a Chrome for Testing
binary, see check_browser.py), against a running backend.py:

  $RRPY -m integrations.rerun_web.live.check_live_browser --url http://127.0.0.1:9300/ \
      --instruction "lift the cube and hold it on the right" --goal right --out DIR

Steps: open the page, wait for the viewer, type the instruction, choose the goal, press the button. During the
episode it takes a screenshot every few seconds and reads the page state (window._live: the session and its
summary; window._viewer: the active recording). Verdict "ok" needs all of:
  - the viewer shows the session's recording (get_active_recording_id() == recording_id) while the episode runs;
  - the 3D view changes between the first and the last screenshot of the episode (the arm and the cube move);
  - the page shows the outcome (a result row) when the episode ends;
  - no "panic" in the browser console.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

from integrations.rerun_web.check_browser import CHROME, flat, pixels, region_change


def run(url: str, instruction: str, goal: str, seed: int | None, out: pathlib.Path, tag: str,
        timeout: float, transport: str = "http") -> dict:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    url = url + ("&" if "?" in url else "?") + f"transport={transport}"
    report = {"url": url, "transport": transport, "instruction": instruction, "goal": goal, "console_errors": [], "shots": [],
              "active_matches": 0, "samples": 0}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=CHROME)
        report["browser"] = browser.version
        page = browser.new_page(viewport={"width": 1600, "height": 1000})
        page.on("console", lambda m: report["console_errors"].append(m.text[:300]) if m.type == "error" else None)
        page.on("pageerror", lambda e: report["console_errors"].append(f"pageerror: {e}"[:300]))
        t0 = time.time()
        page.goto(url, wait_until="domcontentloaded", timeout=timeout * 1000)
        page.wait_for_function("() => document.getElementById('status').textContent.startsWith('Ready')",
                               timeout=timeout * 1000)
        report["viewer_ready_s"] = round(time.time() - t0, 2)
        page.fill("#instruction", instruction)
        page.select_option("#goal", goal)
        if seed is not None:
            page.fill("#seed", str(seed))
        t1 = time.time()
        page.click("#run")
        page.wait_for_function("() => window._live.session !== null", timeout=30_000)
        session = page.evaluate("() => window._live.session")
        report["session"] = session
        imgs = []
        while time.time() - t1 < timeout:
            st = page.evaluate("() => ({summary: window._live.summary, active: window._viewer.get_active_recording_id()})")
            s = st["summary"] or {}
            if s.get("status") == "running":
                report["samples"] += 1
                report["active_matches"] += int(st["active"] == session["recording_id"])
                if report.get("first_running_s") is None:
                    report["first_running_s"] = round(time.time() - t1, 2)
                path = out / f"{tag}_step{int(s.get('step', 0)):03d}.png"
                png = page.screenshot(path=str(path))
                imgs.append(pixels(png))
                report["shots"].append({"step": s.get("step"), "png": path.name, "flat": flat(imgs[-1])})
            if s.get("status") in ("done", "error", "timeout"):
                break
            page.mouse.move(700 + int(time.time()) % 3, 14)
            time.sleep(1.5)
        report["episode_wall_s"] = round(time.time() - t1, 2)
        time.sleep(2.0)
        final = page.evaluate("() => ({summary: window._live.summary, active: window._viewer.get_active_recording_id(),"
                              " result: document.getElementById('result').innerText, bytes: window._live.bytes,"
                              " opened: window._live.opened})")
        path = out / f"{tag}_final.png"
        png = page.screenshot(path=str(path))
        imgs.append(pixels(png))
        report["shots"].append({"step": "final", "png": path.name, "flat": flat(imgs[-1])})
        browser.close()
    s = final["summary"] or {}
    report["status"] = s.get("status")
    report["verdict_episode"] = s.get("verdict")
    report["outcome"] = s.get("outcome")
    report["result_text"] = final["result"]
    report["final_active_matches"] = final["active"] == session["recording_id"]
    report["stream_bytes"] = final["bytes"]
    report["opened"] = final["opened"]
    # The 3D view is the upper left of the viewer, right of the 340 px side bar (write_rrd.blueprint layout).
    report["change_3d"] = round(region_change(imgs[0], imgs[-1], (0.25, 0.05, 0.7, 0.7)), 2) if len(imgs) > 1 else 0.0
    report["change_cameras"] = round(region_change(imgs[0], imgs[-1], (0.7, 0.05, 1.0, 0.4)), 2) if len(imgs) > 1 else 0.0
    ok = (report["status"] == "done" and report["active_matches"] > 0 and report["change_3d"] > 1.0
          and "Result" in (report["result_text"] or "") and not any(s["flat"] for s in report["shots"])
          and not any("panic" in e.lower() for e in report["console_errors"]))
    report["verdict"] = "ok" if ok else "check the screenshots"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:9300/")
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--goal", choices=("left", "right", ""), default="left")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--tag", default="live")
    parser.add_argument("--transport", choices=("http", "grpc"), default="http")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    report = run(args.url, args.instruction, args.goal, args.seed, args.out, args.tag, args.timeout, args.transport)
    (args.out / f"{args.tag}.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report.get(k) for k in ("instruction", "goal", "transport", "stream_bytes", "browser", "viewer_ready_s", "first_running_s",
                                                  "episode_wall_s", "samples", "active_matches", "change_3d",
                                                  "change_cameras", "status", "verdict_episode", "outcome",
                                                  "verdict")}, indent=1))
    return 0 if report["verdict"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
