"""Check that a real browser engine draws a recording in the Rerun web Viewer.

The script starts one of the two servers of README section 9, opens the page in a headless
browser, waits for the data, moves the time cursor to one frame and saves a screenshot. Then it judges
the result by program: the page is no error screen, the canvas is not one flat color, the Viewer reports
the recording and the frame, and the 3D view looks like the screenshot of the native Viewer.

Two ways (README section 9):
    way-a   shared/serve_recordings.py: one port. The page embeds the npm package @rerun-io/web-viewer.
    way-b   rerun --serve-web: a web port and a data port (gRPC). The page is the page of the rerun program.

The browser needs Playwright. The Rerun venv has no Playwright. Use the venv of the check:
    PYW=$IMV_DATA/web_viewer_check/venv/bin/python
    $PYW -m perception.object_map.check_web_viewer probe --flags egl
    $PYW -m perception.object_map.check_web_viewer way-a RECORDING.rrd --frame 88 --shot OUT.png
    $PYW -m perception.object_map.check_web_viewer way-b RECORDING.rrd --flags software --report OUT.json
    $PYW -m perception.object_map.check_web_viewer way-b RECORDING.rrd --attach --web-port 19190 --data-port 19877
    xvfb-run -a $PYW -m perception.object_map.check_web_viewer way-a RECORDING.rrd --browser firefox

`--attach` starts no server: the page comes through ports that an SSH tunnel forwards.
The functions above the line "browser part" are pure. tests/test_check_web_viewer.py covers them.
Sources: third_party/rerun/rerun_js/web-viewer/index.ts (getState, setTime, takeScreenshot),
third_party/rerun/crates/store/re_protos/proto/rerun/v1alpha1/viewer_control.proto (the messages),
third_party/rerun/crates/top/re_web_viewer_server/web_viewer/index.html:637 (`window._handle`).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
IMV_DATA = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # the folder for large data
RERUN_VENV = IMV_DATA / "rerun_env" / "venv"
CHECK_ENV = IMV_DATA / "web_viewer_check"  # venv with Playwright, and Firefox
CHROME = Path.home() / ".local/share/iris/chrome"  # chrome-headless-shell of the iris screenshot tool
NATIVE_MAP = Path(__file__).parent / "figures" / "06_map_frame088.png"  # the native Viewer, view "Map", frame 88
NATIVE_WINDOW = Path(__file__).parent / "figures" / "05_viewer_frame088.png"  # the native Viewer, whole window
FRAME = "frame"  # the name of the frame timeline (rerun_log.FRAME); no import: this module needs no rerun

# Chrome flags for a machine with no display. Measured on a GPU node (V100) with Chrome 155.
CHROME_FLAG_SETS = {
    "none": [],
    "software": ["--enable-unsafe-swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"],
    "egl": ["--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist"],
    "vulkan": ["--use-gl=angle", "--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist"],
}
# Firefox needs an X display for WebGL, also in headless mode: start the check with `xvfb-run -a` (measured).
# This preference makes Firefox give the real renderer string to the page. It changes no rendering.
FIREFOX_PREFS = {"webgl.sanitize-unmasked-renderer": False}

# Class and state colors of the lab (rerun_log.py:33-36).
MAP_COLORS = {"box blue": (51, 140, 237), "ball orange": (231, 102, 36), "can aqua": (0, 168, 136),
              "confirmed green": (10, 172, 35)}
FAILURE_TEXTS = ("webgl2 not available", "Your browser is too old", "Rerun has crashed",
                 "An error occurred during loading", "The viewer did not start", "Failed to start")


# ---------------------------------------------------------------------------------------------------
# URLs and ports (pure)

def way_a_url(port: int, recording: str = "", host: str = "127.0.0.1") -> str:
    """The page of shared/serve_recordings.py. `recording` is the path below the served root."""
    query = "?rrd=" + urllib.parse.quote(recording, safe="") if recording else ""
    return f"http://{host}:{port}/{query}"


def way_b_url(web_port: int, data_port: int, host: str = "127.0.0.1", data_host: str = "localhost") -> str:
    """The URL that `rerun --serve-web` prints. The query parameter `url` tells the Viewer where the data is."""
    data = urllib.parse.quote(f"rerun+http://{data_host}:{data_port}/proxy", safe="")
    return f"http://{host}:{web_port}?url={data}"


def is_loopback_url(url: str) -> bool:
    """True if the URL needs no network: this host, or a URL with data in itself."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme in ("data", "blob", "about"):
        return True
    return parts.hostname in ("127.0.0.1", "localhost", "::1")


def listening_ports(ss_output: str) -> dict[int, set[str]]:
    """Parses `ss -ltn`. Returns port -> the set of local addresses that listen on it."""
    ports: dict[int, set[str]] = {}
    for line in ss_output.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[0] != "LISTEN":
            continue
        address, _, port = fields[3].rpartition(":")
        if port.isdigit():
            ports.setdefault(int(port), set()).add(address)
    return ports


# ---------------------------------------------------------------------------------------------------
# Protobuf, the small part that the Viewer control needs (pure)
# Way B gives the page a raw handle: `window._handle.viewer_control(bytes)`. The bytes are protobuf.

def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1  # a negative int64 takes ten bytes
    out = bytearray()
    while True:
        low, value = value & 0x7F, value >> 7
        out.append(low | (0x80 if value else 0))
        if not value:
            return bytes(out)


def _field(number: int, payload: bytes | int) -> bytes:
    """One field: a varint for an int, a length-delimited field for bytes."""
    if isinstance(payload, int):
        return _varint(number << 3) + _varint(payload)
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def decode_message(data: bytes) -> dict[int, list]:
    """Field number -> the list of raw values (int for varint and fixed, bytes for length-delimited)."""
    fields: dict[int, list] = {}
    pos = 0

    def varint() -> int:
        nonlocal pos
        shift = result = 0
        while True:
            byte = data[pos]
            pos += 1
            result |= (byte & 0x7F) << shift
            if not byte & 0x80:
                return result
            shift += 7

    while pos < len(data):
        key = varint()
        number, wire = key >> 3, key & 7
        if wire == 0:
            value: int | bytes = varint()
        elif wire == 2:
            size = varint()
            value = data[pos:pos + size]
            pos += size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = int.from_bytes(data[pos:pos + size], "little")
            pos += size
        else:
            raise ValueError(f"wire type {wire} at byte {pos}")
        fields.setdefault(number, []).append(value)
    return fields


def _int64(value: int) -> int:
    return value - (1 << 64) if value >= 1 << 63 else value


def _text(fields: dict[int, list], number: int) -> str:
    return fields[number][0].decode() if number in fields else ""


def encode_get_state() -> bytes:
    """ViewerControlRequest{get_state = 3}."""
    return _field(3, b"")


def encode_set_time(timeline: str, sequence: int, paused: bool = True) -> bytes:
    """ViewerControlRequest{set_time_cursor = 6}: timeline = 2, time = 3, play_state = 5 (1 is paused)."""
    request = _field(2, _field(1, timeline.encode())) + _field(3, _field(1, sequence))
    if paused:
        request += _field(5, 1)
    return _field(6, request)


def encode_screenshot(view_id: str = "") -> bytes:
    """ViewerControlRequest{save_screenshot = 5}. With no file path the answer holds the PNG."""
    return _field(5, _field(1, view_id.encode()) if view_id else b"")


def parse_screenshot(response: bytes) -> bytes:
    """ViewerControlResponse{save_screenshot = 5{png = 1}} -> the PNG bytes."""
    return decode_message(decode_message(response)[5][0])[1][0]


def parse_state(response: bytes) -> dict:
    """ViewerControlResponse{get_state = 3} -> the state in the form of `normalize_js_state`."""
    state = decode_message(decode_message(response)[3][0])
    recordings = []
    for raw in state.get(3, []):
        rec = decode_message(raw)
        timelines = {}
        for raw_timeline in rec.get(2, []):
            timeline = decode_message(raw_timeline)
            name = _text(decode_message(timeline[1][0]), 1) if 1 in timeline else ""
            span = decode_message(timeline[3][0]) if 3 in timeline else {}
            timelines[name] = [_int64(span.get(1, [0])[0]), _int64(span.get(2, [0])[0])] if span else None
        cursor = decode_message(rec[3][0]) if 3 in rec else {}
        cursor_time = decode_message(cursor[3][0]) if 3 in cursor else None
        recordings.append({
            "store_id": _text(rec, 1),
            "timelines": timelines,
            "cursor_timeline": _text(decode_message(cursor[1][0]), 1) if 1 in cursor else "",
            # proto3 leaves out a zero: a time message with no field is time 0
            "cursor_time": None if cursor_time is None else _int64(cursor_time.get(1, [0])[0]),
            "play_state": {0: "unspecified", 1: "paused", 2: "playing", 3: "following"}.get(rec.get(5, [0])[0], "?"),
        })
    views = []
    for raw in state.get(5, []):
        view = decode_message(raw)
        reports = [decode_message(r) for r in view.get(6, [])]
        views.append({"view_id": _text(view, 1), "class": _text(view, 2), "name": _text(view, 3),
                      "visible": bool(view.get(5, [0])[0]),
                      "reports": [f"{_text(r, 1)}: {_text(r, 2)}" for r in reports]})
    return {"viewer_version": _text(state, 6), "active_store_id": _text(state, 2), "recordings": recordings,
            "views": views, "loading": [_text(decode_message(raw), 1) for raw in state.get(7, [])]}


def normalize_js_state(state: dict) -> dict:
    """The answer of `WebViewer.getState()` (way A) -> the same form as `parse_state`."""
    recordings = []
    for rec in state.get("recordings", []):
        timelines = {}
        for timeline in rec.get("timelines", []):
            span = timeline.get("timeRange")
            timelines[timeline.get("name", "")] = [int(span["start"]), int(span["end"])] if span else None
        cursor = rec.get("currentTime") or {}
        time_value = cursor.get("time")
        recordings.append({"store_id": rec.get("storeId", ""), "timelines": timelines,
                           "cursor_timeline": cursor.get("timeline", ""),
                           "cursor_time": None if time_value is None else int(time_value),
                           "play_state": rec.get("playState", "?")})
    views = [{"view_id": v.get("viewId", ""), "class": v.get("class", ""), "name": v.get("name", ""),
              "visible": bool(v.get("visible")),
              "reports": [f"{r.get('severity')}: {r.get('summary')}" for r in v.get("reports", [])]}
             for v in state.get("views", [])]
    return {"viewer_version": state.get("viewerVersion", ""), "active_store_id": state.get("activeStoreId", ""),
            "recordings": recordings, "views": views, "loading": [s.get("name", "") for s in state.get("loading", [])]}


def active_recording(state: dict) -> dict | None:
    """The recording that the Viewer shows, or None."""
    for rec in state.get("recordings", []):
        if rec["store_id"] == state.get("active_store_id"):
            return rec
    return None


def has_data(state: dict, timeline: str, last: int) -> bool:
    """True if the active recording is complete: no source loads, and `timeline` reaches `last`."""
    rec = active_recording(state)
    if rec is None or state.get("loading"):
        return False
    span = rec["timelines"].get(timeline)
    return span is not None and span[1] >= last


# ---------------------------------------------------------------------------------------------------
# Pictures (pure)

def image_stats(pixels: np.ndarray) -> dict:
    """Numbers that tell a drawn picture from an empty one. `pixels`: height x width x 3, uint8."""
    rgb = pixels[..., :3].astype(np.uint32)
    packed = (rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]).ravel()
    _, counts = np.unique(packed, return_counts=True)
    return {"width": int(pixels.shape[1]), "height": int(pixels.shape[0]), "distinct_colors": int(len(counts)),
            "top_color_share": round(float(counts.max() / packed.size), 4)}


def is_flat(stats: dict, min_colors: int = 64, max_share: float = 0.97) -> bool:
    """A flat picture has few colors, or one color fills it."""
    return stats["distinct_colors"] < min_colors or stats["top_color_share"] > max_share


def color_share(pixels: np.ndarray, color: tuple[int, int, int], tolerance: int = 45) -> float:
    """The share of the pixels that are near `color` (largest channel difference)."""
    difference = np.abs(pixels[..., :3].astype(np.int32) - np.asarray(color, dtype=np.int32)).max(axis=-1)
    return float((difference <= tolerance).mean())


def _gray_grid(pixels: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Mean gray value of each cell of a rows x columns grid."""
    gray = pixels[..., :3].astype(np.float64).mean(axis=-1)
    rows = np.array_split(np.arange(gray.shape[0]), grid[0])
    cols = np.array_split(np.arange(gray.shape[1]), grid[1])
    return np.array([[gray[np.ix_(r, c)].mean() for c in cols] for r in rows])


def view_similarity(a: np.ndarray, b: np.ndarray, grid: tuple[int, int] = (36, 56)) -> float:
    """Pearson correlation of two pictures on a coarse gray grid. 1.0 is the same layout of light and dark."""
    ga, gb = _gray_grid(a, grid).ravel(), _gray_grid(b, grid).ravel()
    if ga.std() == 0 or gb.std() == 0:
        return 0.0
    return float(np.corrcoef(ga, gb)[0, 1])


def compare_with_native(web: np.ndarray, native: np.ndarray, min_similarity: float = 0.6) -> dict:
    """Same objects visible? The layout must correlate, and each lab color of the native picture must show."""
    shares = {name: (round(color_share(native, rgb), 5), round(color_share(web, rgb), 5))
              for name, rgb in MAP_COLORS.items()}
    # a color counts if the native picture has it; then the web picture needs a third of that area or more
    colors_ok = all(w >= n / 3 for n, w in shares.values() if n > 1e-4)
    similarity = round(view_similarity(web, native), 3)
    return {"similarity": similarity, "color_shares_native_web": shares,
            "ok": bool(colors_ok and similarity >= min_similarity)}


def find_failure_text(text: str) -> list[str]:
    """The known error screens that `text` holds."""
    lowered = text.lower()
    return [needle for needle in FAILURE_TEXTS if needle.lower() in lowered]


def judge(report: dict, frame: int) -> list[tuple[str, bool, str]]:
    """The checks of one run: (name, passed, detail)."""
    state = report.get("state") or {}
    rec = active_recording(state) or {}
    views = state.get("views", [])
    problems = [f"{v['name']}: {r}" for v in views for r in v["reports"]]
    failures = find_failure_text(report.get("page_text", "") + " " + " ".join(report.get("console_errors", [])))
    canvas = report.get("canvas_stats") or {"distinct_colors": 0, "top_color_share": 1.0}
    renderer = (report.get("graphics") or {}).get("webgl2")
    compare = report.get("compare") or {}
    return [
        ("the browser gives WebGL2 or WebGPU", bool(renderer or (report.get("graphics") or {}).get("webgpu")),
         str(renderer)),
        ("the page is no error screen", not failures, ", ".join(failures) or "no known error text"),
        ("the canvas is not one flat color", not is_flat(canvas),
         f"{canvas['distinct_colors']} colors, top color {canvas['top_color_share']:.1%}"),
        ("the Viewer holds the recording", bool(rec), rec.get("store_id", "no active recording")),
        (f"the time cursor is at {FRAME} {frame}, paused",
         rec.get("cursor_timeline") == FRAME and rec.get("cursor_time") == frame and rec.get("play_state") == "paused",
         f"{rec.get('cursor_timeline')}={rec.get('cursor_time')}, {rec.get('play_state')}"),
        ("each view reports no problem", bool(views) and not problems, f"{len(views)} views, {len(problems)} reports"),
        ("the 3D view matches the native screenshot", bool(compare.get("ok")),
         f"similarity {compare.get('similarity')}"),
    ]


# ---------------------------------------------------------------------------------------------------
# browser part (not pure: processes, sockets, Playwright)

PROBE_JS = """async () => {
  const out = {userAgent: navigator.userAgent};
  for (const kind of ["webgl2", "webgl"]) {
    const gl = document.createElement("canvas").getContext(kind);
    if (!gl) { out[kind] = null; continue; }
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    out[kind] = ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
  }
  try {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter() : null;
    out.webgpu = adapter ? [adapter.info.vendor, adapter.info.architecture].join(" ") : null;
  } catch (err) { out.webgpu = null; }
  return out;
}"""

# Way A keeps its WebViewer object inside a module. The check adds this one statement to the end of
# `viewer/index.js` on its way to the browser. The statement stores the object when the page starts it.
# No file changes. The page and the Wasm stay as the server sends them.
HOOK_JS = """
;{ const start = WebViewer.prototype.start;
   WebViewer.prototype.start = function (...args) { globalThis.__viewer = this; return start.apply(this, args); }; }
"""
# The Viewer writes about 25,000 debug lines to the console. The page keeps the other lines and counts those.
# It keeps the debug line that names the graphics backend, too.
CONSOLE_JS = """(() => {
  window.__console = []; window.__debug_lines = 0;
  for (const level of ["error", "warn", "info", "log", "debug"]) {
    const original = console[level].bind(console);
    console[level] = (...args) => {
      const text = args.map(String).join(" ").trim().slice(0, 500);
      if (level === "debug") window.__debug_lines += 1;
      if (level !== "debug" || text.includes("adapter backend")) window.__console.push(level + ": " + text);
      original(...args);
    };
  }
})();"""

JS_STATE = """async () => JSON.parse(JSON.stringify(await window.__viewer.getState(),
    (key, value) => typeof value === "bigint" ? Number(value) : value))"""
# A request to the Viewer gets its answer when the Viewer paints the next frame. A paused Viewer paints only
# after an event. Thus the page starts the request, and the check moves the mouse until the answer is there.
# The mouse stays on an empty place of the top bar: no view shows a hover mark. Events from JavaScript
# (`dispatchEvent`) did not make the Viewer paint (measured); events from the browser did.
JS_START = """(job) => {
  const base64 = (bytes) => {
    let text = "";
    for (let i = 0; i < bytes.length; i += 32768) text += String.fromCharCode(...bytes.subarray(i, i + 32768));
    return btoa(text);
  };
  window.__answer = null;
  const promise = job.control ? window._handle.viewer_control(new Uint8Array(job.control))
                              : window.__viewer.takeScreenshot(job.viewId ? {viewId: job.viewId} : {});
  promise.then((bytes) => { window.__answer = {ok: base64(bytes)}; },
               (error) => { window.__answer = {error: String(error && error.message || error)}; });
}"""


_SERVERS: list[subprocess.Popen] = []  # the servers of this process; SIGTERM stops them


def _on_sigterm(*_) -> None:
    for process in _SERVERS:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    os._exit(143)


def listeners(ports: dict[str, int]) -> dict[int, list[str]]:
    """What `ss -ltn` shows for the ports: port -> the addresses that listen."""
    table = listening_ports(subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout)
    return {port: sorted(table[port]) for port in ports.values() if port in table}


def port_is_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def start_server(way: str, recording: Path, ports: dict[str, int]) -> subprocess.Popen:
    """Starts the server of README section 9 on 127.0.0.1 and waits for its ports."""
    busy = [p for p in ports.values() if port_is_open(p)]
    if busy:
        raise SystemExit(f"[check] the ports {busy} are in use. Stop that server, or give other ports.")
    if way == "way-a":
        command = [str(RERUN_VENV / "bin/python"), str(REPO / "shared/serve_recordings.py"), str(recording.parent),
                   "--port", str(ports["web"])]
    else:
        command = [str(RERUN_VENV / "bin/rerun"), "--serve-web", "--bind", "127.0.0.1",
                   "--web-viewer-port", str(ports["web"]), "--port", str(ports["data"]), str(recording)]
    # CI=1 switches the usage data of the rerun program off for this process (re_analytics/src/lib.rs:348).
    # `venv/bin/rerun` is a Python script that starts the real program as a child. Thus the server gets its
    # own process group, and `stop_server` stops the group. The log goes to a file: a pipe stays open
    # as long as the child lives.
    log = tempfile.NamedTemporaryFile("w+", prefix="check_web_viewer_", suffix=".log", delete=False)
    process = subprocess.Popen(command, cwd=REPO, env={**os.environ, "CI": "1", "PYTHONUNBUFFERED": "1"},
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    process.log_path = log.name  # type: ignore[attr-defined]
    _SERVERS.append(process)
    deadline = time.time() + 60
    while not all(port_is_open(p) for p in ports.values()):
        if process.poll() is not None or time.time() > deadline:
            raise SystemExit(f"[check] the server did not start: {stop_server(process, ports)[-800:]}")
        time.sleep(0.3)
    print(f"[check] server: {' '.join(command)}")
    print(f"[check] server listens on: {listeners(ports)}")
    return process


def stop_server(process: subprocess.Popen, ports: dict[str, int]) -> str:
    """Stops the process group of the server. Returns the log of the server."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.time() + 8
        while time.time() < deadline and any(port_is_open(p) for p in ports.values()):
            time.sleep(0.2)
        if not any(port_is_open(p) for p in ports.values()):
            break
    process.wait(timeout=10)
    print(f"[check] server stopped. Listeners left on its ports (ss -ltn): {listeners(ports) or 'none'}")
    output = Path(process.log_path).read_text()  # type: ignore[attr-defined]
    Path(process.log_path).unlink()  # type: ignore[attr-defined]
    return output


def launch(playwright, browser: str, flags: str, executable: str | None):
    if browser == "firefox":
        options = {"headless": True, "firefox_user_prefs": FIREFOX_PREFS}
        if executable:
            options["executable_path"] = executable
        return playwright.firefox.launch(**options)
    return playwright.chromium.launch(headless=True, executable_path=executable or str(CHROME),
                                      args=CHROME_FLAG_SETS[flags])


def probe(args: argparse.Namespace) -> int:
    """Prints what the browser gives to a page: the WebGL renderer string and the WebGPU adapter."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright, tempfile.TemporaryDirectory() as folder:
        browser = launch(playwright, args.browser, args.flags, args.executable)
        page = browser.new_page()
        empty = Path(folder) / "probe.html"  # a file page is a secure context; WebGPU needs one
        empty.write_text("<!doctype html><title>probe</title>")
        page.goto(empty.as_uri())
        result = {"browser": f"{args.browser} {browser.version}", "host": socket.gethostname(),
                  "flags": CHROME_FLAG_SETS.get(args.flags) if args.browser == "chromium" else FIREFOX_PREFS,
                  **page.evaluate(PROBE_JS)}
        browser.close()
    print(json.dumps(result, indent=1))
    return 0 if result.get("webgl2") or result.get("webgpu") else 1


class Viewer:
    """The Viewer of one page: state, time and screenshots, for way A and for way B."""

    def __init__(self, page, way: str):
        self.page, self.way = page, way

    def ready(self) -> bool:
        # way A: `WebViewer.ready` is true after the Wasm started. way B: the page sets `_handle` after the start.
        return bool(self.page.evaluate("() => Boolean((window.__viewer && window.__viewer.ready) || window._handle)"))

    def wake(self) -> None:
        """Moves the mouse a little on the top bar of the Viewer: the Viewer paints a frame."""
        box = self.page.locator("canvas").first.bounding_box()
        if box:
            self._step = getattr(self, "_step", 0) + 1
            self.page.mouse.move(box["x"] + box["width"] * 0.25 + self._step % 5, box["y"] + 18)

    def _answer(self, job: dict, seconds: float = 30.0) -> bytes:
        """Starts one request in the page and waits for its bytes."""
        self.page.evaluate(JS_START, job)
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.wake()
            self.page.wait_for_timeout(150)
            answer = self.page.evaluate("() => window.__answer")
            if answer and "ok" in answer:
                return base64.b64decode(answer["ok"])
            if answer:
                raise RuntimeError(f"the Viewer refused the request: {answer['error']}")
        raise TimeoutError(f"no answer from the Viewer in {seconds:.0f} s")

    def state(self) -> dict:
        if self.way == "way-a":
            return normalize_js_state(self.page.evaluate(JS_STATE))
        return parse_state(self._answer({"control": list(encode_get_state())}))

    def set_time(self, sequence: int) -> None:
        if self.way == "way-a":
            self.page.evaluate("(sequence) => window.__viewer.setTime({timeline: 'frame', sequence, playState: 'paused'})",
                               sequence)
        else:
            self._answer({"control": list(encode_set_time(FRAME, sequence))})

    def screenshot(self, view_id: str = "") -> bytes:
        if self.way == "way-a":
            return self._answer({"viewId": view_id})
        return parse_screenshot(self._answer({"control": list(encode_screenshot(view_id))}))


def _pixels(png: bytes) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def check(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    recording = args.recording.resolve()
    ports = {"web": args.web_port} if args.way == "way-a" else {"web": args.web_port, "data": args.data_port}
    url = way_a_url(args.web_port, recording.name) if args.way == "way-a" else way_b_url(args.web_port, args.data_port)
    report: dict = {"way": args.way, "url": url, "host": socket.gethostname(), "attach": args.attach,
                    "recording": str(recording), "frame": args.frame}
    server = None if args.attach else start_server(args.way, recording, ports)
    console: list[str] = []
    requests: dict[str, int] = {}
    blocked: list[str] = []
    try:
        with sync_playwright() as playwright:
            browser = launch(playwright, args.browser, args.flags, args.executable)
            report["browser"] = f"{args.browser} {browser.version}"
            report["flags"] = CHROME_FLAG_SETS.get(args.flags) if args.browser == "chromium" else FIREFOX_PREFS
            context = browser.new_context(viewport={"width": args.width, "height": args.height},
                                          device_scale_factor=1, color_scheme="dark")
            if not args.allow_network:
                # No request leaves this machine: the page must work with the forwarded ports alone.
                context.route(lambda target: not is_loopback_url(target),
                              lambda route: (blocked.append(route.request.url), route.abort()))
            context.add_init_script(CONSOLE_JS)
            if args.way == "way-a":
                def add_hook(route) -> None:
                    response = route.fetch()
                    route.fulfill(response=response, body=response.text() + HOOK_JS)

                context.route("**/viewer/index.js", add_hook)
            page = context.new_page()
            page.set_default_timeout(30_000)
            page.on("pageerror", lambda error: console.append(f"pageerror: {error}"))
            page.on("requestfailed", lambda request: console.append(f"requestfailed: {request.url} {request.failure}"))

            def count(response) -> None:
                origin = "{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(response.url))
                requests[f"{origin} {response.status}"] = requests.get(f"{origin} {response.status}", 0) + 1
                if response.status >= 400:
                    console.append(f"error: HTTP {response.status} {response.url}")

            page.on("response", count)
            page.goto(url, wait_until="domcontentloaded", timeout=60_000)
            if args.style:
                page.add_style_tag(content=args.style)
            report["graphics"] = page.evaluate(PROBE_JS)
            viewer = Viewer(page, args.way)
            started = time.time()

            def note(text: str) -> None:
                print(f"[check] {time.time() - started:5.1f} s: {text}", file=sys.stderr, flush=True)

            note(f"page loaded, graphics {report['graphics'].get('webgl2')}")
            state: dict = {}
            while time.time() - started < args.timeout:
                page.wait_for_timeout(1000)
                if not viewer.ready():
                    continue
                state = viewer.state()
                if has_data(state, FRAME, args.last_frame):
                    break
            report["seconds_to_data"] = round(time.time() - started, 1)
            note(f"data complete: {has_data(state, FRAME, args.last_frame)}")
            if has_data(state, FRAME, args.last_frame):
                viewer.set_time(args.frame)
                page.wait_for_timeout(int(args.settle * 1000))
                state = viewer.state()
                note(f"time set to {FRAME} {args.frame}")
                view = next((v for v in state["views"] if v["name"] == args.view), None)
                if view is not None and NATIVE_MAP.is_file():
                    from PIL import Image

                    try:
                        web_view = _pixels(viewer.screenshot(view["view_id"]))
                    except (RuntimeError, TimeoutError) as error:
                        report["view_error"] = str(error)
                        note(f"no picture of the view '{args.view}': {error}")
                    else:
                        report["view_stats"] = image_stats(web_view)
                        report["compare"] = compare_with_native(
                            web_view, np.asarray(Image.open(NATIVE_MAP).convert("RGB")))
                        if args.view_shot:
                            Image.fromarray(web_view).save(args.view_shot)
            report["state"] = state
            note("screenshot of the window")
            viewer.wake()
            shot = page.screenshot(type="png", timeout=30_000)  # what a person sees in the browser window
            if args.shot:
                args.shot.parent.mkdir(parents=True, exist_ok=True)
                args.shot.write_bytes(shot)
            box = page.locator("canvas").first.bounding_box() if page.locator("canvas").count() else None
            if box:
                x, y, w, h = (int(box[k]) for k in ("x", "y", "width", "height"))
                report["canvas_box"] = [x, y, w, h]
                report["canvas_stats"] = image_stats(_pixels(shot)[y:y + h, x:x + w])
                if args.way == "way-b" and NATIVE_WINDOW.is_file() and args.frame == 88:
                    from PIL import Image

                    native = np.asarray(Image.open(NATIVE_WINDOW).convert("RGB"))
                    if native.shape == _pixels(shot).shape:  # the same window size: the same layout
                        report["window_similarity"] = round(view_similarity(_pixels(shot), native, (54, 96)), 3)
            report["page_text"] = page.inner_text("body")[:2000]
            report["debug_lines"], page_console = page.evaluate("() => [window.__debug_lines, window.__console]")
            console += page_console
            browser.close()
    finally:
        if server is not None:
            report["server_log"] = stop_server(server, ports)[-1500:]
    report["console_errors"] = [line for line in console if line.startswith(("error", "pageerror", "requestfailed"))]
    report["console_warnings"] = [line for line in console if line.startswith("warn")]
    report["responses"] = requests
    report["blocked_requests"] = sorted(set(blocked))
    checks = judge(report, args.frame)
    report["checks"] = [{"check": name, "ok": ok, "detail": detail} for name, ok, detail in checks]
    if args.report:
        args.report.write_text(json.dumps({**report, "console": console}, indent=1))
    print(f"[check] {args.way} on {report['host']}: {report.get('browser')}, flags {report.get('flags')}")
    print(f"[check] url {url}")
    print(f"[check] graphics {report.get('graphics')}")
    print(f"[check] responses {requests}; blocked {report['blocked_requests']}")
    print(f"[check] console: {len(console)} lines and {report.get('debug_lines')} debug lines, "
          f"{len(report['console_errors'])} errors, {len(report['console_warnings'])} warnings")
    for line in (report["console_errors"] + report["console_warnings"])[:12]:
        print(f"[check]   {line[:260]}")
    print(f"[check] canvas box {report.get('canvas_box')} in a window of {args.width} x {args.height}; "
          f"similarity of the window to the native window: {report.get('window_similarity')}")
    print(f"[check] view '{args.view}': {report.get('view_stats')}, compare {report.get('compare')}")
    for name, ok, detail in checks:
        print(f"[check] {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return 0 if all(ok for _, ok, _ in checks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="way", required=True)
    for name in ("probe", "way-a", "way-b"):
        sub = commands.add_parser(name)
        sub.add_argument("--browser", choices=("chromium", "firefox"), default="chromium")
        sub.add_argument("--flags", choices=sorted(CHROME_FLAG_SETS), default="software", help="Chrome flag set")
        sub.add_argument("--executable", default=None, help="browser program; default: the Chrome of the iris screenshot tool")
        if name == "probe":
            continue
        sub.add_argument("recording", type=Path)
        sub.add_argument("--frame", type=int, default=88)
        sub.add_argument("--last-frame", type=int, default=119, help="the data is complete when the timeline reaches it")
        sub.add_argument("--view", default="Map", help="name of the view to compare with the native screenshot")
        sub.add_argument("--web-port", type=int, default=9100 if name == "way-a" else 9190)
        if name == "way-b":
            sub.add_argument("--data-port", type=int, default=9877)
        sub.add_argument("--attach", action="store_true", help="start no server; use the ports as they are")
        sub.add_argument("--shot", type=Path, default=None, help="PNG of the browser window")
        sub.add_argument("--view-shot", type=Path, default=None, help="PNG of the one view, from the Viewer")
        sub.add_argument("--report", type=Path, default=None, help="JSON with the state, the console and the checks")
        sub.add_argument("--width", type=int, default=1920)
        sub.add_argument("--height", type=int, default=1080)
        sub.add_argument("--timeout", type=float, default=120.0, help="seconds to wait for the data")
        sub.add_argument("--settle", type=float, default=4.0, help="seconds to wait after the time change")
        sub.add_argument("--style", default="", help="CSS to add to the page, to test a change of the layout")
        sub.add_argument("--allow-network", action="store_true",
                         help="let the page reach other hosts; default: the check blocks and lists such requests")
    args = parser.parse_args()
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(CHECK_ENV / "browsers"))  # the Firefox of Playwright
    signal.signal(signal.SIGTERM, _on_sigterm)  # `timeout` and Slurm: stop the server on the way out
    return probe(args) if args.way == "probe" else check(args)


if __name__ == "__main__":
    raise SystemExit(main())
