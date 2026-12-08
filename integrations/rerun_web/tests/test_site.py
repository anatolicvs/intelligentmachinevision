"""Tests of the local server, the site builder and the URL helpers (ours). Standard library, NumPy, pytest."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import pathlib
import threading
import http.server

import numpy as np
import pytest

from integrations.rerun_web import build_site, check_browser, serve_local

HERE = pathlib.Path(__file__).resolve().parents[1]


# ---- serve_local ------------------------------------------------------------------------------------

def test_mounts_longest_prefix_first(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    mounts = serve_local.parse_mounts([f"/={a}", f"/episodes={b}"])
    assert [m[0] for m in mounts] == ["/episodes/", "/"]
    with pytest.raises(SystemExit):
        serve_local.parse_mounts(["episodes=x"])


def test_resolve_stays_inside_the_mount(tmp_path):
    site, rrd = tmp_path / "site", tmp_path / "rrd"
    site.mkdir()
    rrd.mkdir()
    (site / "index.html").write_text("page")
    (rrd / "a.rrd").write_bytes(b"RRF2")
    (tmp_path / "secret.txt").write_text("no")
    mounts = serve_local.parse_mounts([f"/={site}", f"/episodes={rrd}"])
    assert serve_local.resolve(mounts, "/") == site / "index.html"
    assert serve_local.resolve(mounts, "/episodes/a.rrd") == rrd / "a.rrd"
    assert serve_local.resolve(mounts, "/episodes/../secret.txt") is None
    assert serve_local.resolve(mounts, "/%2e%2e/secret.txt") is None
    assert serve_local.resolve(mounts, "/missing.js") is None


def test_server_sends_cors_and_types(tmp_path):
    (tmp_path / "x.rrd").write_bytes(b"RRF2data")
    (tmp_path / "v.wasm").write_bytes(b"\0asm")
    handler = serve_local.make_handler(serve_local.parse_mounts([f"/={tmp_path}"]), log=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/x.rrd", headers={"Origin": "https://app.rerun.io"})
        resp = conn.getresponse()
        assert resp.status == 200 and resp.read() == b"RRF2data"
        assert resp.getheader("Access-Control-Allow-Origin") == "*"
        assert resp.getheader("Content-Type") == "application/octet-stream"
        conn.request("GET", "/v.wasm")
        resp = conn.getresponse()
        resp.read()
        assert resp.getheader("Content-Type") == "application/wasm"
        conn.request("OPTIONS", "/x.rrd")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 204 and resp.getheader("Access-Control-Allow-Origin") == "*"
        conn.request("GET", "/nothing")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
    finally:
        server.shutdown()


def test_csp_only_on_html(tmp_path):
    (tmp_path / "index.html").write_text("<p>x</p>")
    (tmp_path / "x.rrd").write_bytes(b"RRF2")
    handler = serve_local.make_handler(serve_local.parse_mounts([f"/={tmp_path}"]), log=False, csp="default-src 'self'")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
        conn.request("GET", "/")
        resp = conn.getresponse()
        resp.read()
        assert resp.getheader("Content-Security-Policy") == "default-src 'self'"
        conn.request("GET", "/x.rrd")
        resp = conn.getresponse()
        resp.read()
        assert resp.getheader("Content-Security-Policy") is None
    finally:
        server.shutdown()


# ---- build_site -------------------------------------------------------------------------------------

def test_integrity_matches_npm_format():
    data = b"hello"
    assert build_site.integrity(data) == "sha512-" + base64.b64encode(hashlib.sha512(data).digest()).decode()


def test_episode_order_and_urls():
    manifest = {"rerun_sdk": "0.37.1", "episodes": [
        {"rrd": "so101_state_train_right_10001.rrd", "policy": "so101_state", "instruction_set": "train",
         "goal": "right", "seed": 10001, "bytes": 1},
        {"rrd": "expert_left_10000.rrd", "policy": "expert", "instruction_set": None, "goal": "left", "seed": 10000,
         "bytes": 1},
        {"rrd": "so101_state_centered_train_left_10000.rrd", "policy": "so101_state_centered",
         "instruction_set": "train", "goal": "left", "seed": 10000, "bytes": 1}]}
    rows = build_site.episode_list(manifest, "https://huggingface.co/datasets/o/r/resolve/main/")
    assert [r["policy"] for r in rows] == ["expert", "so101_state_centered", "so101_state"]
    assert rows[0]["url"] == "https://huggingface.co/datasets/o/r/resolve/main/expert_left_10000.rrd"


def test_glue_import_check():
    build_site.check_glue_import('x; return (await import("./re_viewer")).default;')
    with pytest.raises(SystemExit):
        build_site.check_glue_import('import("./re_viewer.js")')


def test_page_maps_the_glue_import():
    page = (HERE / "site" / "index.html").read_text()
    start = page.index('<script type="importmap">') + len('<script type="importmap">')
    imports = json.loads(page[start:page.index("</script>", start)])["imports"]
    assert imports == {"./viewer/re_viewer": "./viewer/re_viewer.js"}
    assert "window._viewer = viewer" in page


# ---- check_browser helpers --------------------------------------------------------------------------

def test_viewer_urls():
    rrd = "https://huggingface.co/datasets/o/r/resolve/main/a b.rrd"
    assert check_browser.app_url(rrd) == (
        "https://app.rerun.io/version/0.37.1/?url=https%3A%2F%2Fhuggingface.co%2Fdatasets%2Fo%2Fr%2Fresolve"
        "%2Fmain%2Fa%20b.rrd")
    assert check_browser.rerun_io_url("x.rrd").startswith("https://rerun.io/viewer/version/0.37.1?url=")
    assert check_browser.rerun_io_url("x.rrd", None).startswith("https://rerun.io/viewer?url=")
    assert check_browser.hf_resolve_url("o/r", "ep 1.rrd") == "https://huggingface.co/datasets/o/r/resolve/main/ep%201.rrd"


def test_flat_and_change():
    black = np.zeros((10, 10, 3), np.int16)
    noise = np.random.default_rng(0).integers(0, 255, (10, 10, 3)).astype(np.int16)
    assert check_browser.flat(black) and not check_browser.flat(noise)
    assert check_browser.region_change(black, black, (0, 0, 1, 1)) == 0.0
    assert check_browser.region_change(black, black + 10, (0, 0, 0.5, 0.5)) == 10.0
