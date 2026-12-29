"""Small client for the SpAItial Developer API (https://docs.spaitial.ai/api): capture worlds only.

Standard library only. The key comes from the environment variable SPAITIAL_API_KEY and never goes
to a log. Calls that cost credits: create_world. Free: quote, upload, status, result, downloads and
exports. Signed download and upload URLs are credentials too: they are used, not stored.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.spaitial.ai/v1"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - urllib hook
        return None


def _key() -> str:
    key = os.environ.get("SPAITIAL_API_KEY", "")
    if not key:
        raise RuntimeError("SPAITIAL_API_KEY is not set")
    return key


def _call(method: str, path: str, body: dict | None = None, headers: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    h = {"Authorization": f"Bearer {_key()}", "Accept": "application/json", **(headers or {})}
    if data is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(API + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{method} {path}: HTTP {e.code}: {e.read()[:2000].decode(errors='replace')}") from None
    return json.loads(raw) if raw else {}


def quote(model: str, frame_count: int) -> dict:
    return _call("GET", f"/captures/process-quote?model={model}&frame_count={frame_count}")


def upload_zip(path: str | Path, model: str, frame_count: int) -> str:
    """Direct upload of a capture ZIP (up to 8 GiB) in one PUT. Returns the file_id."""
    path = Path(path)
    size = path.stat().st_size
    r = _call("POST", "/files/upload-url", {"content_type": "application/zip", "file_size": size,
                                            "frame_count": frame_count, "model": model})
    with open(path, "rb") as f:
        req = urllib.request.Request(r["upload_url"], data=f, method="PUT",
                                     headers={"Content-Type": "application/zip", "Content-Length": str(size)})
        with urllib.request.urlopen(req, timeout=3600) as resp:
            if resp.status not in (200, 201):
                raise RuntimeError(f"upload answered HTTP {resp.status}")
    return r["file_id"]


def create_world(file_id: str, model: str, title: str, idempotency_key: str, output_format: str = "spz") -> dict:
    """Paid: starts the reconstruction. The same idempotency key replays the first answer, no second job."""
    body = {"model": model, "title": title, "output_format": output_format,
            "visibility": {"is_public": False, "is_listed": False},
            "input": {"type": "capture_bundle", "zip": {"type": "file_id", "file_id": file_id}}}
    return _call("POST", "/worlds", body, {"Idempotency-Key": idempotency_key})


def status(request_id: str) -> dict:
    return _call("GET", f"/worlds/requests/{request_id}/status")


def result(request_id: str) -> dict:
    return _call("GET", f"/worlds/requests/{request_id}")


def download(path: str, dst: str | Path, tries: int = 4) -> Path:
    """GET an API route that answers 302 to a short-lived signed URL, then fetch that URL without the key."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(_NoRedirect)
    for k in range(tries):
        req = urllib.request.Request(API + path, headers={"Authorization": f"Bearer {_key()}"})
        try:
            with opener.open(req, timeout=120) as r:  # a 200 here means the API sent the file itself
                dst.write_bytes(r.read())
                return dst
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307, 308):
                if k == tries - 1:
                    raise RuntimeError(f"GET {path}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}") from None
                time.sleep(5 * (k + 1))
                continue
            url = e.headers["Location"]
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dst)
        return dst
    raise RuntimeError(f"GET {path} failed")


def export(request_id: str, kind: str, dst: str | Path, poll_s: float = 10.0, timeout_s: float = 3600) -> Path:
    """Free derived export (mesh, mesh-simplified, floorplan, zip, ...): start, wait for READY, download."""
    _call("POST", f"/worlds/requests/{request_id}/exports/{kind}")
    t0 = time.time()
    while True:
        st = _call("GET", f"/worlds/requests/{request_id}/exports/{kind}")
        s = str(st.get("status", "")).upper()
        if s == "READY":
            break
        if s == "FAILED" or time.time() - t0 > timeout_s:
            raise RuntimeError(f"export {kind}: {st}")
        time.sleep(poll_s)
    return download(f"/worlds/requests/{request_id}/exports/{kind}?download=1", dst)
