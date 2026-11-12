"""Serve Rerun recordings (.rrd) with an embedded Rerun web viewer.

The page uses the JavaScript package @rerun-io/web-viewer
(https://ref.rerun.io/docs/js/stable/web-viewer/). At the first start, this
server downloads the package from registry.npmjs.org to a local cache. After
that, the server and the browser need no internet. The CDN route does not
work: cdn.jsdelivr.net answers 403 for the viewer Wasm file. The package
version is the installed rerun-sdk version, because a viewer reads only
recordings of its own or the previous minor version.

Usage (from the repository root):
  third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py \
      /data/dust/user/oezkanay/rslrl_logs --port 9100
  # on your laptop:  ssh -L 9100:localhost:9100 LOGIN_NODE
  # then open:       http://localhost:9100

The server binds 127.0.0.1 and serves only the page, list.json and *.rrd files
below ROOT, and the viewer package files below /viewer/.
"""

import argparse
import datetime
import http.server
import io
import json
import os
import pathlib
import tarfile
import urllib.parse
import urllib.request

PAGE = pathlib.Path(__file__).parent / "rerun_page" / "index.html"


def rerun_version() -> str:
    from importlib.metadata import version
    return version("rerun-sdk")


VIEWER_TYPES = {".js": "text/javascript", ".wasm": "application/wasm", ".json": "application/json", ".map": "application/json"}


def viewer_package(version: str) -> pathlib.Path:
    """Returns the directory of @rerun-io/web-viewer, downloaded one time."""
    cache = pathlib.Path(os.environ.get("XDG_CACHE_HOME", pathlib.Path.home() / ".cache"))
    target = cache / "rerun-web-viewer" / version
    if (target / "re_viewer_bg.wasm").is_file():
        return target
    url = f"https://registry.npmjs.org/@rerun-io/web-viewer/-/web-viewer-{version}.tgz"
    print(f"[serve] downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for member in tar.getmembers():
            name = pathlib.PurePosixPath(member.name)
            # npm tarballs hold everything below "package/". Keep flat files only.
            if member.isfile() and len(name.parts) == 2 and name.parts[0] == "package":
                (target / name.name).write_bytes(tar.extractfile(member).read())
    return target


def make_handler(root: pathlib.Path, viewer_version: str, viewer_dir: pathlib.Path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server API)
            path = urllib.parse.unquote(urllib.parse.urlparse(self.path).path)
            if path in ("/", "/index.html"):
                html = PAGE.read_text().replace("__RERUN_VERSION__", viewer_version)
                self._send(200, html.encode(), "text/html; charset=utf-8")
            elif path == "/list.json":
                recs = []
                for f in sorted(root.rglob("*.rrd"), key=lambda p: p.stat().st_mtime, reverse=True):
                    st = f.stat()
                    recs.append({
                        "path": f.relative_to(root).as_posix(),
                        "bytes": st.st_size,
                        "modified": datetime.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                    })
                body = json.dumps({"root": str(root), "recordings": recs}).encode()
                self._send(200, body, "application/json")
            elif path.startswith("/viewer/"):
                target = viewer_dir / pathlib.PurePosixPath(path).name
                if not target.is_file() or target.suffix not in VIEWER_TYPES:
                    self._send(404, b"not found", "text/plain")
                    return
                self.send_response(200)
                self.send_header("Content-Type", VIEWER_TYPES[target.suffix])
                self.send_header("Content-Length", str(target.stat().st_size))
                self.send_header("Cache-Control", "max-age=86400")
                self.end_headers()
                with target.open("rb") as fh:
                    while chunk := fh.read(1 << 20):
                        self.wfile.write(chunk)
            elif path.startswith("/rrd/"):
                target = (root / path[len("/rrd/"):]).resolve()
                # resolve() follows "..", thus the check keeps requests below ROOT, and the viewer package files below /viewer/.
                if target.suffix != ".rrd" or root not in target.parents or not target.is_file():
                    self._send(404, b"not found", "text/plain")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(target.stat().st_size))
                self.end_headers()
                with target.open("rb") as fh:
                    while chunk := fh.read(1 << 20):
                        self.wfile.write(chunk)
            else:
                self._send(404, b"not found", "text/plain")

        def log_message(self, fmt: str, *args) -> None:
            print("[serve]", self.address_string(), fmt % args)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=pathlib.Path)
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--viewer-version", default=None, help="default: the installed rerun-sdk version")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"{root} is not a directory")
    version = args.viewer_version or rerun_version()
    viewer_dir = viewer_package(version)
    server = http.server.ThreadingHTTPServer((args.bind, args.port), make_handler(root, version, viewer_dir))
    print(f"[serve] root={root} viewer=@rerun-io/web-viewer@{version}")
    print(f"[serve] http://{args.bind}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
