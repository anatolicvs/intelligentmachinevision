"""A static file server for local tests of the web viewer (ours): CORS header, right MIME types, no cache.

  python -m integrations.rerun_web.serve_local --mount /=SITE_DIR --mount /episodes=RRD_DIR --port 9200

A page on another origin (for example https://app.rerun.io/version/0.37.1/) may then read
http://127.0.0.1:9200/episodes/FILE.rrd, because each answer carries `Access-Control-Allow-Origin: *`.
The server binds 127.0.0.1 only. It serves files below the mounted folders and nothing else.
--csp POLICY adds a Content-Security-Policy header to each HTML answer: a test of the policy that a real site needs.
Standard library only: it runs in any Python 3.10 or newer.
"""

from __future__ import annotations

import argparse
import http.server
import pathlib
import posixpath
import urllib.parse

TYPES = {".rrd": "application/octet-stream", ".rbl": "application/octet-stream", ".wasm": "application/wasm",
         ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json", ".map": "application/json",
         ".html": "text/html; charset=utf-8", ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml"}


def parse_mounts(items: list[str]) -> list[tuple[str, pathlib.Path]]:
    """["/=site", "/episodes=rrd"] -> longest prefix first: [("/episodes/", rrd), ("/", site)]."""
    mounts = []
    for item in items:
        prefix, sep, folder = item.partition("=")
        if not sep or not prefix.startswith("/"):
            raise SystemExit(f"bad mount {item!r}: use /PREFIX=FOLDER")
        prefix = prefix.rstrip("/") + "/"
        mounts.append((prefix, pathlib.Path(folder).resolve()))
    return sorted(mounts, key=lambda m: len(m[0]), reverse=True)


def resolve(mounts: list[tuple[str, pathlib.Path]], url_path: str) -> pathlib.Path | None:
    """Map a URL path to a file below one mount. None for a path outside every mount."""
    path = posixpath.normpath(urllib.parse.unquote(url_path))
    if url_path.endswith("/") and not path.endswith("/"):
        path += "/"
    if path in (".", "/"):
        path = "/"
    for prefix, folder in mounts:
        if path == prefix.rstrip("/") or path.startswith(prefix):
            rest = path[len(prefix):] if path.startswith(prefix) else ""
            target = (folder / rest).resolve()
            if target != folder and folder not in target.parents:
                return None
            if target.is_dir():
                target = target / "index.html"
            return target if target.is_file() else None
    return None


def make_handler(mounts: list[tuple[str, pathlib.Path]], log: bool, csp: str | None = None):
    class Handler(http.server.BaseHTTPRequestHandler):
        def _headers(self, code: int, ctype: str, length: int) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(length))
            if csp and ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy", csp)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def do_OPTIONS(self) -> None:  # noqa: N802 (http.server API): CORS preflight
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.end_headers()

        def _file(self, head: bool) -> None:
            target = resolve(mounts, urllib.parse.urlparse(self.path).path)
            if target is None:
                body = b"not found\n"
                self._headers(404, "text/plain", len(body))
                if not head:
                    self.wfile.write(body)
                return
            data = target.read_bytes()
            self._headers(200, TYPES.get(target.suffix, "application/octet-stream"), len(data))
            if not head:
                self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            self._file(head=False)

        def do_HEAD(self) -> None:  # noqa: N802
            self._file(head=True)

        def log_message(self, fmt: str, *args) -> None:
            if log:
                super().log_message(fmt, *args)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mount", action="append", required=True, help="/PREFIX=FOLDER, more than one allowed")
    parser.add_argument("--port", type=int, default=9200)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--csp", default=None, help="Content-Security-Policy of the HTML answers")
    args = parser.parse_args()
    mounts = parse_mounts(args.mount)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(mounts, not args.quiet, args.csp))
    print(f"[serve_local] http://127.0.0.1:{args.port}/ " + " ".join(f"{p}->{f}" for p, f in mounts), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
