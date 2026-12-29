"""Serve the built Pelorus browser demo (ours, after upstream web/serve.py).

Caching is off, so a rebuild never mixes old and new wasm. `.wasm` gets the MIME type
application/wasm, which `WebAssembly.instantiateStreaming` needs.

    python3 integrations/pelorus/serve.py SITE_DIR [PORT]
"""

import functools
import http.server
import pathlib
import sys


class NoCacheHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".wasm": "application/wasm", ".js": "text/javascript", ".mcap": "application/octet-stream",
                      ".rl": "text/plain"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):  # keep the terminal quiet; errors still print
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)


def main() -> None:
    site = pathlib.Path(sys.argv[1]).resolve()
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    handler = functools.partial(NoCacheHandler, directory=site)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"Pelorus demo: http://localhost:{port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
