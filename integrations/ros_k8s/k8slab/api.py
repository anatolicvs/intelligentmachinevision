# SPDX-License-Identifier: Apache-2.0
"""A small client for the Kubernetes API: HTTPS with a client certificate, JSON, and the watch stream."""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import urllib.parse

MERGE = "application/merge-patch+json"
STRATEGIC = "application/strategic-merge-patch+json"
JSONPATCH = "application/json-patch+json"
APPLY = "application/apply-patch+yaml"


class ApiError(Exception):
    """The API server answered, and the answer is an error. `status` is the HTTP code."""

    def __init__(self, status: int, body: dict):
        self.status, self.body = status, body
        self.reason = body.get("reason", "")
        super().__init__(f"{status} {self.reason}: {body.get('message', '')}")


class Unreachable(Exception):
    """No answer: the API server is down, or the network is cut."""


class Client:
    def __init__(self, kubeconfig: str, timeout: float = 10.0):
        with open(kubeconfig) as f:
            cfg = json.load(f)
        cluster, user = cfg["clusters"][0]["cluster"], cfg["users"][0]["user"]
        url = urllib.parse.urlparse(cluster["server"])
        self.host, self.port, self.timeout = url.hostname, url.port, timeout
        self.ctx = ssl.create_default_context(cafile=cluster["certificate-authority"])
        self.ctx.load_cert_chain(user["client-certificate"], user["client-key"])
        self._local = threading.local()
        self._kinds: dict[str, dict] = {}

    def _connect(self, timeout: float) -> http.client.HTTPSConnection:
        return http.client.HTTPSConnection(self.host, self.port, context=self.ctx, timeout=timeout)

    def request(self, method: str, path: str, body=None, ctype: str = "application/json", query: dict | None = None,
                raw: bool = False):
        if query:
            path += "?" + urllib.parse.urlencode(query)
        data = None if body is None else (body if isinstance(body, (bytes, str)) else json.dumps(body))
        for attempt in (0, 1):      # a kept-alive connection can be stale: then try one time with a new one
            conn = getattr(self._local, "conn", None)
            fresh = conn is None
            if fresh:
                conn = self._local.conn = self._connect(self.timeout)
            try:
                conn.request(method, path, body=data, headers={"Content-Type": ctype, "Accept": "application/json"})
                r = conn.getresponse()
                payload = r.read()
                break
            except (OSError, http.client.HTTPException) as e:
                conn.close()
                self._local.conn = None
                if fresh or attempt:
                    raise Unreachable(f"{type(e).__name__}: {e}") from e
        if raw and r.status < 400:
            return payload.decode()
        try:
            out = json.loads(payload) if payload else {}
        except ValueError:
            out = {"message": payload.decode(errors="replace")}
        if r.status >= 400:
            raise ApiError(r.status, out)
        return out

    def get(self, path: str, **query) -> dict:
        return self.request("GET", path, query=query or None)

    def items(self, path: str, **query) -> list[dict]:
        return self.get(path, **query)["items"]

    def create(self, path: str, body: dict, **query) -> dict:
        return self.request("POST", path, body, query=query or None)

    def patch(self, path: str, body, ctype: str = MERGE, **query) -> dict:
        return self.request("PATCH", path, body, ctype=ctype, query=query or None)

    def delete(self, path: str, body: dict | None = None, **query) -> dict:
        return self.request("DELETE", path, body, query=query or None)

    def watch(self, path: str, resource_version: str, timeout_s: int = 240, **query):
        """Yield the events after `resource_version`. Returns when the server closes the stream."""
        query = {**query, "watch": "1", "resourceVersion": resource_version, "timeoutSeconds": timeout_s,
                 "allowWatchBookmarks": "true"}
        conn = self._watch = self._connect(15.0)
        try:
            conn.request("GET", path + "?" + urllib.parse.urlencode(query), headers={"Accept": "application/json"})
            r = conn.getresponse()
            if r.status >= 400:
                raise ApiError(r.status, json.loads(r.read() or b"{}"))
            conn.sock and conn.sock.settimeout(timeout_s + 10)
            while line := r.readline():
                event = json.loads(line)
                if event["type"] == "ERROR":
                    raise ApiError(event["object"].get("code", 500), event["object"])
                yield event
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise Unreachable(f"{type(e).__name__}: {e}") from e
        finally:
            conn.close()

    def abort_watch(self) -> None:
        """End the newest watch from another thread."""
        sock = getattr(getattr(self, "_watch", None), "sock", None)
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    # Objects from manifests.

    def resource(self, api_version: str, kind: str) -> dict:
        """Ask the server how it names a kind: {'path': '/apis/apps/v1', 'plural': 'deployments', 'namespaced': True}."""
        key = f"{api_version}/{kind}"
        if key not in self._kinds:
            path = f"/api/{api_version}" if "/" not in api_version else f"/apis/{api_version}"
            for r in self.get(path)["resources"]:
                if "/" not in r["name"]:
                    self._kinds[f"{api_version}/{r['kind']}"] = {"path": path, "plural": r["name"],
                                                                 "namespaced": r["namespaced"]}
        if key not in self._kinds:
            raise ApiError(404, {"reason": "NotFound", "message": f"no kind {kind} in {api_version}"})
        return self._kinds[key]

    def path_of(self, obj: dict) -> str:
        r = self.resource(obj["apiVersion"], obj["kind"])
        ns = f"/namespaces/{obj['metadata'].get('namespace', 'default')}" if r["namespaced"] else ""
        return f"{r['path']}{ns}/{r['plural']}/{obj['metadata']['name']}"

    def apply(self, obj: dict, dry_run: bool = False, manager: str = "lab") -> dict:
        """Server-side apply, as `kubectl apply --server-side` does."""
        query = {"fieldManager": manager, "force": "true"}
        if dry_run:
            query["dryRun"] = "All"
        return self.patch(self.path_of(obj), obj, ctype=APPLY, **query)
