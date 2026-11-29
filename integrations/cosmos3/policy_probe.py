"""Send real requests to the Cosmos 3 LIBERO policy server and measure the answers (ours).

Plain words: a policy server is a process that holds the model on the GPU. A client sends one
picture and one sentence. The server answers with the next actions. This tool is a small client.
It shows what goes over the wire and how long one answer takes.

    python -I integrations/cosmos3/policy_probe.py --url http://127.0.0.1:8000 --repeats 5 --batches 1 2 4 8 --json OUT.json

Wire protocol (third_party/cosmos-framework/cosmos_framework/scripts/action_policy_server_libero.py):

| Call | Request | Answer | Source lines |
|---|---|---|---|
| ``GET /`` | none | ``{"status": "ok"}`` | 1220-1227 |
| ``GET /info`` | none | run name, checkpoint, sampling values | 813-836 |
| ``POST /predict`` | ``image`` (PNG as base64 text), ``prompt``, ``domain_name``, ``image_size`` | ``action`` (list of steps), ``video`` (PNG frames as base64 text) | 866-881, 979-1125 |
| ``POST /predict_batch`` | ``items``: a list of such requests | ``actions``: one list of steps for each item, no video | 931-977 |

Standard library and numpy only. The first request of a new batch size can take much longer than
the next ones: the server compiles the model for it. So the tool reports the first time and the
median of the later times.
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import struct
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np


def png_bytes(image: np.ndarray) -> bytes:
    """Encode a uint8 RGB image [H,W,3] as a PNG file. Standard library only."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"need a uint8 image of shape [H,W,3], got {image.dtype} {image.shape}")
    height, width, _ = image.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = b"".join(b"\x00" + image[row].tobytes() for row in range(height))   # filter type 0 for each row
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)            # 8 bits, colour type 2 = RGB
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")


def test_image(height: int = 256, width: int = 512, seed: int = 0) -> np.ndarray:
    """A picture with the size of the LIBERO observation: two 256 x 256 views side by side."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    image = np.stack([x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), (x + y) % 256], axis=-1).astype(np.uint8)
    image[height // 4: height // 2, width // 8: width // 4] = rng.integers(0, 255, size=3, dtype=np.uint8)
    return image


def build_request(image: np.ndarray, prompt: str, domain_name: str = "libero", image_size: int = 256) -> dict:
    """The four fields that the server checks (action_policy_server_libero.py:870-881)."""
    return {"image": base64.b64encode(png_bytes(image)).decode("ascii"), "prompt": prompt,
            "domain_name": domain_name, "image_size": int(image_size)}


def describe_answer(answer: dict) -> dict:
    """Shape of the answer: number of action steps, numbers in one step, number of video frames."""
    result: dict = {"keys": sorted(answer)}
    if answer.get("error"):
        result["error"] = str(answer["error"])[:300]
    actions = answer.get("action")
    if actions:
        result.update(action_steps=len(actions), action_numbers=len(actions[0]))
    batch = answer.get("actions")
    if batch:
        result.update(batch_size=len(batch), action_steps=len(batch[0]), action_numbers=len(batch[0][0]))
    if answer.get("video"):
        result["video_frames"] = len(answer["video"])
    return result


def summarize_times(seconds: list[float]) -> dict:
    """First time, and the median of the later times (the first call can compile the model)."""
    later = seconds[1:] or seconds
    return {"first_s": round(seconds[0], 3), "median_later_s": round(statistics.median(later), 3),
            "min_later_s": round(min(later), 3), "max_later_s": round(max(later), 3), "calls": len(seconds)}


def call(url: str, payload: dict | None, timeout: float) -> tuple[dict, float, int, int]:
    """One HTTP call. Returns the answer, the seconds, the request bytes and the answer bytes."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"} if body else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # 127.0.0.1 must not go through a proxy
    start = time.perf_counter()
    with opener.open(request, timeout=timeout) as response:
        raw = response.read()
    return json.loads(raw), time.perf_counter() - start, len(body or b""), len(raw)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--url", required=True, help="for example http://127.0.0.1:8000")
    parser.add_argument("--prompt", default="put both the alphabet soup and the tomato sauce in the basket")
    parser.add_argument("--repeats", type=int, default=5, help="calls of /predict and of each batch size")
    parser.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4, 8], help="batch sizes for /predict_batch")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    report: dict = {"url": args.url}
    health, seconds, _, _ = call(f"{args.url}/", None, 30.0)
    report["health"] = health
    info, _, _, _ = call(f"{args.url}/info", None, 30.0)
    report["info"] = info
    print(f"[policy_probe] health {health}, info {json.dumps(info)[:400]}")

    payload = build_request(test_image(), args.prompt)
    times, answer, sent, received = [], {}, 0, 0
    for _ in range(args.repeats):
        answer, seconds, sent, received = call(f"{args.url}/predict", payload, args.timeout)
        times.append(seconds)
    report["predict"] = {**describe_answer(answer), **summarize_times(times), "request_bytes": sent, "answer_bytes": received}
    print(f"[policy_probe] /predict {report['predict']}")
    if answer.get("action"):
        report["first_action"] = [round(float(value), 4) for value in answer["action"][0]]

    report["predict_batch"] = []
    for size in args.batches:
        items = [build_request(test_image(seed=index), args.prompt) for index in range(size)]
        times = []
        for _ in range(args.repeats):
            answer, seconds, sent, received = call(f"{args.url}/predict_batch", {"items": items}, args.timeout)
            times.append(seconds)
        row = {"requested_batch": size, **describe_answer(answer), **summarize_times(times), "request_bytes": sent, "answer_bytes": received}
        report["predict_batch"].append(row)
        print(f"[policy_probe] /predict_batch {row}")

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    failed = "error" in report["predict"] or any("error" in row for row in report["predict_batch"])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
