#!/usr/bin/env python3
"""Extract the videos of the mirrored documentation for offline study.

`tools/mirror_docs.py` records every player and video file in `manifest.json`.
This tool turns those records into one catalog and makes each video readable:

    catalog     one entry for each unique video, with the pages that show it
    fetch       Kaltura: title, duration, thumbnail, captions, the 360p file
                YouTube: captions only (no video download)
    sheets      one image with 12 frames for each local video file
    transcribe  speech-to-text with timestamps (faster-whisper, CPU)
    all         the four steps in this order

Outputs go to `$IMV_SOURCES/video/` (default `~/imv_sources`), outside the repository.

Usage (from the repository root):

    pixi run -e media python tools/video_extract.py all
    pixi run -e media python tools/video_extract.py transcribe --model small.en --jobs 4

`catalog` and `fetch` need only the Python standard library.
`sheets` needs `ffmpeg`. `transcribe` needs `faster-whisper`. YouTube captions need `yt-dlp`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(os.environ.get("IMV_SOURCES", "~/imv_sources")).expanduser()  # local copies, not in git
OUT = WEB / "video"
CATALOG = OUT / "catalog.json"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) docs-mirror/1.0"
KALTURA_API = "https://cdnapisec.kaltura.com/api_v3/service"


def http(url: str, as_json: bool = False, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    return json.loads(data) if as_json else data


def download(url: str, dest: Path) -> int:
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:
        shutil.copyfileobj(resp, fh, 1 << 20)
    tmp.rename(dest)
    return dest.stat().st_size


def safe_key(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text).strip("_")[:120]


# --------------------------------------------------------------------------- catalog


def build_catalog() -> dict:
    """Read every manifest. Return {video id: entry}, in page order."""
    old = json.loads(CATALOG.read_text()) if CATALOG.exists() else {}
    catalog: dict[str, dict] = {}
    for manifest in sorted(WEB.glob("**/manifest.json")):
        data = json.loads(manifest.read_text())
        for page in data["pages"]:
            for item in page["media"]:
                if item["kind"] not in ("embed", "video", "video-link"):
                    continue
                url = item["url"]
                kaltura = re.search(r"kaltura\.com/p/(\d+)/.*?entry_id=(\w+)", url)
                if kaltura:
                    vid = f"kaltura:{kaltura.group(2)}"
                    entry = {"provider": "kaltura", "partner": kaltura.group(1), "entry_id": kaltura.group(2)}
                    entry["embed_url"] = url
                elif item.get("provider") == "youtube":
                    vid = f"youtube:{item['video_id']}"
                    entry = {
                        "provider": "youtube",
                        "video_id": item["video_id"],
                        "title": item.get("title"),
                        "author": item.get("author"),
                        "watch_url": item["watch_url"],
                        "embed_url": f"https://www.youtube-nocookie.com/embed/{item['video_id']}",
                        "thumbnail_url": item.get("thumbnail_url"),
                    }
                    if isinstance(item.get("thumbnail"), dict) and item["thumbnail"].get("local"):
                        entry["local_thumb"] = item["thumbnail"]["local"]
                elif "/viser/" in url:
                    vid = f"viser:{safe_key(urllib.parse.urlsplit(url).query)}"
                    entry = {"provider": "viser", "embed_url": url, "title": item.get("alt") or item.get("heading")}
                elif item["kind"] in ("video", "video-link") and item.get("local"):
                    digest = hashlib.sha1(item["local"].encode()).hexdigest()[:8]
                    vid = f"file:{Path(item['local']).stem[:60]}-{digest}"
                    entry = {"provider": "file", "url": url, "local_video": item["local"]}
                    entry["title"] = Path(urllib.parse.urlsplit(url).path).stem.replace("_", " ").replace("-", " ")
                else:
                    vid = f"other:{safe_key(url)}"
                    entry = {"provider": "other", "embed_url": url, "note": item.get("error")}
                merged = catalog.setdefault(vid, {**old.get(vid, {}), **entry, "pages": []})
                ref = {
                    "site": data["site"],
                    "docname": page["docname"],
                    "page_url": page["url"],
                    "page_title": page.get("title"),
                    "heading": (item.get("heading") or "").rstrip("#").strip(),
                }
                if ref not in merged["pages"]:
                    merged["pages"].append(ref)
    return catalog


def save_catalog(catalog: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CATALOG.write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    counts: dict[str, int] = {}
    for entry in catalog.values():
        counts[entry["provider"]] = counts.get(entry["provider"], 0) + 1
    print(f"catalog: {len(catalog)} videos {counts} -> {CATALOG.relative_to(ROOT)}")


# --------------------------------------------------------------------------- fetch


def kaltura_session(partner: str) -> str:
    reply = http(f"{KALTURA_API}/session/action/startWidgetSession?widgetId=_{partner}&format=1", as_json=True)
    return urllib.parse.quote(reply["ks"])


def fetch_kaltura(entry: dict, ks: str, with_video: bool) -> None:
    eid = entry["entry_id"]
    base = OUT / "kaltura"
    info = http(f"{KALTURA_API}/baseentry/action/get?entryId={eid}&ks={ks}&format=1", as_json=True)
    if info.get("objectType") == "KalturaAPIException":
        entry["error"] = info.get("message")
        return
    entry["title"] = info.get("name")
    entry["description"] = info.get("description") or ""
    entry["duration_s"] = info.get("duration")
    entry["watch_url"] = entry["embed_url"]
    entry["thumbnail_url"] = f"https://cdnapisec.kaltura.com/p/{entry['partner']}/thumbnail/entry_id/{eid}/width/640"
    try:
        download(entry["thumbnail_url"], base / f"{eid}.jpg")
        entry["local_thumb"] = str((base / f"{eid}.jpg").relative_to(WEB))
    except Exception as err:  # noqa: BLE001
        entry["thumb_error"] = str(err)[:120]

    captions = http(
        f"{KALTURA_API}/caption_captionasset/action/list?filter%5BentryIdEqual%5D={eid}&ks={ks}&format=1",
        as_json=True,
    )
    for cap in captions.get("objects", []):
        text = http(f"{KALTURA_API}/caption_captionasset/action/serve?captionAssetId={cap['id']}&ks={ks}")
        path = base / f"{eid}.{cap.get('language', 'cap')}.captions.txt"
        path.write_bytes(text)
        entry.setdefault("captions", []).append(str(path.relative_to(WEB)))

    if not with_video:
        return
    flavors = http(
        f"{KALTURA_API}/flavorasset/action/list?filter%5BentryIdEqual%5D={eid}&ks={ks}&format=1", as_json=True
    )
    usable = [f for f in flavors.get("objects", []) if f.get("height") and f.get("size") and not f.get("isOriginal")]
    if not usable:
        usable = [f for f in flavors.get("objects", []) if f.get("height") and f.get("size")]
    if not usable:
        entry["video_error"] = "no flavor with a size"
        return
    # The smallest flavor with 360 lines or more. Speech and screen text stay readable.
    # Some flavors answer 404. Try the next one.
    usable.sort(key=lambda f: (f["height"] < 360, f["size"]))
    entry.pop("video_error", None)
    for flavor in usable:
        url = (
            f"https://cdnapisec.kaltura.com/p/{entry['partner']}/sp/{entry['partner']}00/playManifest/"
            f"entryId/{eid}/flavorId/{flavor['id']}/format/url/protocol/https/a.mp4"
        )
        try:
            size = download(url, base / f"{eid}.mp4")
        except Exception as err:  # noqa: BLE001
            entry["video_error"] = str(err)[:160]
            continue
        entry.pop("video_error", None)
        entry["local_video"] = str((base / f"{eid}.mp4").relative_to(WEB))
        entry["video_bytes"] = size
        entry["video_height"] = flavor["height"]
        entry["download_url"] = url
        break


def fetch_youtube_captions(entry: dict) -> None:
    """English captions as text. No video download."""
    if shutil.which("yt-dlp") is None:
        entry["captions_note"] = "yt-dlp is not on PATH"
        return
    base = OUT / "youtube"
    base.mkdir(parents=True, exist_ok=True)
    stem = base / entry["video_id"]
    cmd = [
        "yt-dlp", "--skip-download", "--write-subs", "--write-auto-subs", "--sub-langs", "en.*",
        "--sub-format", "vtt", "--print", "%(duration)s|%(title)s", "--no-simulate",
        "-o", str(stem), entry["watch_url"],
    ]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    if "|" in line:
        duration, _title = line.split("|", 1)
        if duration.isdigit():
            entry["duration_s"] = int(duration)
    files = sorted(base.glob(f"{entry['video_id']}*.vtt"))
    if files:
        entry["captions"] = [str(f.relative_to(WEB)) for f in files]
    else:
        entry["captions_note"] = (proc.stderr.strip().splitlines() or ["no captions"])[-1][:200]


def step_fetch(catalog: dict, with_video: bool, jobs: int) -> None:
    sessions: dict[str, str] = {}
    kaltura = [e for e in catalog.values() if e["provider"] == "kaltura"]
    for entry in kaltura:
        if entry["partner"] not in sessions:
            sessions[entry["partner"]] = kaltura_session(entry["partner"])

    def work(entry: dict) -> None:
        try:
            fetch_kaltura(entry, sessions[entry["partner"]], with_video)
        except Exception as err:  # noqa: BLE001
            entry["error"] = str(err)[:200]

    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(work, kaltura))
    for entry in catalog.values():
        if entry["provider"] == "youtube":
            fetch_youtube_captions(entry)
    done = sum(1 for e in kaltura if e.get("local_video"))
    total = sum(e.get("video_bytes", 0) for e in kaltura)
    seconds = sum(e.get("duration_s") or 0 for e in kaltura)
    print(f"kaltura: {done} of {len(kaltura)} files, {total / 1e6:.0f} MB, {seconds / 3600:.1f} h of video")


# --------------------------------------------------------------------------- sheets


def probe(path: Path) -> dict:
    cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type", "-of", "json", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"duration": 0.0, "audio": False}
    kinds = [s.get("codec_type") for s in data.get("streams", [])]
    return {"duration": float(data.get("format", {}).get("duration") or 0.0), "audio": "audio" in kinds}


def make_sheet(key: str, entry: dict) -> None:
    video = WEB / entry["local_video"]
    info = probe(video)
    entry["duration_s"] = entry.get("duration_s") or round(info["duration"])
    entry["has_audio"] = info["audio"]
    sheet = OUT / "sheets" / f"{safe_key(key)}.jpg"
    if not sheet.exists() and info["duration"] > 0:
        sheet.parent.mkdir(parents=True, exist_ok=True)
        step = max(info["duration"] / 12.0, 0.04)
        cmd = [
            "ffmpeg", "-v", "error", "-y", "-i", str(video),
            "-vf", f"fps=1/{step:.3f},scale=480:-2,tile=4x3", "-frames:v", "1", "-q:v", "4", str(sheet),
        ]  # fmt: skip
        subprocess.run(cmd, check=False)
    if sheet.exists():
        entry["sheet"] = str(sheet.relative_to(WEB))


def step_sheets(catalog: dict, jobs: int) -> None:
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg is not on PATH. Run this step in the pixi environment `media`.")
    local = [(k, e) for k, e in catalog.items() if e.get("local_video") and (WEB / e["local_video"]).exists()]
    with cf.ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(lambda pair: make_sheet(*pair), local))
    print(f"sheets: {sum(1 for _, e in local if e.get('sheet'))} of {len(local)} local videos")


# --------------------------------------------------------------------------- transcribe


def _stamp(seconds: float) -> str:
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{secs:06.3f}"


def load_audio(video: str):
    """Decode the sound of one video to 16 kHz mono float32 with ffmpeg."""
    import numpy as np

    cmd = ["ffmpeg", "-v", "error", "-i", video, "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def transcribe_batch(batch: list[tuple[str, str]], model_name: str, threads: int) -> dict[str, dict]:
    """Run in a worker process. Return {key: transcript record}."""
    from faster_whisper import WhisperModel

    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    result: dict[str, dict] = {}
    for key, video in batch:
        stem = OUT / "transcripts" / safe_key(key)
        stem.parent.mkdir(parents=True, exist_ok=True)
        try:
            # faster-whisper 1.2.1 and the current PyAV do not agree on `av.open`. ffmpeg decodes instead.
            segments, _info = model.transcribe(load_audio(video), language="en", vad_filter=True, beam_size=5)
            rows = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
        except Exception as err:  # noqa: BLE001
            result[key] = {"transcript_error": str(err)[:200]}
            continue
        vtt = ["WEBVTT", ""]
        for row in rows:
            vtt += [f"{_stamp(row['start'])} --> {_stamp(row['end'])}", row["text"], ""]
        stem.with_suffix(".vtt").write_text("\n".join(vtt), encoding="utf-8")
        stem.with_suffix(".json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        # Plain text with a time mark at each paragraph of about 60 words.
        lines, buf, mark = [], [], 0.0
        for row in rows:
            if not buf:
                mark = row["start"]
            buf.append(row["text"])
            if sum(len(t.split()) for t in buf) >= 60:
                lines.append(f"[{int(mark // 60):02d}:{int(mark % 60):02d}] " + " ".join(buf))
                buf = []
        if buf:
            lines.append(f"[{int(mark // 60):02d}:{int(mark % 60):02d}] " + " ".join(buf))
        stem.with_suffix(".txt").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
        result[key] = {
            "transcript": str(stem.with_suffix(".txt").relative_to(WEB)),
            "transcript_vtt": str(stem.with_suffix(".vtt").relative_to(WEB)),
            "transcript_words": sum(len(r["text"].split()) for r in rows),
            "transcript_model": model_name,
        }
    return result


def step_transcribe(catalog: dict, model_name: str, jobs: int, threads: int) -> None:
    todo = []
    for key, entry in catalog.items():
        video = entry.get("local_video")
        if not video or not (WEB / video).exists() or entry.get("has_audio") is False:
            continue
        if entry.get("transcript") and (WEB / entry["transcript"]).exists():
            continue
        todo.append((key, str(WEB / video), entry.get("duration_s") or 0))
    if not todo:
        print("transcribe: nothing to do")
        return
    # Longest first, dealt round-robin: each worker gets a similar amount of audio.
    todo.sort(key=lambda t: -t[2])
    batches = [[(k, v) for k, v, _ in todo[i::jobs]] for i in range(jobs)]
    batches = [b for b in batches if b]
    with cf.ProcessPoolExecutor(max_workers=len(batches)) as pool:
        futures = [pool.submit(transcribe_batch, batch, model_name, threads) for batch in batches]
        for future in cf.as_completed(futures):
            for key, record in future.result().items():
                catalog[key].pop("transcript_error", None)
                catalog[key].update(record)
            save_catalog(catalog)
    words = sum(e.get("transcript_words", 0) for e in catalog.values())
    print(f"transcribe: {len(todo)} videos, {words} words in all transcripts")


# --------------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=["catalog", "fetch", "sheets", "transcribe", "all"])
    parser.add_argument("--no-video", action="store_true", help="fetch: metadata and thumbnails only")
    parser.add_argument("--model", default="small.en", help="transcribe: faster-whisper model (default small.en)")
    parser.add_argument("--jobs", type=int, default=4, help="parallel downloads or transcription processes")
    parser.add_argument("--threads", type=int, default=8, help="transcribe: CPU threads for each process")
    args = parser.parse_args()

    catalog = build_catalog()
    save_catalog(catalog)
    if args.step in ("fetch", "all"):
        step_fetch(catalog, not args.no_video, args.jobs)
        save_catalog(catalog)
    if args.step in ("sheets", "all"):
        step_sheets(catalog, args.jobs)
        save_catalog(catalog)
    if args.step in ("transcribe", "all"):
        step_transcribe(catalog, args.model, args.jobs, args.threads)
        save_catalog(catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
