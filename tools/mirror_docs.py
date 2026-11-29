#!/usr/bin/env python3
"""Mirror Sphinx documentation sites into third_party/_web/ for offline study.

Every site in SITES is a Sphinx build. The tool reads `searchindex.js` to get
the complete page list. For each page it saves:

    html/DOC.html   the page as served
    src/DOC.EXT     the raw source text from `_sources/` (rst, md, ipynb)
    md/DOC.md       the article as markdown (pandoc), with absolute links
    media/...       each image and video file that the article shows

One `manifest.json` for each site records every page and every media item.
`PAGES.md` is the same list for a reader.

The copies are copyrighted text of their authors. `third_party/_web/` stays
out of git. Only this tool and the digests are in git.

Usage (from the repository root):

    python3 tools/mirror_docs.py --list
    python3 tools/mirror_docs.py newton isaac_ros_nvblox
    python3 tools/mirror_docs.py --all
    python3 tools/mirror_docs.py --all --no-media
    python3 tools/mirror_docs.py --all --rebuild-md

Single pages (blog posts, news) are in PAGES. They are not Sphinx builds. The tool saves the
HTML and makes the markdown with `defuddle` when it is on PATH, or with pandoc.

Needs Python 3.9 or newer and `pandoc` on PATH. No other package.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "third_party" / "_web"
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) docs-mirror/1.0"

PAI = "https://docs.nvidia.com/learning/physical-ai/"
PAI_COURSES = [
    "sim-to-real-so-101",
    "getting-started-with-isaac-lab",
    "getting-started-with-newton",
    "getting-started-with-isaac-ros",
    "getting-started-with-isaac-sim",
    "going-further-with-robotics",
    "getting-started-with-isaac-for-healthcare",
    "physical-ai-agent-bootcamp",
    "assembling-digital-twins",
]

# name -> base URL of the Sphinx build, and optional docname prefixes to keep.
SITES: dict[str, dict] = {
    "newton": {"base": "https://newton-physics.github.io/newton/stable/"},
    "isaac_ros_nvblox": {
        "base": "https://nvidia-isaac-ros.github.io/",
        "include": [
            "repositories_and_packages/isaac_ros_nvblox",
            "concepts/scene_reconstruction",
        ],
    },
    "nvblox_core": {"base": "https://nvidia-isaac.github.io/nvblox/"},
    "mjwarp_docs": {
        "base": "https://mujoco.readthedocs.io/en/latest/",
        "include": ["mjwarp"],
    },
    "physical_ai/hub": {"base": PAI},
}
for _course in PAI_COURSES:
    SITES[f"physical_ai/{_course}"] = {"base": f"{PAI}{_course}/latest/"}

# name -> URL of one page. Keep the URL free of tracking parameters (`?ncid=...`, `?utm_...`).
PAGES: dict[str, str] = {
    "pages/hf_isaac_teleop_gr00t_lerobot": "https://huggingface.co/blog/nvidia/nvidia-isaac-teleop-and-gr00t17-in-lerobot",
    "pages/hf_microduck_isaac_lab_sim_to_real": "https://huggingface.co/blog/nvidia/microduck-isaac-lab-sim-to-real",
    "pages/nvidia_blog_lerobot_open_robotics": "https://blogs.nvidia.com/blog/hugging-face-lerobot-models-frameworks-open-robotics/",
    "pages/nvidia_news_agent_toolkit_omniverse": "https://nvidianews.nvidia.com/news/nvidia-agent-toolkit-expands-with-new-omniverse-libraries-putting-ai-agents-to-work-building-simulation-ready-worlds",
    "pages/pollen_microduck": "https://pollen-robotics.com/microduck/",
    "pages/nvidia_blog_isaac_ros_5": "https://blogs.nvidia.com/blog/isaac-ros-5-0-agentic-open-source-robotics/",
    "pages/microsoft_research_physical_ai": "https://www.microsoft.com/en-us/research/story/advancing-ai-for-the-physical-world/",
    "pages/irpan_rl_hard": "https://www.alexirpan.com/2018/02/14/rl-hard.html",
    "pages/irpan_research": "https://www.alexirpan.com/research/",
    "pages/autort_project": "https://auto-rt.github.io/",
    "pages/nvidia_news_agent_toolkit_physicsnemo": "https://nvidianews.nvidia.com/news/nvidia-expands-nvidia-agent-toolkit-with-nvidia-physicsnemo-and-cuda-x-libraries-to-transform-how-the-world-engineers-designs-and-builds",
}

# name -> (PDF URL, abstract page). Papers that a mirrored page cites and that the digests need in full.
PAPERS: dict[str, tuple[str, str]] = {
    "papers/autort_2401.12963": ("https://arxiv.org/pdf/2401.12963", "https://arxiv.org/abs/2401.12963"),
}

# name -> index page of a course that is a table of PDF slides and MP4 recordings (no Sphinx build).
# PDFs go to third_party/_web/NAME/. The recordings are large: they go to LARGE_DATA/robotics_courses/NAME/
# and third_party/_web/NAME/recordings is a symbolic link to that directory.
FILE_COURSES: dict[str, str] = {
    "freiburg_ss16": "http://ais.informatik.uni-freiburg.de/teaching/ss16/robotics/index_en.php",
}
# LARGE_DATA: $IMV_LARGE_DATA, else the large-data folder $IMV_DATA of tools/env.sh (default ~/imv_data).
LARGE_DATA = Path(os.environ.get("IMV_LARGE_DATA", os.environ.get("IMV_DATA", "~/imv_data"))).expanduser()

IMAGE_EXT = {"png", "jpg", "jpeg", "gif", "webp", "svg", "avif"}
VIDEO_EXT = {"mp4", "webm", "mov", "m4v", "ogv"}
AUDIO_EXT = {"mp3", "wav", "ogg"}
MAX_MEDIA_BYTES = 400 * 1024 * 1024


def fetch(url: str, tries: int = 3, timeout: int = 90) -> bytes | None:
    """GET one URL. Return None for a missing page or after `tries` errors."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code in (401, 403, 404, 410):
                return None
            last = err
        except Exception as err:  # noqa: BLE001 - network errors of any kind
            last = err
        time.sleep(1.5 * (attempt + 1))
    print(f"  FAIL {url}: {last}", file=sys.stderr)
    return None


def resolve_base(base: str) -> str:
    """Follow a `meta refresh` redirect at the site root (versioned docs)."""
    raw = fetch(base)
    if raw is None:
        return base
    match = re.search(rb'http-equiv="refresh"\s+content="\d+;\s*url=([^"]+)"', raw, re.I)
    if not match:
        return base
    target = urllib.parse.urljoin(base, match.group(1).decode())
    return target.rsplit("/", 1)[0] + "/"


def load_index(base: str) -> tuple[list[str], list[str], list[str]] | None:
    """Return (docnames, filenames, titles) from the Sphinx search index."""
    raw = fetch(base + "searchindex.js")
    if raw is None:
        return None
    match = re.search(r"Search\.setIndex\((.*)\)\s*;?\s*$", raw.decode("utf-8", "replace"), re.S)
    if not match:
        return None
    data = json.loads(match.group(1))
    return data["docnames"], data["filenames"], data.get("titles", [])


def _find_close(page: str, start: int, tag: str) -> int:
    """Index just after the close tag that matches the open tag at `start`."""
    depth = 0
    for match in re.finditer(rf"<(/?){tag}\b[^>]*>", page[start:], re.I):
        depth += -1 if match.group(1) else 1
        if depth == 0:
            return start + match.end()
    return len(page)


def article_html(page: str) -> str:
    """Cut the article out of a Sphinx page. Navigation and footer stay out."""
    patterns = (
        r"<article\b",
        r'<div[^>]+role="main"',
        r'<div[^>]+itemprop="articleBody"',
        r"<main\b",
        r"<body\b",
    )
    for pattern in patterns:
        match = re.search(pattern, page, re.I)
        if match:
            tag = re.match(r"<(\w+)", page[match.start():]).group(1)
            return page[match.start():_find_close(page, match.start(), tag)]
    return page


def absolutize(fragment: str, page_url: str) -> str:
    """Make every src, href and poster attribute an absolute URL."""

    def repl(match: re.Match) -> str:
        attr, quote, value = match.group(1), match.group(2), match.group(3)
        if value.startswith(("#", "data:", "mailto:", "javascript:")):
            return match.group(0)
        joined = urllib.parse.urljoin(page_url, html.unescape(value))
        return f"{attr}={quote}{html.escape(joined, quote=True)}{quote}"

    return re.sub(r"\b(src|href|poster)=([\"'])(.*?)\2", repl, fragment, flags=re.S)


def youtube_id(url: str) -> str | None:
    match = re.search(
        r"(?:youtube(?:-nocookie)?\.com/(?:embed/|watch\?(?:.*&)?v=|shorts/|live/)|youtu\.be/)([\w-]{11})", url
    )
    return match.group(1) if match else None


def vimeo_id(url: str) -> str | None:
    match = re.search(r"vimeo\.com/(?:video/)?(\d+)", url)
    return match.group(1) if match else None


def _ext(url: str) -> str:
    path = urllib.parse.urlsplit(url).path.rstrip("/")
    return path.rsplit(".", 1)[-1].lower() if "." in path.rsplit("/", 1)[-1] else ""


class MediaParser(HTMLParser):
    """Collect images, videos and embedded players, with the heading above each."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[dict] = []
        self.heading = ""
        self._in_heading = False
        self._buf: list[str] = []
        self._video: dict | None = None

    def _add(self, kind: str, url: str | None, **extra) -> None:
        if not url or url.startswith("data:"):
            return
        item = {"kind": kind, "url": url, "heading": self.heading}
        item.update({k: v for k, v in extra.items() if v})
        self.items.append(item)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        a = dict(attrs)
        if tag in ("h1", "h2", "h3", "h4"):
            self._in_heading, self._buf = True, []
        elif tag == "img":
            self._add("image", a.get("src"), alt=a.get("alt"))
        elif tag == "video":
            self._video = {"poster": a.get("poster")}
            if a.get("src"):
                self._add("video", a.get("src"), poster=a.get("poster"))
        elif tag == "source" and self._video is not None:
            self._add("video", a.get("src"), poster=self._video.get("poster"))
        elif tag == "audio" and a.get("src"):
            self._add("audio", a.get("src"))
        elif tag in ("iframe", "embed"):
            self._add("embed", a.get("src"), alt=a.get("title"))
        elif tag == "object":
            self._add("embed", a.get("data"))
        elif tag in ("lite-youtube", "youtube-video"):
            vid = a.get("videoid") or a.get("video-id")
            if vid:
                self._add("embed", f"https://www.youtube.com/embed/{vid}", alt=a.get("playlabel"))
        elif tag == "a":
            href = a.get("href") or ""
            if _ext(href) in VIDEO_EXT:
                self._add("video-link", href)
            elif _ext(href) == "gif":
                self._add("image-link", href)
            elif youtube_id(href) or vimeo_id(href):
                self._add("video-link", href)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("h1", "h2", "h3", "h4") and self._in_heading:
            self.heading = " ".join("".join(self._buf).replace("¶", "").split()).rstrip("#").strip()
            self._in_heading = False
        elif tag == "video":
            self._video = None

    def handle_data(self, data: str) -> None:
        if self._in_heading:
            self._buf.append(data)


def clean_for_pandoc(fragment: str) -> str:
    """Remove page furniture. Keep videos and players as visible links."""
    fragment = re.sub(r"<(script|style|svg|button|nav)\b.*?</\1>", "", fragment, flags=re.S | re.I)
    fragment = re.sub(r'<a class="headerlink"[^>]*>.*?</a>', "", fragment, flags=re.S)
    fragment = re.sub(r'<span class="linenos">.*?</span>', "", fragment, flags=re.S)

    def video_repl(match: re.Match) -> str:
        srcs = re.findall(r'\bsrc="([^"]+)"', match.group(0))
        return "".join(f'<p><a href="{s}">VIDEO: {s}</a></p>' for s in srcs)

    fragment = re.sub(r"<video\b.*?</video>", video_repl, fragment, flags=re.S | re.I)

    def frame_repl(match: re.Match) -> str:
        src = re.search(r'\b(?:src|data)="([^"]+)"', match.group(0))
        return f'<p><a href="{src.group(1)}">EMBED: {src.group(1)}</a></p>' if src else ""

    fragment = re.sub(r"<iframe\b.*?</iframe>", frame_repl, fragment, flags=re.S | re.I)
    fragment = re.sub(r"<(?:iframe|embed)\b[^>]*/?>", frame_repl, fragment, flags=re.S | re.I)
    # An API signature is many nested tags. Make it one line of code, with the link to the source file.
    def sig_repl(match: re.Match) -> str:
        body = match.group(1)
        source = re.search(r'href="([^"]+)"[^>]*>\s*(?:<span[^>]*>)?\[source\]', body)
        text = " ".join(html.unescape(re.sub(r"<[^>]+>", "", body)).split())
        text = text.replace("[source]", "").replace(" ,", ",").replace("( ", "(").replace(" )", ")").strip()
        link = f' <a href="{source.group(1)}">[source]</a>' if source else ""
        return f"<dt><code>{html.escape(text)}</code>{link}</dt>"

    fragment = re.sub(r'<dt class="sig[^"]*"[^>]*>(.*?)</dt>', sig_repl, fragment, flags=re.S)
    # A cross-reference link around inline code triples the size and adds no fact. Keep the code text.
    fragment = re.sub(
        r'<a class="reference internal"[^>]*>(\s*<code\b.*?</code>\s*)</a>', r"\1", fragment, flags=re.S
    )
    fragment = re.sub(r"<code\b[^>]*>", "<code>", fragment)
    fragment = re.sub(r'<span class="pre">(.*?)</span>', r"\1", fragment, flags=re.S)
    fragment = re.sub(r'(<a\b[^>]*?)\s+(?:class|title)="[^"]*"', r"\1", fragment)
    fragment = re.sub(r'(<a\b[^>]*?)\s+(?:class|title)="[^"]*"', r"\1", fragment)
    # Sphinx code block: keep the language as the class of <pre>.
    fragment = re.sub(
        r'<div class="highlight-([\w+#.-]+)[^"]*">\s*<div class="highlight">\s*<pre[^>]*>',
        lambda m: f'<pre class="{m.group(1)}">',
        fragment,
    )
    return fragment


def to_markdown(fragment: str) -> str:
    proc = subprocess.run(
        ["pandoc", "-f", "html-native_divs-native_spans", "-t", "gfm", "--wrap=none"],
        input=fragment.encode("utf-8"),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        return f"<!-- pandoc failed: {proc.stderr.decode('utf-8', 'replace')[:300]} -->\n"
    text = proc.stdout.decode("utf-8", "replace")
    text = re.sub(r"</?(div|span|section|article|figure|figcaption|main)\b[^>]*>\n?", "", text)
    return re.sub(r"\n{3,}", "\n\n", text)


def media_path(site_dir: Path, url: str) -> Path:
    parts = urllib.parse.urlsplit(url)
    rel = (parts.netloc + parts.path).rstrip("/")
    rel = re.sub(r"[^\w./+-]", "_", rel)
    return site_dir / "media" / rel


def download_media(site_dir: Path, url: str) -> dict:
    """Save one media file. Return its local path and size."""
    dest = media_path(site_dir, url)
    if dest.exists() and dest.stat().st_size > 0:
        return {"local": str(dest.relative_to(OUT)), "bytes": dest.stat().st_size}
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as resp:
            length = int(resp.headers.get("Content-Length") or 0)
            if length > MAX_MEDIA_BYTES:
                return {"skipped": f"{length} bytes is above the limit"}
            with open(dest, "wb") as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
    except Exception as err:  # noqa: BLE001
        if dest.exists():
            dest.unlink()
        return {"error": str(err)[:200]}
    return {"local": str(dest.relative_to(OUT)), "bytes": dest.stat().st_size}


def describe_player(site_dir: Path, item: dict, with_media: bool) -> None:
    """Add title and thumbnail for a YouTube or Vimeo player."""
    url = item["url"]
    yid, vid = youtube_id(url), vimeo_id(url)
    if yid:
        item["provider"], item["video_id"] = "youtube", yid
        item["watch_url"] = f"https://www.youtube.com/watch?v={yid}"
        oembed = fetch(
            "https://www.youtube.com/oembed?format=json&url="
            + urllib.parse.quote(item["watch_url"], safe=""),
            tries=1,
        )
        thumb = f"https://i.ytimg.com/vi/{yid}/hqdefault.jpg"
    elif vid:
        item["provider"], item["video_id"] = "vimeo", vid
        item["watch_url"] = f"https://vimeo.com/{vid}"
        oembed = fetch("https://vimeo.com/api/oembed.json?url=" + urllib.parse.quote(item["watch_url"], safe=""), tries=1)
        thumb = None
    else:
        return
    if oembed:
        try:
            meta = json.loads(oembed)
            item["title"] = meta.get("title")
            item["author"] = meta.get("author_name")
            thumb = thumb or meta.get("thumbnail_url")
        except json.JSONDecodeError:
            pass
    if thumb:
        item["thumbnail_url"] = thumb
        if with_media:
            item["thumbnail"] = download_media(site_dir, thumb)


def mirror_page(site_dir: Path, base: str, docname: str, filename: str, title: str) -> dict:
    url = f"{base}{docname}.html"
    record: dict = {"docname": docname, "url": url, "title": title, "media": []}
    raw = fetch(url)
    if raw is None:
        record["error"] = "page not found"
        return record
    page = raw.decode("utf-8", "replace")
    html_path = site_dir / "html" / f"{docname}.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_bytes(raw)
    record["html"] = str(html_path.relative_to(OUT))
    record["sha256"] = hashlib.sha256(raw).hexdigest()

    source = fetch(f"{base}_sources/{filename}.txt", tries=2)
    if source is not None:
        src_path = site_dir / "src" / filename
        src_path.parent.mkdir(parents=True, exist_ok=True)
        src_path.write_bytes(source)
        record["src"] = str(src_path.relative_to(OUT))
        record["src_bytes"] = len(source)

    article = absolutize(article_html(page), url)
    parser = MediaParser()
    parser.feed(article)
    seen: set[tuple[str, str]] = set()
    for item in parser.items:
        key = (item["kind"], item["url"])
        if key not in seen:
            seen.add(key)
            record["media"].append(item)
    write_markdown(site_dir, record, article)
    return record


def write_markdown(site_dir: Path, record: dict, article: str) -> None:
    """Convert one article to markdown and record its size."""
    markdown = to_markdown(clean_for_pandoc(article))
    md_path = site_dir / "md" / f"{record['docname']}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(f"<!-- source: {record['url']} -->\n\n{markdown}", encoding="utf-8")
    record["md"] = str(md_path.relative_to(OUT))
    record["md_bytes"] = md_path.stat().st_size
    record["words"] = len(markdown.split())


def write_pages_table(site_dir: Path, manifest: dict) -> None:
    lines = [f"# {manifest['site']}", "", f"Base: <{manifest['base']}>. Mirrored: {manifest['mirrored']}.", ""]
    lines += ["| Page | Title | Words | Media | Markdown copy |", "|---|---|---|---|---|"]
    for page in manifest["pages"]:
        lines.append(
            f"| [{page['docname']}]({page['url']}) | {page.get('title', '')} | {page.get('words', 0)} "
            f"| {len(page['media'])} | `{page.get('md', 'MISSING')}` |"
        )
    (site_dir / "PAGES.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def rebuild_markdown(name: str) -> dict:
    """Convert the saved HTML again. No network. Use it after a change of the converter."""
    site_dir = OUT / name
    manifest = json.loads((site_dir / "manifest.json").read_text())
    for record in manifest["pages"]:
        if "html" not in record:
            continue
        page = (OUT / record["html"]).read_text(encoding="utf-8", errors="replace")
        write_markdown(site_dir, record, absolutize(article_html(page), record["url"]))
    (site_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    write_pages_table(site_dir, manifest)
    summary = {"pages": len(manifest["pages"]), "md_bytes": sum(p.get("md_bytes", 0) for p in manifest["pages"])}
    print(f"{name}: {summary}")
    return summary


def mirror_single(name: str, with_media: bool, workers: int) -> dict:
    """Mirror one page that is not part of a Sphinx build."""
    url = PAGES[name]
    site_dir = OUT / name
    raw = fetch(url)
    if raw is None:
        raise SystemExit(f"{name}: cannot fetch {url}")
    html_path = site_dir / "html" / "index.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_bytes(raw)
    page = raw.decode("utf-8", "replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", page, re.S | re.I)
    title_text = " ".join(html.unescape(title.group(1)).split()) if title else name

    markdown = ""
    if shutil.which("defuddle"):
        proc = subprocess.run(["defuddle", "parse", str(html_path), "--md"], capture_output=True, check=False)
        markdown = proc.stdout.decode("utf-8", "replace") if proc.returncode == 0 else ""
    if len(markdown.split()) < 50:  # no defuddle, or it found no article
        markdown = to_markdown(clean_for_pandoc(absolutize(article_html(page), url)))
    md_path = site_dir / "md" / "index.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(f"<!-- source: {url} -->\n\n# {title_text}\n\n{markdown}", encoding="utf-8")

    # Media: every player of the page, and each image that the article text shows.
    parser = MediaParser()
    parser.feed(absolutize(page, url))
    junk = ("googletagmanager", "doubleclick", "facebook.com", "linkedin.com", "recaptcha", "analytics", "consent")
    media, seen = [], set()
    for item in parser.items:
        if any(word in item["url"] for word in junk) or (item["kind"], item["url"]) in seen:
            continue
        in_text = item["url"] in markdown or urllib.parse.unquote(item["url"]) in markdown
        if item["kind"] in ("video", "embed", "video-link") or in_text:
            seen.add((item["kind"], item["url"]))
            media.append(item)
    files = sorted({i["url"] for i in media if _ext(i["url"]) in IMAGE_EXT | VIDEO_EXT | AUDIO_EXT})
    saved: dict[str, dict] = {}
    if with_media and files:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for media_url, result in zip(files, pool.map(lambda u: download_media(site_dir, u), files)):
                saved[media_url] = result
    for item in media:
        if item["url"] in saved:
            item.update(saved[item["url"]])
        if item["kind"] in ("embed", "video-link"):
            describe_player(site_dir, item, with_media)

    record = {
        "docname": "index", "url": url, "title": title_text, "media": media,
        "html": str(html_path.relative_to(OUT)), "sha256": hashlib.sha256(raw).hexdigest(),
        "md": str(md_path.relative_to(OUT)), "md_bytes": md_path.stat().st_size, "words": len(markdown.split()),
    }
    manifest = {"site": name, "base": url, "mirrored": time.strftime("%Y-%m-%d"), "pages": [record]}
    (site_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    write_pages_table(site_dir, manifest)
    summary = {"pages": 1, "words": record["words"], "media": len(media),
               "media_bytes": sum(v.get("bytes", 0) for v in saved.values())}
    print(f"{name}: {summary}")
    return summary


def _download_file(url: str, dest: Path) -> int:
    """Save one file. Skip it when it exists. Return its size in bytes, or -1 after an error."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=600) as resp, open(part, "wb") as fh:
            shutil.copyfileobj(resp, fh, 1 << 20)
        part.rename(dest)
    except Exception as err:  # noqa: BLE001
        print(f"  FAIL {url}: {err}", file=sys.stderr)
        if part.exists():
            part.unlink()
        return -1
    return dest.stat().st_size


def mirror_paper(name: str) -> dict:
    """Save one paper: the PDF, its text (pdftotext) and small page images for the figures."""
    pdf_url, abs_url = PAPERS[name]
    site_dir = OUT / name
    pdf = site_dir / "paper.pdf"
    size = _download_file(pdf_url, pdf)
    if size <= 0:
        raise SystemExit(f"{name}: cannot fetch {pdf_url}")
    text = site_dir / "paper.txt"
    if not text.exists():
        subprocess.run(["pdftotext", "-layout", str(pdf), str(text)], check=False)
    pages = site_dir / "pages"
    if not pages.exists():
        pages.mkdir(parents=True)
        subprocess.run(["pdftoppm", "-r", "60", "-png", str(pdf), str(pages / "p")], check=False)
    words = len(text.read_text(errors="replace").split()) if text.exists() else 0
    record = {"docname": "paper", "url": abs_url, "title": name.split("/")[-1], "media": [],
              "md": str(text.relative_to(OUT)), "md_bytes": text.stat().st_size if text.exists() else 0, "words": words,
              "pdf": str(pdf.relative_to(OUT)), "pages_dir": str(pages.relative_to(OUT)),
              "page_images": len(list(pages.glob("*.png")))}
    manifest = {"site": name, "base": abs_url, "mirrored": time.strftime("%Y-%m-%d"), "pages": [record]}
    (site_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    summary = {"pdf_bytes": size, "words": words, "page_images": record["page_images"]}
    print(f"{name}: {summary}")
    return summary


def mirror_file_course(name: str, with_media: bool, workers: int) -> dict:
    """Mirror a course page that links PDF slides, PDF exercise sheets and MP4 lecture recordings."""
    url = FILE_COURSES[name]
    site_dir = OUT / name
    raw = fetch(url)
    if raw is None:
        raise SystemExit(f"{name}: cannot fetch {url}")
    page = raw.decode("utf-8", "replace")
    (site_dir / "html").mkdir(parents=True, exist_ok=True)
    (site_dir / "html" / "index.html").write_bytes(raw)
    article = absolutize(page, url)
    markdown = to_markdown(clean_for_pandoc(article_html(article)))
    (site_dir / "md").mkdir(exist_ok=True)
    (site_dir / "md" / "index.md").write_text(f"<!-- source: {url} -->\n\n{markdown}", encoding="utf-8")

    base = url.rsplit("/", 1)[0] + "/"
    links = sorted(set(re.findall(r'href="([^"]+\.(?:pdf|mp4))"', article, flags=re.I)))
    pdfs = [u for u in links if u.lower().endswith(".pdf")]
    videos = [u for u in links if u.lower().endswith(".mp4")]

    def rel_of(link: str) -> str:
        return link[len(base):] if link.startswith(base) else urllib.parse.urlsplit(link).path.lstrip("/")

    # PDFs: the file, its text, and small page images of the slide decks (figures carry the content).
    def get_pdf(link: str) -> dict:
        dest = site_dir / "pdf" / rel_of(link)
        size = _download_file(link, dest)
        record = {"url": link, "local": str(dest.relative_to(OUT)), "bytes": size}
        if size > 0 and shutil.which("pdftotext"):
            text = dest.with_suffix(".txt")
            if not text.exists():
                subprocess.run(["pdftotext", "-layout", str(dest), str(text)], check=False)
            record["text"] = str(text.relative_to(OUT))
            if "/slides/" in link and shutil.which("pdftoppm"):
                pages = site_dir / "pages" / dest.stem
                if not pages.exists():
                    pages.mkdir(parents=True)
                    subprocess.run(["pdftoppm", "-r", "45", "-png", str(dest), str(pages / "p")], check=False)
                record["pages_dir"] = str(pages.relative_to(OUT))
                record["pages"] = len(list(pages.glob("*.png")))
        return record

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pdf_records = list(pool.map(get_pdf, pdfs))

    # Recordings: large. They go to the large-data directory, behind a symbolic link.
    video_records = []
    if with_media and videos:
        large = LARGE_DATA / "robotics_courses" / name / "recordings"
        large.mkdir(parents=True, exist_ok=True)
        link_path = site_dir / "recordings"
        if not link_path.exists():
            link_path.symlink_to(large)

        def get_video(link: str) -> dict:
            dest = link_path / link.rsplit("/", 1)[-1]
            size = _download_file(link, dest)
            return {"kind": "video", "url": link, "heading": dest.stem, "local": str(dest.relative_to(OUT)), "bytes": size}

        with cf.ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
            video_records = list(pool.map(get_video, videos))

    record = {"docname": "index", "url": url, "title": name, "media": [v for v in video_records if v["bytes"] > 0],
              "html": f"{name}/html/index.html", "md": f"{name}/md/index.md",
              "md_bytes": (site_dir / "md" / "index.md").stat().st_size, "words": len(markdown.split()),
              "pdfs": pdf_records}
    manifest = {"site": name, "base": url, "mirrored": time.strftime("%Y-%m-%d"), "pages": [record]}
    (site_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    summary = {"pdfs": len(pdf_records), "pdf_bytes": sum(max(r["bytes"], 0) for r in pdf_records),
               "videos": len(record["media"]), "video_bytes": sum(v["bytes"] for v in record["media"]),
               "failed": sum(1 for r in pdf_records + video_records if r["bytes"] < 0)}
    print(f"{name}: {summary}")
    return summary


def mirror_site(name: str, with_media: bool, workers: int) -> dict:
    spec = SITES[name]
    site_dir = OUT / name
    base = spec["base"]
    index = load_index(base)
    if index is None:
        base = resolve_base(base)
        index = load_index(base)
    if index is None:
        raise SystemExit(f"{name}: no searchindex.js at {base}")
    docnames, filenames, titles = index
    titles = titles or [""] * len(docnames)
    include = spec.get("include")
    todo = [
        (doc, fname, title)
        for doc, fname, title in zip(docnames, filenames, titles)
        if not include or any(doc == p or doc.startswith(p + "/") or doc.startswith(p) for p in include)
    ]
    print(f"{name}: {len(todo)} of {len(docnames)} pages from {base}")
    site_dir.mkdir(parents=True, exist_ok=True)

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        pages = list(pool.map(lambda t: mirror_page(site_dir, base, *t), todo))

    media_items = [item for page in pages for item in page["media"]]
    files = sorted(
        {i["url"] for i in media_items if _ext(i["url"]) in IMAGE_EXT | VIDEO_EXT | AUDIO_EXT}
        | {i["poster"] for i in media_items if i.get("poster")}
    )
    saved: dict[str, dict] = {}
    if with_media and files:
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            for url, result in zip(files, pool.map(lambda u: download_media(site_dir, u), files)):
                saved[url] = result
    for item in media_items:
        if item["url"] in saved:
            item.update(saved[item["url"]])
        if item["kind"] in ("embed", "video-link"):
            describe_player(site_dir, item, with_media)

    manifest = {
        "site": name,
        "base": base,
        "mirrored": time.strftime("%Y-%m-%d"),
        "pages": pages,
    }
    (site_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    write_pages_table(site_dir, manifest)

    kinds: dict[str, int] = {}
    for item in media_items:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    summary = {
        "pages": len(pages),
        "missing": sum(1 for p in pages if "error" in p),
        "with_source": sum(1 for p in pages if "src" in p),
        "words": sum(p.get("words", 0) for p in pages),
        "media": kinds,
        "media_bytes": sum(v.get("bytes", 0) for v in saved.values()),
        "media_errors": sum(1 for v in saved.values() if "error" in v),
    }
    print(f"  {summary}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sites", nargs="*", help="site names from --list")
    parser.add_argument("--all", action="store_true", help="mirror every site")
    parser.add_argument("--list", action="store_true", help="print the site table and stop")
    parser.add_argument("--no-media", action="store_true", help="do not download images and videos")
    parser.add_argument("--rebuild-md", action="store_true", help="convert the saved HTML again, no network")
    parser.add_argument("--workers", type=int, default=6, help="parallel downloads (default 6)")
    args = parser.parse_args()

    if args.list:
        for name, spec in SITES.items():
            print(f"{name:55s} {spec['base']}  {spec.get('include', '')}")
        for name, url in {**PAGES, **FILE_COURSES, **{k: v[0] for k, v in PAPERS.items()}}.items():
            print(f"{name:55s} {url}")
        return 0
    names = list(SITES) + list(PAGES) + list(FILE_COURSES) + list(PAPERS) if args.all else args.sites
    unknown = [n for n in names if n not in {**SITES, **PAGES, **FILE_COURSES, **PAPERS}]
    if unknown or not names:
        parser.error(f"unknown or missing site names: {unknown}. Use --list.")
    if shutil.which("pandoc") is None:
        parser.error("pandoc is not on PATH")
    if args.rebuild_md:
        for name in names:
            if name in SITES:
                rebuild_markdown(name)
        return 0
    def mirror(name: str) -> dict:
        if name in PAGES:
            return mirror_single(name, not args.no_media, args.workers)
        if name in FILE_COURSES:
            return mirror_file_course(name, not args.no_media, args.workers)
        if name in PAPERS:
            return mirror_paper(name)
        return mirror_site(name, not args.no_media, args.workers)

    totals = {name: mirror(name) for name in names}
    summary_path = OUT / "mirror_summary.json"
    known = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    known.update(totals)
    summary_path.write_text(json.dumps(known, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
