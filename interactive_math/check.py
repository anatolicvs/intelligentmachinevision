"""Checks of the interactive math notebooks (ours).

Run with the interpreter of the environment that install_env.sh builds (IM, default $IMV_DATA/interactive_math):
  IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
  $IM/venv/bin/python interactive_math/check.py interactive_math/robotics/06_kalman_1d.py
  $IM/venv/bin/python interactive_math/check.py --drag interactive_math/robotics/        # all notebooks of a folder
  $IM/venv/bin/python interactive_math/check.py --drag --wasm interactive_math/          # everything

Checks for each notebook:
  script     `python NOTEBOOK.py` runs all cells without an error
  lint       `marimo check NOTEBOOK.py` finds nothing
  tests      pytest collects the test functions in the notebook: at least 3, all pass
  structure  recall_cards() gives at least 3 (question, answer) pairs; TangleLatex and the Feynman labels are there
  labels     no meta label such as "Plain words" (AUTHORING.md, section Writing)
  prose      the text of all mo.md(...) cells passes the STE linter: no sentence over 20 words
  drag       (--drag) in headless Chrome, open shadow roots included: no formula has a horizontal scrollbar,
             each draggable number and note lies inside its formula box, stage and widget (not clipped),
             each draggable number changes a Python output (text, plot, image) outside its widget,
             and the log of the marimo server shows no Python traceback and no RuntimeWarning.
             The screenshot ($IM/screens) shows the whole notebook, also below 4200 px.
  wasm       (--wasm) the single-file WASM export loads in headless Chrome and a drag changes an output;
             the page runs a copy of the notebook with the links of a page (site_links.py)
Exit status 1 if one check fails.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent              # interactive_math/
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import site_links  # noqa: E402  (interactive_math/site_links.py)

IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # large data, outside git
IM = pathlib.Path(os.environ.get("IM", IMV_DATA / "interactive_math"))
VENV_BIN = IM / "venv" / "bin"
PY = str(VENV_BIN / "python") if (VENV_BIN / "python").exists() else sys.executable
MARIMO = str(VENV_BIN / "marimo")
CHROME = pathlib.Path.home() / ".local/share/iris/chrome"
LINT = pathlib.Path.home() / ".agents/skills/writing-ste100/scripts/ste_lint.py"
SCREENS = IM / "screens"
SITE = HERE / "pages"                      # check.py --wasm writes here; not in git
MIN_TESTS = 3
FORBIDDEN = re.compile(r"(?i)plain words|plain language|plain-language|in one sentence|everyday words|"
                       r"in simple terms|simply put|in a nutshell|put simply")
REQUIRED_LABELS = ("**Analogy.**", "**Do.**", "**Observe.**", "**Teach back.**", "**Gap check.**")
# A marimo notebook defines its app on a line of its own. Other files can name "marimo.App(" in a string,
# as this file does, and they are no notebooks.
NOTEBOOK_LINE = re.compile(r"^app = marimo\.App\(", re.M)
# Lines of the marimo server log that show a Python error or a numeric problem in a cell. In `marimo run` mode,
# a cell that raises shows an empty output, so only the server log tells.
SERVER_PROBLEM = re.compile(r"Traceback|RuntimeWarning")


def notebooks(paths: list[str]) -> list[pathlib.Path]:
    found = []
    for p in map(pathlib.Path, paths):
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        for f in files:
            if f.name.startswith("_") or "pages" in f.parts or "__marimo__" in f.parts or "recall" in f.parts:
                continue
            if f.is_file() and NOTEBOOK_LINE.search(f.read_text(encoding="utf-8")):
                found.append(f.resolve())
    return found


def ok(flag: bool, detail: str = "") -> dict:
    return {"ok": bool(flag), "detail": detail}


def run(cmd: list[str], cwd: str | None = None, timeout: int = 900, env: dict | None = None):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
                          env=dict(os.environ, MPLBACKEND="Agg", **(env or {})))


def check_script(nb: pathlib.Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        p = run([PY, str(nb)], cwd=tmp)
    return ok(p.returncode == 0, (p.stderr or p.stdout)[-600:] if p.returncode else "exit 0")


def check_lint(nb: pathlib.Path) -> dict:
    p = run([MARIMO, "check", str(nb)])
    text = (p.stdout + p.stderr).strip()
    return ok(p.returncode == 0, text[-600:] if text else "no finding")


def check_tests(nb: pathlib.Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        p = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(nb)], cwd=tmp)
    last = (p.stdout.strip().splitlines() or [""])[-1]
    m = re.search(r"(\d+) passed", last)
    n = int(m.group(1)) if m else 0
    return ok(p.returncode == 0 and n >= MIN_TESTS and "failed" not in last and "error" not in last, last)


def load_module(nb: pathlib.Path):
    name = "im_" + hashlib.md5(str(nb).encode()).hexdigest()[:10]
    spec = importlib.util.spec_from_file_location(name, nb)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_structure(nb: pathlib.Path) -> dict:
    text = nb.read_text(encoding="utf-8")
    problems = []
    if "TangleLatex(" not in text:
        problems.append("no TangleLatex")
    problems += [f"missing {label}" for label in REQUIRED_LABELS if label not in text]
    try:
        cards = load_module(nb).recall_cards()
        good = [c for c in cards if isinstance(c, tuple) and len(c) == 2 and all(isinstance(s, str) and s.strip() for s in c)]
        if len(good) < 3 or len(good) != len(cards):
            problems.append(f"recall_cards(): {len(good)} valid of {len(cards)}")
    except Exception as error:  # noqa: BLE001
        problems.append(f"recall_cards() failed: {error!r}"[:200])
    return ok(not problems, "; ".join(problems) or "ok")


def check_labels(nb: pathlib.Path) -> dict:
    hits = sorted({m.group(0) for m in FORBIDDEN.finditer(nb.read_text(encoding="utf-8"))})
    return ok(not hits, ", ".join(hits) or "none")


def markdown_of(nb: pathlib.Path) -> str:
    """The text of all mo.md(...) calls. f-string fields become X."""
    parts = []
    for node in ast.walk(ast.parse(nb.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "md" and node.args:
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                parts.append(arg.value)
            elif isinstance(arg, ast.JoinedStr):
                parts.append("".join(v.value if isinstance(v, ast.Constant) else "X" for v in arg.values))
    # mo.md text is indented with its cell. Remove the indent, else the linter reads it as a code block and skips it.
    return "\n\n".join(textwrap.dedent(part) for part in parts)


def check_prose(nb: pathlib.Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        md = pathlib.Path(tmp) / f"{nb.stem}.md"
        md.write_text(markdown_of(nb), encoding="utf-8")
        p = run([sys.executable, str(LINT), str(md)])
    summary = (p.stderr.strip().splitlines() or [""])[-1]
    long = [l.split(": ", 1)[-1][:120] for l in p.stdout.splitlines() if "[long]" in l]
    return ok(p.returncode == 0, summary + ("; " + " | ".join(long[:3]) if long else ""))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# marimo mounts each anywidget (TangleLatex, ObservablePlot) and each marimo-tex formula in an open
# shadow root. document.querySelectorAll and cloneNode do not look into a shadow root. Thus both probes
# walk the page themselves, into every open shadow root and every same-origin iframe.
WALK_JS = """
  // Call visit(node) for each element and text node of the page. If visit returns false,
  // the walk skips the node and all nodes below it.
  const walk = (root, visit) => {
    const filter = {acceptNode: n => visit(n) === false ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT};
    const walker = (root.ownerDocument || root).createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, filter);
    for (let n = walker.nextNode(); n; n = walker.nextNode()) {
      if (n.nodeType !== Node.ELEMENT_NODE) continue;
      if (n.shadowRoot) walk(n.shadowRoot, visit);
      let frame = null;
      try { frame = n.localName === 'iframe' ? n.contentDocument : null; } catch (e) { frame = null; }
      if (frame) walk(frame, visit);
    }
  };
"""


# The argument `skip` is the dragged widget. Observable Plot makes new clip-path ids at each redraw,
# so the SVG hash ignores ids. Otherwise each redraw looks like a change.
OUTSIDE_JS = """(skip) => {""" + WALK_JS + """
  // What the page shows outside the dragged widget: all text, and a hash of each SVG and image.
  const hash = (s) => {
    let h = 0x811c9dc5;
    for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    return s.length + ':' + (h >>> 0).toString(16);
  };
  const parts = [];
  walk(document, (n) => {
    if (n === skip || /^(style|script|noscript|template)$/i.test(n.nodeName)) return false;
    if (n.nodeType === Node.TEXT_NODE) {
      if (n.data.trim()) parts.push(n.data.trim());
    } else if (n.localName === 'svg' && !n.parentElement?.closest('svg')) {
      parts.push('svg ' + hash(n.outerHTML.replace(/\\sid="[^"]*"/g, '').replace(/url\\(#[^)]*\\)/g, 'url(#)')
                                          .replace(/href="#[^"]*"/g, 'href="#"')));
    } else if (n.localName === 'img') {
      parts.push('img ' + hash(n.currentSrc || n.src || ''));
    }
  });
  return parts.join('\\n');
}"""


OVERFLOW_JS = """() => {""" + WALK_JS + """
  const widgets = [];
  walk(document, (n) => { if (n.classList?.contains('latex-tangle')) widgets.push(n); });
  // The box of what a number draws: its glyphs, rules and SVG parts. The box of a KaTeX wrapper
  // can be larger or smaller (termRect in wigglystuff latex-tangle.js).
  const drawn = (el) => {
    const range = el.ownerDocument.createRange();
    const rects = [];
    const texts = el.ownerDocument.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    for (let t = texts.nextNode(); t; t = texts.nextNode()) {
      if (!t.data.trim()) continue;
      range.selectNodeContents(t);
      rects.push(range.getBoundingClientRect());
    }
    el.querySelectorAll('svg, .frac-line, .rule, .hline').forEach(n => rects.push(n.getBoundingClientRect()));
    const d = rects.filter(r => r.width > 0 && r.height > 0);
    if (!d.length) return el.getBoundingClientRect();
    return {left: Math.min(...d.map(r => r.left)), top: Math.min(...d.map(r => r.top)),
            right: Math.max(...d.map(r => r.right)), bottom: Math.max(...d.map(r => r.bottom))};
  };
  // The visible area of a box that clips (overflow other than visible): its padding box on that axis.
  const clipOf = (box) => {
    const cs = getComputedStyle(box), r = box.getBoundingClientRect();
    const left = r.left + box.clientLeft, top = r.top + box.clientTop;
    return {left: cs.overflowX === 'visible' ? -Infinity : left,
            right: cs.overflowX === 'visible' ? Infinity : left + box.clientWidth,
            top: cs.overflowY === 'visible' ? -Infinity : top,
            bottom: cs.overflowY === 'visible' ? Infinity : top + box.clientHeight};
  };
  const outside = (r, b) => r.left < b.left - 1 || r.right > b.right + 1 || r.top < b.top - 1 || r.bottom > b.bottom + 1;
  const out = [];
  widgets.forEach((w, i) => {
    const stage = w.querySelector('.latex-tangle__stage') || w;
    const found = new Set();
    // 1. A formula wider than its box gets a horizontal scrollbar, and the box hides the rest.
    for (const box of [w, stage, ...stage.querySelectorAll('.latex-tangle__formula')]) {
      if (getComputedStyle(box).overflowX !== 'visible' && box.scrollWidth > box.clientWidth + 1)
        found.add(`formula ${box.scrollWidth - box.clientWidth} px wider than its box (horizontal scrollbar)`);
    }
    // 2. Each number and each note (label, arrow, tint) lies inside its stage, inside the widget,
    //    and inside each box between it and the stage that clips. A number must draw something.
    const items = [
      ...Array.from(stage.querySelectorAll('.katex-html [data-tangle-param]'), e => [e, `number ${e.dataset.tangleParam}`, drawn(e), true]),
      ...Array.from(stage.querySelectorAll('[data-annotation]'), e => [e, `note ${e.dataset.annotation}`, e.getBoundingClientRect(), false]),
    ];
    for (const [el, what, r, isNumber] of items) {
      const boxes = [stage.getBoundingClientRect(), w.getBoundingClientRect()];
      for (let a = el.parentElement; a && a !== stage; a = a.parentElement) {
        const cs = getComputedStyle(a);
        if (cs.overflowX !== 'visible' || cs.overflowY !== 'visible') boxes.push(clipOf(a));
      }
      const empty = isNumber && !(r.right - r.left > 0 && r.bottom - r.top > 0);
      if (empty || boxes.some(b => outside(r, b))) found.add(what);
    }
    found.forEach(f => out.push(`widget ${i}: ${f}`));
  });
  return out;
}"""


def drag_all(page, settle: float = 2.5) -> tuple[int, int, list[str]]:
    """Drag each draggable number of each formula. Return (changed, total, names that changed nothing)."""
    import hashlib as h
    widgets = page.locator(".latex-tangle")
    total = changed = 0
    dead = []
    for w in range(widgets.count()):
        widget = widgets.nth(w)
        names = widget.evaluate(
            "n => Array.from(new Set(Array.from(n.querySelectorAll('.katex-html [data-tangle-param]')).map(e => e.dataset.tangleParam)))")
        for name in names:
            total += 1
            el = widget.locator(f'.katex-html [data-tangle-param="{name}"]').first
            el.scroll_into_view_if_needed()
            moved = False
            for direction in (1, -1):
                # widget.evaluate gives the dragged widget to OUTSIDE_JS, which leaves it out.
                before = h.md5(widget.evaluate(OUTSIDE_JS).encode()).hexdigest()
                box = el.bounding_box()
                if not box:
                    break
                x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
                page.mouse.move(x, y)
                page.mouse.down()
                for k in range(1, 11):
                    page.mouse.move(x + direction * 6 * k, y)
                    time.sleep(0.03)
                page.mouse.up()
                time.sleep(settle)
                if h.md5(widget.evaluate(OUTSIDE_JS).encode()).hexdigest() != before:
                    moved = True
                    break
            changed += moved
            if not moved:
                dead.append(f"widget {w}: {name}")
    return changed, total, dead


def browser(playwright):
    return playwright.chromium.launch(headless=True, executable_path=str(CHROME))


# Height of the content. marimo scrolls inside its own container, so the page itself is never taller than the window.
CONTENT_HEIGHT_JS = """() => {
  let h = document.documentElement.scrollHeight;
  for (const el of document.querySelectorAll('*')) {
    const cs = getComputedStyle(el);
    if ((cs.overflowY === 'auto' || cs.overflowY === 'scroll') && el.scrollHeight > el.clientHeight + 10) {
      h = Math.max(h, el.scrollHeight);
    }
  }
  return h;
}"""


def full_screenshot(page, shot: pathlib.Path, width: int, height: int) -> None:
    """Screenshot of the whole notebook: the window grows to the content height, then returns to its size."""
    page.set_viewport_size({"width": width, "height": min(max(page.evaluate(CONTENT_HEIGHT_JS) + 300, height), 16000)})
    time.sleep(3)
    page.screenshot(path=str(shot), full_page=True)
    page.set_viewport_size({"width": width, "height": height})
    time.sleep(2)


def wait_ready(page, timeout: float) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if page.locator(".katex-html [data-tangle-param]").count() > 0:
            time.sleep(3)
            return True
        time.sleep(1)
    return False


def check_drag(nb: pathlib.Path) -> dict:
    from playwright.sync_api import sync_playwright
    port = free_port()
    log = tempfile.NamedTemporaryFile("w", prefix=f"marimo_{nb.stem}_", suffix=".log", delete=False)
    server = subprocess.Popen([MARIMO, "run", "--headless", "--host", "127.0.0.1", "--port", str(port), "--no-token", str(nb)],
                              stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, MPLBACKEND="Agg"))
    try:
        for _ in range(90):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        with sync_playwright() as p:
            b = browser(p)
            # A tall window renders every cell; the drags run at this size.
            page = b.new_page(viewport={"width": 1400, "height": 4200})
            errors = []
            page.on("console", lambda m: errors.append(m.text[:200]) if m.type == "error" else None)
            page.on("pageerror", lambda e: errors.append(str(e)[:200]))
            page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle", timeout=90000)
            if not wait_ready(page, 90):
                b.close()
                return ok(False, "no draggable number rendered")
            SCREENS.mkdir(parents=True, exist_ok=True)
            shot = SCREENS / f"{nb.parent.name}__{nb.stem}.png"
            full_screenshot(page, shot, 1400, 4200)
            clipped = page.evaluate(OVERFLOW_JS)
            changed, total, dead = drag_all(page)
            # Read the server log before the browser closes: the close itself adds nothing that counts.
            log_lines = pathlib.Path(log.name).read_text(errors="replace").splitlines()
            problems = [line for line in log_lines if SERVER_PROBLEM.search(line)]
            causes = [line.strip()[:200] for line in log_lines if re.match(r"\s*[\w.]+(Error|Exception|Warning)\b", line)]
            b.close()
        good = total > 0 and changed == total and not errors and not clipped and not problems
        detail = f"{changed}/{total} numbers change an output; console errors {len(errors)}; screenshot {shot}"
        if dead:
            detail += "; no effect: " + ", ".join(dead[:6])
        if clipped:
            detail += "; clipped (outside its formula box, stage or widget): " + ", ".join(clipped[:6])
        if errors:
            detail += "; first error: " + errors[0]
        if problems:
            detail += f"; server log: {len(problems)} lines with a traceback or RuntimeWarning"
            if causes:
                detail += ", first cause: " + causes[0]
        return ok(good, detail)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
        log.close()
        os.unlink(log.name)


def page_source(nb: pathlib.Path) -> tuple[str, list[str]]:
    """The source that the page of a notebook runs, and the links in it that a page cannot serve.

    A page is one HTML file without the repository around it. site_links.py gives the copy of the notebook
    for it: a link to another notebook of curriculum.json points to its page, a link to another file is text.
    """
    listed = [entry["path"] for entry in json.loads((HERE / "curriculum.json").read_text(encoding="utf-8"))["notebooks"]]
    text, _ = site_links.for_page(nb.read_text(encoding="utf-8"), nb.resolve().relative_to(REPO).as_posix(), listed)
    return text, site_links.repository_links(text)


def check_wasm(nb: pathlib.Path) -> dict:
    from playwright.sync_api import sync_playwright
    out = SITE / nb.parent.name / f"{nb.stem}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {"PATH": f"{VENV_BIN}:{os.environ.get('PATH', '')}"}
    source, left = page_source(nb)
    if left:
        return ok(False, "links that the page cannot serve: " + ", ".join(left[:3]))
    with tempfile.TemporaryDirectory(prefix="im_page_") as work:
        copy = pathlib.Path(work) / nb.parent.name / nb.name
        copy.parent.mkdir()
        copy.write_text(source, encoding="utf-8")
        p = run([MARIMO, "export", "html-wasm", "--single-file", "--mode", "run", f"{nb.parent.name}/{nb.name}",
                 "-o", str(out)], cwd=work, env=env)
    if p.returncode != 0 or not out.is_file():
        return ok(False, (p.stderr or p.stdout)[-400:])
    with sync_playwright() as pw:
        b = browser(pw)
        page = b.new_page(viewport={"width": 1400, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:200]))
        start = time.time()
        page.goto(f"file://{out}", timeout=120000)
        ready = wait_ready(page, 180)
        load_s = time.time() - start
        changed = total = 0
        if ready:
            changed, total, _ = drag_all(page, settle=4.0)
        b.close()
    return ok(ready and total > 0 and changed >= 1 and not errors,
              f"{out.relative_to(REPO)} {out.stat().st_size // 1024} KB; loaded in {load_s:.0f} s; {changed}/{total} numbers change an output"
              + (f"; error: {errors[0]}" if errors else ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("paths", nargs="+", help="notebooks or folders")
    parser.add_argument("--drag", action="store_true", help="drag each number in headless Chrome")
    parser.add_argument("--wasm", action="store_true", help="export single-file WASM HTML into interactive_math/_site/ and test it")
    parser.add_argument("--json", type=pathlib.Path, help="write the results as JSON")
    args = parser.parse_args()
    checks = [("script", check_script), ("lint", check_lint), ("tests", check_tests), ("structure", check_structure),
              ("labels", check_labels), ("prose", check_prose)]
    if args.drag:
        checks.append(("drag", check_drag))
    if args.wasm:
        checks.append(("wasm", check_wasm))
    results, failed = {}, False
    for nb in notebooks(args.paths):
        rel = str(nb.relative_to(REPO))
        results[rel] = {}
        for name, fn in checks:
            try:
                r = fn(nb)
            except Exception as error:  # noqa: BLE001
                r = ok(False, f"{type(error).__name__}: {error}"[:400])
            results[rel][name] = r
            failed |= not r["ok"]
            print(f"{'PASS' if r['ok'] else 'FAIL'}  {rel:55} {name:9} {r['detail']}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")
    if not results:
        sys.exit("no marimo notebook found")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
