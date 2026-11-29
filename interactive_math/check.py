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
  drag       (--drag) in headless Chrome, each draggable number sits inside its formula box (not clipped)
             and changes a Python output outside its formula
  wasm       (--wasm) the single-file WASM export loads in headless Chrome and a drag changes an output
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
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent              # interactive_math/
REPO = HERE.parent
IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # large data, outside git
IM = pathlib.Path(os.environ.get("IM", IMV_DATA / "interactive_math"))
VENV_BIN = IM / "venv" / "bin"
PY = str(VENV_BIN / "python") if (VENV_BIN / "python").exists() else sys.executable
MARIMO = str(VENV_BIN / "marimo")
CHROME = pathlib.Path.home() / ".local/share/iris/chrome"
LINT = pathlib.Path.home() / ".agents/skills/writing-ste100/scripts/ste_lint.py"
SCREENS = IM / "screens"
SITE = HERE / "_site"
MIN_TESTS = 3
FORBIDDEN = re.compile(r"(?i)plain words|plain language|plain-language|in one sentence|everyday words|"
                       r"in simple terms|simply put|in a nutshell|put simply")
REQUIRED_LABELS = ("**Analogy.**", "**Do.**", "**Observe.**", "**Teach back.**", "**Gap check.**")


def notebooks(paths: list[str]) -> list[pathlib.Path]:
    found = []
    for p in map(pathlib.Path, paths):
        files = sorted(p.rglob("*.py")) if p.is_dir() else [p]
        for f in files:
            if f.name.startswith("_") or "_site" in f.parts or "__marimo__" in f.parts or "recall" in f.parts:
                continue
            if f.is_file() and "marimo.App(" in f.read_text(encoding="utf-8"):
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
    return "\n\n".join(parts)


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


OUTSIDE_JS = """() => {
  const body = document.body.cloneNode(true);
  body.querySelectorAll('.latex-tangle').forEach(n => n.remove());
  const svgs = Array.from(body.querySelectorAll('svg')).map(s => s.outerHTML).join('');
  const imgs = Array.from(body.querySelectorAll('img')).map(i => i.src.length + ':' + i.src.slice(-64)).join('');
  return body.innerText + '|' + svgs + '|' + imgs;
}"""


OVERFLOW_JS = """() => {
  const out = [];
  document.querySelectorAll('.latex-tangle').forEach((w, i) => {
    const box = (w.querySelector('.latex-tangle__stage') || w).getBoundingClientRect();
    w.querySelectorAll('.katex-html [data-tangle-param]').forEach(e => {
      const r = e.getBoundingClientRect();
      if (r.width === 0 || r.right > box.right + 1 || r.left < box.left - 1)
        out.push(`widget ${i}: ${e.dataset.tangleParam}`);
    });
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
        names = widgets.nth(w).evaluate(
            "n => Array.from(new Set(Array.from(n.querySelectorAll('.katex-html [data-tangle-param]')).map(e => e.dataset.tangleParam)))")
        for name in names:
            total += 1
            el = widgets.nth(w).locator(f'.katex-html [data-tangle-param="{name}"]').first
            el.scroll_into_view_if_needed()
            moved = False
            for direction in (1, -1):
                before = h.md5(page.evaluate(OUTSIDE_JS).encode()).hexdigest()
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
                if h.md5(page.evaluate(OUTSIDE_JS).encode()).hexdigest() != before:
                    moved = True
                    break
            changed += moved
            if not moved:
                dead.append(f"widget {w}: {name}")
    return changed, total, dead


def browser(playwright):
    return playwright.chromium.launch(headless=True, executable_path=str(CHROME))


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
    server = subprocess.Popen([MARIMO, "run", "--headless", "--host", "127.0.0.1", "--port", str(port), "--no-token", str(nb)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=dict(os.environ, MPLBACKEND="Agg"))
    try:
        for _ in range(90):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2).status == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        with sync_playwright() as p:
            b = browser(p)
            # A tall window renders the whole notebook, so one screenshot shows every cell.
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
            page.screenshot(path=str(shot), full_page=True)
            clipped = page.evaluate(OVERFLOW_JS)
            changed, total, dead = drag_all(page)
            b.close()
        good = total > 0 and changed == total and not errors and not clipped
        detail = f"{changed}/{total} numbers change an output; console errors {len(errors)}; screenshot {shot}"
        if dead:
            detail += "; no effect: " + ", ".join(dead[:6])
        if clipped:
            detail += "; outside its formula box (clipped): " + ", ".join(clipped[:6])
        if errors:
            detail += "; first error: " + errors[0]
        return ok(good, detail)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def check_wasm(nb: pathlib.Path) -> dict:
    from playwright.sync_api import sync_playwright
    out = SITE / nb.parent.name / f"{nb.stem}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = {"PATH": f"{VENV_BIN}:{os.environ.get('PATH', '')}"}
    p = run([MARIMO, "export", "html-wasm", "--single-file", "--mode", "run", str(nb), "-o", str(out)], env=env)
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
