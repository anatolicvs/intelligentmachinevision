#!/usr/bin/env python3
"""Back up training checkpoints and datasets to public Hugging Face repositories, behind a license gate and a leak gate.

A registry (TOML) lists each item: a checkpoint folder or a dataset folder below $IMV_DATA, the Hub repository it goes
to, and every input with its license. The tool builds a card for each item, checks it, and uploads the files.

    python tools/hf_backup.py inventory [--out FILE.md]       # candidate folders below $IMV_DATA, with registry status
    python tools/hf_backup.py plan                            # each item: gate, size, files new since the last push
    python tools/hf_backup.py push ITEM [ITEM ...] [--dry-run]
    python tools/hf_backup.py push --all-approved [--dry-run]
    python tools/hf_backup.py push --match PATH               # the items whose folder lies in PATH (hook of a job)
    python tools/hf_backup.py watch --match PATH --job ID     # push again after each new checkpoint until job ID ends
    python tools/hf_backup.py ledger                          # what went to the Hub, when, and how many bytes
    python tools/hf_backup.py verify FOLDER [--partial]       # check a downloaded repository against its backup.json

Files and settings:

| Name | Default | Content |
|---|---|---|
| `--registry`, `HF_BACKUP_REGISTRY` | `$IMV_DATA/hf_backup/items.toml` | The items (format: `tools/hf_backup.example.toml`). |
| ledger | `$IMV_DATA/hf_backup/ledger.json` | SHA-256, size and time of each pushed file; a push skips an item without changes. |
| stage | `$IMV_DATA/hf_backup/stage/ITEM/` | Hard links to the files, plus the card. The upload reads this folder. |
| `HF_TOKEN` | none | Write token of the Hub account. Read from the environment only; the tool never prints it. |

The license gate passes an item when every input carries a license that allows public redistribution (own work,
Apache-2.0, MIT, BSD, CC0, CC BY, CC BY-SA, public domain). Gemma Terms of Use pass with the notice files the terms ask
for. Every other license, a missing license and a non-commercial or gated license block the item. The leak gate scans
the card and every text file of the upload for internal paths, host names, user names and tokens; the internal
patterns come from tools/public_export.py when it and its private rule file exist.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fnmatch
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import tomllib

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
PUBLIC_REPO = "https://github.com/anatolicvs/intelligentmachinevision"
GEMMA_NOTICE = "Gemma is provided under and subject to the Gemma Terms of Use found at ai.google.dev/gemma/terms"
GEMMA_LICENSE_FILE = ROOT / "third_party" / "openpi" / "LICENSE_GEMMA.txt"
TEXT_SUFFIXES = {".json", ".jsonl", ".yaml", ".yml", ".toml", ".txt", ".md", ".csv", ".tsv", ".py", ".sh", ".cfg", ".ini"}
TEXT_SCAN_MAX = 64 * 2**20   # text files above this size are scanned in their first 64 MiB only
ORBAX_TMP = re.compile(r"\.orbax-checkpoint-tmp-\d+$")

# --------------------------------------------------------------------------------------------- license gate

# Licenses that allow public redistribution of a derivative. Keys are lower case SPDX ids or short names.
OPEN = {
    "own": "own work (Apache-2.0)", "apache-2.0": "Apache-2.0", "mit": "MIT", "mit-0": "MIT-0",
    "bsd-2-clause": "BSD-2-Clause", "bsd-3-clause": "BSD-3-Clause", "bsd": "BSD", "isc": "ISC",
    "cc0-1.0": "CC0 1.0", "cc-by-4.0": "CC BY 4.0", "cc-by-3.0": "CC BY 3.0", "cc-by-sa-4.0": "CC BY-SA 4.0",
    "cc-by-sa-3.0": "CC BY-SA 3.0", "public-domain": "public domain", "zlib": "zlib", "unlicense": "Unlicense",
}
ATTRIBUTION = {"cc-by-4.0", "cc-by-3.0", "cc-by-sa-4.0", "cc-by-sa-3.0"}
SHARE_ALIKE = {"cc-by-sa-4.0", "cc-by-sa-3.0"}
NOTICE = {"gemma": "Gemma Terms of Use"}   # redistribution allowed with the notice files of the terms

# Licenses that allow public redistribution only under their own terms: name, license of the card, limit on the use.
# An item with such an input must carry the license text (an extra file with terms = "ID") and the license of the card.
TERMS = {
    "nvidia-oneway-noncommercial": ("NVIDIA OneWay Noncommercial License", "other", "research or evaluation only"),
    "nvidia-source-code-radio": ("NVIDIA Source Code License for RADIO", "other", "research or evaluation only"),
    "nvidia-open-model": ("NVIDIA Open Model License", "other", ""),
    "cc-by-nc-4.0": ("CC BY-NC 4.0", "cc-by-nc-4.0", "non-commercial use only"),
    "cc-by-nc-sa-4.0": ("CC BY-NC-SA 4.0", "cc-by-nc-sa-4.0", "non-commercial use only"),
}


@dataclasses.dataclass
class Gate:
    state: str                      # public_ok, public_with_notice or blocked
    reasons: list[str]
    notices: list[str]              # e.g. ["gemma"]
    attribution: list[str]          # inputs whose license asks for attribution


def license_gate(item: dict) -> Gate:
    """Decide from the inputs of an item whether it may go public. The declared gate can only make it stricter."""
    reasons, notices, attribution = [], [], []
    inputs = item.get("inputs", [])
    if not inputs:
        reasons.append("no inputs listed: the license of the item is unknown")
    for inp in inputs:
        lic = str(inp.get("license", "")).strip().lower()
        name = inp.get("name", "?")
        if lic in OPEN:
            if lic in ATTRIBUTION:
                attribution.append(name)
            if lic in SHARE_ALIKE and item.get("license", "") not in SHARE_ALIKE:
                reasons.append(f"{name}: {OPEN[lic]} asks the derivative to carry the same license")
        elif lic in NOTICE:
            notices.append(lic)
        elif lic in TERMS:
            full, card_lic, _ = TERMS[lic]
            notices.append(lic)
            if item.get("license") != card_lic:
                reasons.append(f"{name}: {full} asks for the card license '{card_lic}'")
            if card_lic == "other" and not item.get("license_name"):
                reasons.append(f"{name}: {full} needs a license_name on the card")
            if not any(e.get("terms") == lic for e in item.get("extra_files", [])):
                reasons.append(f"{name}: {full} asks for a copy of its text in the repository")
            if lic in ("cc-by-nc-4.0", "cc-by-nc-sa-4.0"):
                attribution.append(name)
        elif not lic or lic in {"unknown", "none", "no-license"}:
            reasons.append(f"{name}: no license stated")
        else:
            reasons.append(f"{name}: license '{inp.get('license')}' does not allow public redistribution here")
    declared = str(item.get("gate", "")).strip()
    if declared == "blocked":
        reasons.append(item.get("reason") or "marked blocked in the registry")
    if reasons:
        return Gate("blocked", reasons, sorted(set(notices)), attribution)
    if notices:
        return Gate("public_with_notice", [], sorted(set(notices)), attribution)
    return Gate("public_ok", [], [], attribution)


# --------------------------------------------------------------------------------------------- leak gate


GENERIC_PATTERNS = [
    r"(?<![\w$.{])/home/[a-z][a-z0-9_-]+/",
    r"\bhf_[A-Za-z0-9]{30,}",
    r"\bghp_[A-Za-z0-9]{30,}",
    r"\bgithub_pat_[A-Za-z0-9_]{30,}",
    r"\bsk-(?:ant-)?[A-Za-z0-9_-]{32,}",
    r"\bAKIA[0-9A-Z]{16}\b",
    r"-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----",
    r"\buid=\d{3,}",
]


VOCAB_LINE = re.compile(r'^(\s*"(?:[^"\\]|\\.)*"): \d+,?$')


@dataclasses.dataclass
class LeakRules:
    patterns: list[re.Pattern]
    replace: list[tuple[str, str]]
    host_re: re.Pattern | None = None
    host_salt: bytes = b""
    private: bool = False

    def scrub(self, text: str) -> tuple[str, int]:
        """Rewrite internal paths and host names as public_export fix-data does."""
        count = 0
        for old, new in self.replace:
            count += text.count(old)
            text = text.replace(old, new)
        if self.host_re is not None:
            def pseud(m: re.Match) -> str:
                import hmac
                short = m.group(0).lower().split(".")[0]
                return "node-" + hmac.new(self.host_salt, short.encode(), hashlib.sha256).hexdigest()[:4]
            text, n = self.host_re.subn(pseud, text)
            count += n
        return text, count

    def findings(self, name: str, text: str) -> list[str]:
        out = []
        vocab = pathlib.PurePosixPath(name).name == "tokenizer.json"
        for number, line in enumerate(text.splitlines(), 1):
            if vocab:  # a vocabulary line '"token": 123,': the id is a counter, so only the token text is checked
                line = VOCAB_LINE.sub(r"\1", line)
            for rx in self.patterns:
                if rx.search(line):
                    out.append(f"{name}:{number}: [{rx.pattern[:40]}]")
        return out


def load_leak_rules() -> LeakRules:
    """The patterns of tools/public_export.py with its private rule file; the generic patterns when they are absent."""
    try:
        sys.path.insert(0, str(HERE))
        import public_export as pe  # noqa: PLC0415  (internal tool, absent in the public copy)
        rules = pe.load_rules(require_private=False)
        return LeakRules(list(rules.patterns), list(rules.data_replace), rules.host_re, rules.host_salt, rules.has_private)
    except Exception:  # noqa: BLE001
        return LeakRules([re.compile(p) for p in GENERIC_PATTERNS], [])


def is_text_file(path: pathlib.Path) -> bool:
    if path.suffix.lower() in TEXT_SUFFIXES or path.name.startswith("_") and path.stat().st_size < TEXT_SCAN_MAX:
        try:
            with path.open("rb") as handle:
                return b"\0" not in handle.read(8192)
        except OSError:
            return False
    return False


# --------------------------------------------------------------------------------------------- registry


def imv_data() -> pathlib.Path:
    return pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()


def resolve(path: str) -> pathlib.Path:
    path = path.replace("$IMV_DATA", str(imv_data())).replace("${IMV_DATA}", str(imv_data()))
    p = pathlib.Path(path).expanduser()
    return p if p.is_absolute() else imv_data() / p


def public_path(path: pathlib.Path) -> str:
    """A path as a public reader sees it: below $IMV_DATA, never absolute."""
    try:
        return "$IMV_DATA/" + str(path.resolve().relative_to(imv_data().resolve()))
    except ValueError:
        return path.name


def load_registry(path: pathlib.Path) -> dict[str, dict]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", {})
    for key, item in items.items():
        item["id"] = key
        for field in ("kind", "repo", "path"):
            if field not in item:
                raise SystemExit(f"[hf_backup] item {key}: field '{field}' is missing")
        if item["kind"] not in ("model", "dataset"):
            raise SystemExit(f"[hf_backup] item {key}: kind must be model or dataset")
    return items


# --------------------------------------------------------------------------------------------- file selection


def finished_steps(run: pathlib.Path, require: str | None) -> list[pathlib.Path]:
    """Step folders (digits only) of one run, oldest first. A save cut short has another name or lacks `require`."""
    steps = [p for p in run.iterdir() if p.is_dir() and p.name.isdigit() and (not require or (p / require).exists())]
    return sorted(steps, key=lambda p: int(p.name))


def walk_files(base: pathlib.Path) -> list[pathlib.Path]:
    """Every file below base. A linked folder counts when its target lies outside base; inside, it is only a shortcut."""
    top, files = base.resolve(), []
    for folder, dirs, names in os.walk(base, followlinks=True):
        here = pathlib.Path(folder)
        dirs[:] = [d for d in dirs if not (here / d).is_symlink() or not (
            (target := (here / d).resolve()).is_relative_to(top) or top.is_relative_to(target))]
        files += [here / n for n in names]
    return sorted(files)


def select_files(item: dict) -> list[tuple[pathlib.Path, str]]:
    """(source file, path in the repository) for each file of the item."""
    root = resolve(item["path"])
    if not root.is_dir():
        return []
    include = item.get("include", ["**"])
    exclude = [*item.get("exclude", []), "**/.cache/**", "**/__pycache__/**"]
    runs = item.get("runs")          # glob of run folders: keep only their latest finished step
    bases: list[tuple[pathlib.Path, str]] = []
    if runs:
        for run in sorted(p for p in root.glob(runs) if p.is_dir()):
            steps = finished_steps(run, item.get("require_file", "_CHECKPOINT_METADATA"))
            keep = steps[-int(item.get("keep_last", 1)):] if steps else []
            bases += [(s, str(s.relative_to(root))) for s in keep]
    else:
        bases = [(root, "")]
    out = []
    for base, prefix in bases:
        for path in walk_files(base):
            if not path.is_file() or any(ORBAX_TMP.search(part) for part in path.parts):
                continue
            rel = str(path.relative_to(root))
            inner = str(path.relative_to(base))
            if not any(fnmatch.fnmatch(inner, g) or fnmatch.fnmatch(rel, g) for g in include):
                continue
            if any(fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(inner, g) for g in exclude):
                continue
            out.append((path, rel))
    for extra in item.get("extra_files", []):
        src = pathlib.Path(extra["src"].replace("repo:", str(ROOT) + "/")) if extra["src"].startswith("repo:") \
            else resolve(extra["src"])
        if src.is_file():
            out.append((src, extra["dst"]))
    return out


# --------------------------------------------------------------------------------------------- ledger


def sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


class Ledger:
    def __init__(self, path: pathlib.Path):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {"items": {}}

    def entry(self, item_id: str) -> dict:
        return self.data["items"].setdefault(item_id, {"files": {}, "pushes": []})

    def fingerprint(self, item_id: str, rel: str, path: pathlib.Path) -> dict:
        """Size, mtime and SHA-256 of a file; the hash is reused when size and mtime did not change."""
        st = path.stat()
        old = self.data["items"].get(item_id, {}).get("files", {}).get(rel)
        if old and old["size"] == st.st_size and old["mtime_ns"] == st.st_mtime_ns:
            return old
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha256(path)}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1) + "\n")
        tmp.replace(self.path)


# --------------------------------------------------------------------------------------------- card


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return str(n)


def card_license(item: dict, gate: Gate) -> str:
    if item.get("license"):
        return item["license"]
    if "gemma" in gate.notices:
        return "gemma"
    return "apache-2.0" if item["kind"] == "model" else "cc-by-4.0" if gate.attribution else "apache-2.0"


def card(item: dict, gate: Gate, files: list[tuple[str, int]]) -> str:
    """The README.md of the Hub repository: what it is, how it was made, licenses, how to load and resume."""
    lic = card_license(item, gate)
    tags = item.get("tags", [])
    front = ["---", f"license: {lic}"]
    if lic == "other":
        front += [f"license_name: {item['license_name']}"] if item.get("license_name") else []
        front += [f"license_link: {item['license_link']}"] if item.get("license_link") else []
    if item["kind"] == "model":
        front += [f"library_name: {item['library']}"] if item.get("library") else []
        front += [f"pipeline_tag: {item['pipeline_tag']}"] if item.get("pipeline_tag") else []
    if item.get("datasets"):
        front += ["datasets:"] + [f"- {d}" for d in item["datasets"]]
    if tags:
        front += ["tags:"] + [f"- {t}" for t in tags]
    front.append("---")
    total = sum(size for _, size in files)
    state = item.get("state", "finished")
    lines = [*front, "", f"# {item.get('title', item['repo'].split('/')[-1])}", ""]
    if item.get("summary"):
        lines += [item["summary"].strip(), ""]
    lines += ["## What is in it", ""]
    if item.get("contents"):
        lines += [item["contents"].strip(), ""]
    tops: dict[str, list[int]] = {}
    for rel, size in files:
        top = "/".join(rel.split("/")[:2]) if "/" in rel else rel
        tops.setdefault(top, [0, 0])
        tops[top][0] += 1
        tops[top][1] += size
    lines += ["| Path | Files | Size |", "|---|---|---|"]
    lines += [f"| `{k}` | {v[0]} | {human(v[1])} |" for k, v in sorted(tops.items())]
    lines += ["", f"In all: {len(files)} files, {human(total)}. `backup.json` lists the SHA-256 of each file.", ""]
    lines += ["## How it was made", ""]
    made = item.get("made", "").strip()
    if made:
        lines += [made, ""]
    rows = []
    if item.get("code"):
        rows.append(f"| Code | [`{item['code']}`]({PUBLIC_REPO}/tree/main/{item['code']}) |")
    if item.get("config"):
        rows.append(f"| Config | `{item['config']}` |")
    if item.get("job"):
        rows.append(f"| Slurm job | {item['job']} |")
    rows.append(f"| Run state | {state} |")
    lines += ["| Item | Value |", "|---|---|", *rows, ""]
    if item.get("load"):
        lines += ["## How to use it", "", item["load"].strip(), ""]
    if state != "finished" and item.get("resume"):
        lines += ["## Resume the training", "", item["resume"].strip(), ""]
    lines += ["## Licenses of the inputs", "", "| Input | License | Source |", "|---|---|---|"]
    for inp in item.get("inputs", []):
        lic_id = str(inp.get("license", "")).lower()
        lic_name = OPEN.get(lic_id) or NOTICE.get(lic_id) or TERMS.get(lic_id, ("",))[0] or inp.get("license", "")
        src = f"<{inp['url']}>" if inp.get("url") else inp.get("source", "")
        lines.append(f"| {inp.get('name', '')} | {lic_name} | {src} |")
    lines.append("")
    if gate.attribution:
        lines += ["Attribution: " + "; ".join(inp.get("attribution", inp["name"]) for inp in item["inputs"]
                                               if inp.get("name") in gate.attribution) + ".", ""]
    if "gemma" in gate.notices:
        lines += ["## Gemma Terms of Use", "",
                  "These weights are a Model Derivative of Gemma: the base model builds on PaliGemma, and we changed "
                  "the weights by fine-tuning. They are distributed under the "
                  "[Gemma Terms of Use](https://ai.google.dev/gemma/terms); a copy is in `LICENSE_GEMMA.txt`, and "
                  "`NOTICE` holds the notice that the terms ask for. Your use is subject to the use restrictions of "
                  "Section 3.2 of the terms, which include the "
                  "[Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Pass these "
                  "restrictions on to anyone you give the weights to.", ""]
    terms = [n for n in gate.notices if n in TERMS]
    if terms:
        lines += ["## Terms of use", "", "This repository is a derivative of the inputs below and follows their "
                  "terms. The texts are in `licenses/`. Pass the terms on to anyone you give the files to.", ""]
        lines += [f"- {TERMS[n][0]}" + (f": {TERMS[n][2]}." if TERMS[n][2] else ".") for n in terms] + [""]
    if item.get("limits"):
        lines += ["## Limits", "", item["limits"].strip(), ""]
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------- stage and push


@dataclasses.dataclass
class Plan:
    item: dict
    gate: Gate
    files: list[tuple[pathlib.Path, str]]
    prints: dict[str, dict]
    new: list[str]
    leaks: list[str]
    scrubbed: dict[str, str]


def make_plan(item: dict, ledger: Ledger, rules: LeakRules, hash_files: bool = True) -> Plan:
    gate = license_gate(item)
    files = select_files(item)
    prints, new, leaks, scrubbed = {}, [], [], {}
    old = ledger.data["items"].get(item["id"], {}).get("files", {})
    for path, rel in files:
        if hash_files:
            fp = ledger.fingerprint(item["id"], rel, path)
        else:
            st = path.stat()
            fp = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": old.get(rel, {}).get("sha256", "")}
        prints[rel] = fp
        if old.get(rel, {}).get("sha256") != fp["sha256"] or not fp["sha256"]:
            new.append(rel)
        if is_text_file(path):
            with path.open("rb") as handle:
                text = handle.read(TEXT_SCAN_MAX).decode("utf-8", "replace")
            found = rules.findings(rel, text)
            if found:
                fixed, n = rules.scrub(text)
                if n and not rules.findings(rel, fixed):
                    scrubbed[rel] = fixed
                else:
                    leaks += found
    return Plan(item, gate, files, prints, new, leaks, scrubbed)


def link_or_copy(src: pathlib.Path, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    try:
        os.link(src, dest)       # same file system: no extra space
    except OSError:
        os.symlink(src.resolve(), dest)   # another file system: never copy gigabytes; the upload follows the link


def uploaded_print(out: pathlib.Path, rel: str, fp: dict, scrubbed: bool) -> dict:
    """Size and SHA-256 of the file as it goes to the Hub: a scrubbed text file differs from its local source."""
    if not scrubbed:
        return {"size": fp["size"], "sha256": fp["sha256"]}
    path = out / rel
    return {"size": path.stat().st_size, "sha256": sha256(path)}


def stage(plan: Plan, stage_root: pathlib.Path, rules: LeakRules) -> pathlib.Path:
    """Build the upload folder: hard links, scrubbed copies of text files, card, notice files, backup.json."""
    item = plan.item
    out = stage_root / item["id"]
    keep = {".cache"}
    wanted = {rel for _, rel in plan.files}
    for path in sorted(out.rglob("*"), reverse=True) if out.exists() else []:
        rel = str(path.relative_to(out))
        if rel.split("/")[0] in keep:
            continue
        if path.is_file() and rel not in wanted:
            path.unlink()
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    for src, rel in plan.files:
        dest = out / rel
        if rel in plan.scrubbed:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest.unlink()
            dest.write_text(plan.scrubbed[rel], encoding="utf-8")
        elif not (dest.exists() and os.path.samefile(src, dest)):
            link_or_copy(src, dest)
    sizes = [(rel, plan.prints[rel]["size"]) for _, rel in plan.files]
    text = card(item, plan.gate, sizes)
    (out / "README.md").write_text(text, encoding="utf-8")
    if "gemma" in plan.gate.notices:
        shutil.copy2(GEMMA_LICENSE_FILE, out / "LICENSE_GEMMA.txt")
        (out / "NOTICE").write_text(GEMMA_NOTICE + "\n\n" + item.get("notice_text", "").strip() + "\n", encoding="utf-8")
    elif any(n in TERMS for n in plan.gate.notices) and item.get("notice_text"):
        (out / "NOTICE").write_text(item["notice_text"].strip() + "\n", encoding="utf-8")
    manifest = {"item": item["id"], "repo": item["repo"], "kind": item["kind"], "state": item.get("state", "finished"),
                "source": public_path(resolve(item["path"])), "made": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "files": {rel: uploaded_print(out, rel, fp, rel in plan.scrubbed) for rel, fp in sorted(plan.prints.items())}}
    (out / "backup.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    leaks = []
    for name in ("README.md", "NOTICE", "backup.json"):
        if (out / name).exists():
            leaks += rules.findings(name, (out / name).read_text(encoding="utf-8"))
    if leaks:
        raise SystemExit(f"[hf_backup] {item['id']}: leak gate refuses the card: {leaks[:5]}")
    return out


def hub_api():
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("[hf_backup] HF_TOKEN is not set: source your token file first (the tool never prints it)")
    from huggingface_hub import HfApi  # noqa: PLC0415
    return HfApi()


def upload_folder(api, repo: str, folder: pathlib.Path, repo_type: str, workers: int, message: str) -> None:
    """Upload a staged folder. huggingface_hub < 1.0 has upload_large_folder; from 1.0 on, upload_folder splits a big
    folder into several commits and resumes an interrupted upload, and upload_large_folder is gone."""
    if hasattr(api, "upload_large_folder"):
        api.upload_large_folder(repo_id=repo, folder_path=str(folder), repo_type=repo_type, num_workers=workers,
                                print_report=False)
    else:
        api.upload_folder(repo_id=repo, folder_path=str(folder), repo_type=repo_type, commit_message=message,
                          ignore_patterns=[".cache/**"])


def push(item: dict, ledger: Ledger, rules: LeakRules, stage_root: pathlib.Path, dry_run: bool, workers: int) -> int:
    """Push one item. Returns the bytes of the files that were new or changed (0 when nothing changed)."""
    plan = make_plan(item, ledger, rules)
    tag = f"[hf_backup] {item['id']} -> {item['repo']}"
    if plan.gate.state == "blocked":
        print(f"{tag}: BLOCKED, not uploaded: {'; '.join(plan.gate.reasons)}")
        return 0
    if plan.leaks:
        print(f"{tag}: REFUSED by the leak gate: {plan.leaks[:5]}")
        return 0
    if not plan.files:
        print(f"{tag}: no files found")
        return 0
    entry = ledger.data["items"].get(item["id"], {})
    card_hash = hashlib.sha256(card(item, plan.gate, [(r, plan.prints[r]["size"]) for _, r in plan.files]).encode()).hexdigest()
    gone = sorted(set(entry.get("files", {})) - set(plan.prints))
    if not plan.new and not gone and entry.get("card_sha256") == card_hash:
        print(f"{tag}: up to date ({len(plan.files)} files)")
        return 0
    new_bytes = sum(plan.prints[r]["size"] for r in plan.new)
    print(f"{tag}: {plan.gate.state}, {len(plan.files)} files, {len(plan.new)} new or changed ({human(new_bytes)}), "
          f"{len(gone)} to remove, {len(plan.scrubbed)} text files scrubbed")
    if dry_run:
        return 0
    folder = stage(plan, stage_root, rules)
    api = hub_api()
    repo_type = "model" if item["kind"] == "model" else "dataset"
    api.create_repo(item["repo"], repo_type=repo_type, private=False, exist_ok=True)
    info = api.repo_info(item["repo"], repo_type=repo_type)
    if info.private:
        print(f"{tag}: the repository exists and is private; it stays private (change it on the Hub)")
    start = time.time()
    upload_folder(api, item["repo"], folder, repo_type, workers, f"Backup of {item['id']}")
    if gone:
        from huggingface_hub import CommitOperationDelete  # noqa: PLC0415
        api.create_commit(item["repo"], repo_type=repo_type, commit_message="Remove files that the backup no longer holds",
                          operations=[CommitOperationDelete(path_in_repo=r) for r in gone])
    led = ledger.entry(item["id"])
    led.update({"repo": item["repo"], "kind": item["kind"], "files": plan.prints, "card_sha256": card_hash,
                "gate": plan.gate.state})
    led["pushes"].append({"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "new_files": len(plan.new),
                          "new_bytes": new_bytes, "removed": len(gone), "seconds": round(time.time() - start, 1)})
    ledger.save()
    url = f"https://huggingface.co/{'datasets/' if repo_type == 'dataset' else ''}{item['repo']}"
    print(f"{tag}: pushed {human(new_bytes)} in {time.time() - start:.0f} s: {url}")
    return new_bytes


# --------------------------------------------------------------------------------------------- verify a download


def verify_folder(folder: pathlib.Path, partial: bool = False) -> tuple[int, list[str]]:
    """Check a downloaded Hub folder against its backup.json: (files checked, problems).

    partial=True accepts files that are missing (a download with --include); a present file must always match.
    """
    manifest = json.loads((folder / "backup.json").read_text(encoding="utf-8"))
    problems, checked = [], 0
    for rel, fp in sorted(manifest["files"].items()):
        path = folder / rel
        if not path.is_file():
            if not partial:
                problems.append(f"missing: {rel}")
            continue
        checked += 1
        if path.stat().st_size != fp["size"] or sha256(path) != fp["sha256"]:
            problems.append(f"differs: {rel}")
    return checked, problems


# --------------------------------------------------------------------------------------------- inventory


CKPT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".msgpack", ".bin", ".onnx", ".zip", ".pkl", ".npz", ".h5", ".keras"}
SKIP_DIRS = {"venv", ".venv", "uv_cache", "hf_home", "site-packages", "containers", "pixi", "uv_python", "node_modules",
             ".git", "cache", "__pycache__", "toolenv", "libero_venv", "tensorboard", "hf_staging", "kaggle_staging",
             "hf_backup", "wp_cache", "jax_cache", "warp_cache", "torch_home", "ffmpeg7", "envs", ".pixi", "conda"}


def inventory(registry: dict[str, dict], top: pathlib.Path, max_depth: int = 6) -> list[dict]:
    """Folders below `top` that hold checkpoint-like files, orbax steps or LeRobot datasets, with their size."""
    found: dict[pathlib.Path, dict] = {}
    covered = {resolve(i["path"]).resolve(): k for k, i in registry.items()}

    def walk(d: pathlib.Path, depth: int) -> None:
        try:
            entries = list(os.scandir(d))
        except OSError:
            return
        names = {e.name for e in entries}
        kind = None
        if {"meta", "data"} <= names and (d / "meta" / "info.json").exists():
            kind = "dataset (LeRobot)"
        elif "_CHECKPOINT_METADATA" in names:
            kind = "checkpoint (orbax step)"
            d = d.parent
        else:
            ck = [e for e in entries if e.is_file(follow_symlinks=False) and pathlib.Path(e.name).suffix in CKPT_SUFFIXES]
            if ck:
                kind = "checkpoint files"
        if kind:
            rec = found.setdefault(d, {"path": d, "kind": kind})
            if kind.startswith("dataset") or kind.startswith("checkpoint (orbax"):
                return
        if depth >= max_depth:
            return
        for e in entries:
            if e.is_dir(follow_symlinks=False) and e.name not in SKIP_DIRS and not e.name.startswith("."):
                walk(pathlib.Path(e.path), depth + 1)

    walk(top, 0)
    rows = []
    for d, rec in sorted(found.items()):
        size = 0
        for p in d.rglob("*"):
            try:
                if p.is_file() and not p.is_symlink():
                    size += p.stat().st_size
            except OSError:
                pass
        rd = d.resolve()
        item = next((k for path, k in covered.items() if rd == path or path in rd.parents or rd in path.parents), "")
        rows.append({**rec, "size": size, "item": item})
    return rows


# --------------------------------------------------------------------------------------------- commands


def job_running(job: str) -> bool:
    try:
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return True   # unknown: keep watching
    return out.strip() in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED"}


def matching(registry: dict[str, dict], match: str) -> list[dict]:
    m = resolve(match).resolve()
    return [i for i in registry.values() if resolve(i["path"]).resolve() == m or m in resolve(i["path"]).resolve().parents
            or resolve(i["path"]).resolve() in m.parents]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--registry", type=pathlib.Path,
                    default=pathlib.Path(os.environ.get("HF_BACKUP_REGISTRY", str(imv_data() / "hf_backup" / "items.toml"))))
    ap.add_argument("--ledger", type=pathlib.Path, default=imv_data() / "hf_backup" / "ledger.json")
    ap.add_argument("--stage", type=pathlib.Path, default=imv_data() / "hf_backup" / "stage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("--top", type=pathlib.Path, default=imv_data())
    inv.add_argument("--out", type=pathlib.Path)
    sub.add_parser("plan")
    p = sub.add_parser("push")
    p.add_argument("items", nargs="*")
    p.add_argument("--all-approved", action="store_true")
    p.add_argument("--match")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    w = sub.add_parser("watch")
    w.add_argument("--match", required=True)
    w.add_argument("--job", required=True)
    w.add_argument("--interval", type=int, default=600)
    w.add_argument("--workers", type=int, default=8)
    sub.add_parser("ledger")
    v = sub.add_parser("verify")
    v.add_argument("folder", type=pathlib.Path)
    v.add_argument("--partial", action="store_true", help="accept files left out by hf download --include")
    args = ap.parse_args(argv)

    if args.cmd == "verify":
        checked, problems = verify_folder(args.folder, args.partial)
        for line in problems:
            print(f"[hf_backup] {line}")
        print(f"[hf_backup] {checked} files checked, {len(problems)} problems")
        return 1 if problems or not checked else 0

    registry = load_registry(args.registry) if args.registry.exists() else {}
    ledger = Ledger(args.ledger)
    if args.cmd == "inventory":
        rows = inventory(registry, args.top)
        lines = ["| Folder | Kind | Size | Registry item |", "|---|---|---|---|"]
        lines += [f"| `{public_path(r['path'])}` | {r['kind']} | {human(r['size'])} | {r['item'] or 'not listed'} |" for r in rows]
        text = "\n".join(lines) + "\n"
        if args.out:
            args.out.write_text(text)
        print(text)
        return 0
    if args.cmd == "ledger":
        for key, e in sorted(ledger.data["items"].items()):
            total = sum(p["new_bytes"] for p in e.get("pushes", []))
            last = e["pushes"][-1]["time"] if e.get("pushes") else "never"
            print(f"{key:40s} {e.get('repo', ''):55s} {e.get('gate', ''):20s} pushed {human(total):>9s}  last {last}")
        return 0
    rules = load_leak_rules()
    if not rules.private:
        print("[hf_backup] note: generic leak patterns only (tools/public_export.py or its private rules not found)")
    if args.cmd == "plan":
        for item in registry.values():
            plan = make_plan(item, ledger, rules, hash_files=False)
            size = sum(fp["size"] for fp in plan.prints.values())
            why = "; ".join(plan.gate.reasons) if plan.gate.state == "blocked" else ""
            leak = f" LEAKS {len(plan.leaks)}" if plan.leaks else ""
            print(f"{item['id']:40s} {plan.gate.state:19s} {len(plan.files):6d} files {human(size):>9s} "
                  f"new {len(plan.new):5d}{leak}  {item['repo']}  {why}")
        return 0
    if args.cmd == "push":
        if args.all_approved:
            todo = [i for i in registry.values() if license_gate(i).state != "blocked"]
            todo.sort(key=lambda i: (i.get("priority", 50), i["id"]))
        elif args.match:
            todo = matching(registry, args.match)
            if not todo:
                print(f"[hf_backup] no registry item covers {public_path(resolve(args.match))}: add one to the registry")
        else:
            missing = [k for k in args.items if k not in registry]
            if missing:
                raise SystemExit(f"[hf_backup] unknown items: {missing}")
            todo = [registry[k] for k in args.items]
        total = 0
        for item in todo:
            try:
                total += push(item, ledger, rules, args.stage, args.dry_run, args.workers)
            except Exception as exc:  # noqa: BLE001  one failed item must not stop the others
                print(f"[hf_backup] {item['id']}: push failed: {type(exc).__name__}: {str(exc)[:300]}")
        print(f"[hf_backup] new bytes pushed in this call: {human(total)}")
        return 0
    if args.cmd == "watch":
        while True:
            alive = job_running(args.job)
            registry = load_registry(args.registry)
            for item in matching(registry, args.match):
                try:
                    push(item, ledger, rules, args.stage, False, args.workers)
                except Exception as exc:  # noqa: BLE001
                    print(f"[hf_backup] {item['id']}: push failed: {type(exc).__name__}: {str(exc)[:300]}")
            if not alive:
                print(f"[hf_backup] job {args.job} has ended; last push done")
                return 0
            time.sleep(args.interval)
    return 1


if __name__ == "__main__":
    sys.exit(main())
