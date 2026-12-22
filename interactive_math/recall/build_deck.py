"""Collect the recall cards of all interactive_math notebooks into one deck (ours).

Each notebook defines recall_cards() -> [(question, answer), ...]. This script imports every chapter and writes:
  interactive_math/recall/deck.json   cards for the recall app (recall.py)
  interactive_math/recall/deck.tsv    the same cards for an Anki import: question, answer, tags (tab-separated)

Usage (from the repository root):
  IM=${IMV_DATA:-$HOME/imv_data}/interactive_math
  $IM/venv/bin/python interactive_math/recall/build_deck.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent                      # interactive_math/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
import chapters  # noqa: E402


def card_id(notebook: str, question: str) -> str:
    """A stable id: the same notebook and question give the same id after a rebuild."""
    return hashlib.sha1(f"{notebook}\n{question}".encode()).hexdigest()[:12]


def cards_of(path: pathlib.Path) -> list[tuple[str, str]]:
    spec = importlib.util.spec_from_file_location("im_" + hashlib.md5(str(path).encode()).hexdigest()[:8], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return list(module.recall_cards()) if hasattr(module, "recall_cards") else []


def tsv_field(text: str) -> str:
    """One field for Anki, which writes a formula as \\(...\\) and not as $...$."""
    text = re.sub(r"\$([^$]+)\$", r"\\(\1\\)", text)
    return text.replace("\t", " ").replace("\r", " ").replace("\n", "<br>")


def build() -> dict:
    deck = []
    for c in chapters.all_chapters():
        for question, answer in cards_of(REPO / c.path):
            deck.append({"id": card_id(c.path, question), "front": question, "back": answer,
                         "notebook": c.path, "title": c.title, "tags": f"interactive_math::{c.area}::{c.stem}"})
    (HERE / "deck.json").write_text(json.dumps({"cards": deck}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["#separator:tab", "#html:true", "#tags column:3"]
    lines += [f"{tsv_field(c['front'])}\t{tsv_field(c['back'])}\t{c['tags']}" for c in deck]
    (HERE / "deck.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"cards": len(deck), "notebooks": len({c["notebook"] for c in deck})}


if __name__ == "__main__":
    result = build()
    print(f"{result['cards']} cards from {result['notebooks']} notebooks -> interactive_math/recall/deck.json, deck.tsv")
