"""Tests for tools/notes_index.py: the summary sentence of a note.

Run from the repository root:
  python3 -m unittest discover -s tools/tests -v
"""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import notes_index  # noqa: E402


def note(text):
    """Writes a note to a temporary file and returns what read_note finds in it."""
    with tempfile.TemporaryDirectory() as d:
        path = pathlib.Path(d) / "01_example.md"
        path.write_text(text, encoding="utf-8")
        return notes_index.read_note(path)


class SummarySentence(unittest.TestCase):
    def test_first_block_quote_line(self):
        n = note("# Title\n\n> This note answers one question.\n> A second line.\n\n| Topic | x |\n")
        self.assertEqual(n["sentence"], "This note answers one question.")

    def test_old_label_is_dropped(self):
        n = note("# Title\n\n> **In one sentence.** This note answers one question.\n")
        self.assertEqual(n["sentence"], "This note answers one question.")

    def test_no_block_quote(self):
        self.assertEqual(note("# Title\n\nText.\n")["sentence"], "")

    def test_index_header(self):
        rows = notes_index.build([note("# Title\n\n> Q.\n")])["notes"]
        self.assertEqual(rows[0], "| Note | Question it answers | Read this when |")


if __name__ == "__main__":
    unittest.main()
