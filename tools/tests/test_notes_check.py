"""Tests for tools/notes_check.py.

Each rule comes from a measurement on 2026-11-16. A synthetic markdown file went through two renderers:
the GitHub Markdown API (`gh api /markdown`, MathJax) and the math plugin of the VS Code preview (KaTeX).
A test name says what the renderer did. The checker must flag exactly the forms that broke.

Run from the repository root:
  python3 -m unittest discover -s tools/tests -v
"""

import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import notes_check  # noqa: E402


def codes(text):
    """Returns the sorted finding codes of the errors for a markdown text."""
    doc = notes_check.scan("test.md", text)
    notes_check.anchors_of(doc)
    return sorted(code for _, code, level, _ in doc.findings if level == "E")


def warnings(text):
    doc = notes_check.scan("test.md", text)
    return sorted(code for _, code, level, _ in doc.findings if level == "W")


class SafeForms(unittest.TestCase):
    def test_backtick_inline_math_is_clean(self):
        text = "The critic $`\\hat{Q}_\\phi(s) + V^*(s)`$ and the set $`\\{x_i\\}_{i=1}^{N}`$.\n"
        self.assertEqual(codes(text), [])

    def test_inline_math_next_to_punctuation_is_clean(self):
        text = "Values ($`x_t`$), $`a`$, $`b`$. $`c`$; $`d`$: $`w`$-axis and \"$`z`$\".\n"
        self.assertEqual(codes(text), [])

    def test_fenced_display_math_in_column_0_is_clean(self):
        text = "Rule:\n\n```math\n\\begin{aligned}\na &= b\n\\\\ c &= d\n\\end{aligned}\n```\n\nNext.\n"
        self.assertEqual(codes(text), [])

    def test_math_in_a_table_cell_is_clean(self):
        text = "| Symbol | Meaning |\n|---|---|\n| $`\\pi_\\theta(a \\mid s)`$ | policy |\n"
        self.assertEqual(codes(text), [])

    def test_dollar_inside_code_is_clean(self):
        self.assertEqual(codes("Set `$HOME` and `$PATH`.\n"), [])
        self.assertEqual(codes("```bash\necho $HOME $PATH\n```\n"), [])


class GithubBreaks(unittest.TestCase):
    def test_plain_dollar_math_is_flagged(self):
        # GitHub turned `}_` and `*` into <em> and removed the backslash of `\{` and `\,`.
        self.assertIn("M01", codes("The critic $\\hat{Q}_\\phi(s) + \\hat{V}_\\phi(s)$ here.\n"))

    def test_money_is_flagged(self):
        self.assertEqual(codes("It costs $20k and then $300.\n"), ["M01", "M01"])

    def test_double_dollar_block_is_flagged(self):
        self.assertIn("M06", codes("$$\nQ^*(s,a) = r\n$$\n"))

    def test_math_in_italic_or_bold_text_is_flagged(self):
        self.assertIn("M04", codes("An *$`\\alpha`$* value.\n"))
        self.assertIn("M04", codes("A **bold $`\\beta`$ text** here.\n"))

    def test_math_in_link_text_is_flagged(self):
        self.assertIn("M04", codes("See [the ratio $`r_t`$](https://example.org).\n"))

    def test_display_math_in_a_list_or_a_quote_is_flagged(self):
        self.assertIn("M05", codes("- item\n\n  ```math\n  a = b\n  ```\n"))
        self.assertIn("M05", codes("> quote\n>\n> ```math\n> a = b\n> ```\n"))

    def test_display_math_inside_details_is_flagged(self):
        text = "<details>\n<summary>Proof</summary>\n\n```math\na = b\n```\n\n</details>\n"
        self.assertIn("M05", codes(text))

    def test_line_that_ends_with_a_backslash_is_flagged(self):
        # GitHub added a third backslash to `\\` at the end of a line.
        text = "```math\n\\begin{aligned}\na &= b \\\\\nc &= d\n\\end{aligned}\n```\n"
        self.assertIn("M07", codes(text))

    def test_line_break_outside_an_environment_is_flagged(self):
        self.assertIn("M07", codes("```math\na = b\n\\\\ c = d\n```\n"))

    def test_bar_and_angle_brackets_in_inline_math_are_flagged(self):
        self.assertIn("M03", codes("Norm $`\\|x\\|_2`$ here.\n"))       # a bar splits a table cell
        self.assertIn("M03", codes("Order $`a<b`$ here.\n"))             # GitHub escaped `<` twice
        self.assertIn("M03", codes("Greek $`α + β`$ here.\n"))


class VscodeBreaks(unittest.TestCase):
    def test_letter_next_to_the_delimiter_is_flagged(self):
        # KaTeX plugin: a word character after the closing `$` stops the match for the whole paragraph.
        self.assertIn("M02", codes("The $`k`$th step.\n"))
        self.assertIn("M02", codes("A pre$`x`$ value.\n"))

    def test_footnote_is_flagged(self):
        self.assertIn("X02", codes("A value[^1].\n\n[^1]: Text.\n"))

    def test_math_after_an_html_tag_is_flagged(self):
        self.assertIn("M04", codes("<summary>Proof with $`x_t`$</summary>\n"))


class HeadingsLinksTables(unittest.TestCase):
    def test_slug_is_equal_for_github_and_vscode(self):
        text = "3.4 Standard discrete-time LQR (S16-S19)"
        self.assertEqual(notes_check.slug_github(text), "34-standard-discrete-time-lqr-s16-s19")
        self.assertEqual(notes_check.slug_github(text), notes_check.slug_vscode(text))

    def test_heading_with_code_or_math_is_flagged(self):
        self.assertIn("H01", codes("## 2.1 Scene (`hw3/sim_env.py`)\n"))
        self.assertIn("H01", codes("## DoReMi → Re-Mix\n"))

    def test_duplicate_heading_is_flagged(self):
        self.assertIn("H02", codes("## Answer\n\ntext\n\n## Answer\n"))

    def test_table_row_with_a_wrong_cell_count_is_flagged(self):
        self.assertIn("T01", codes("| a | b |\n|---|---|\n| 1 | 2 | 3 |\n"))

    def test_absolute_local_path_is_flagged(self):
        self.assertIn("L02", codes("Source: `/Users/alice/notes/L11.pdf`.\n"))
        self.assertIn("L02", codes("Source: `/data/example/notes/L11.pdf`.\n"))

    def test_missing_link_target_and_anchor_are_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "a.md"
            p.write_text("# A\n\n## One\n\n[ok](#one) [bad](#two) [gone](missing.md)\n", encoding="utf-8")
            doc = notes_check.scan(str(p), p.read_text(encoding="utf-8"))
            notes_check.check_links(doc, {})
            found = sorted(code for _, code, _, _ in doc.findings)
            self.assertEqual(found, ["L01", "L01"])

    def test_toc_lists_level_2_and_3_without_the_contents_heading(self):
        doc = notes_check.scan("t.md", "# T\n\n## Contents\n\n## 1. One\n\n### 1.1 Sub\n\n#### S1. Item\n")
        self.assertEqual(notes_check.build_toc(doc)[2:-2], ["- [1. One](#1-one)", "  - [1.1 Sub](#11-sub)"])


class Warnings(unittest.TestCase):
    def test_formula_in_a_code_span_is_a_warning(self):
        self.assertIn("W01", warnings("Target `y_i = r + gamma * max_a' Q_{phi^-}(s', a')` here.\n"))

    def test_config_value_and_file_name_are_no_warning(self):
        self.assertEqual(warnings("File `ex2_dqn_config.py` sets `gamma = 0.99`.\n"), [])

    def test_greek_letter_in_plain_text_is_a_warning(self):
        self.assertIn("W02", warnings("The scale α=0.5 for UR5.\n"))


if __name__ == "__main__":
    unittest.main()
