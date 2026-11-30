"""Tests of tools/formula_check.py (ours). Run: python3 -m pytest -q tools/tests/test_formula_check.py"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import formula_check as fc  # noqa: E402

GAUSS = r"p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)"
GAUSS_COLORED = (r"p(x) = \textcolor{#7d6cc4}{\frac{1}{\sigma\sqrt{2\pi}}}\exp\left(-\frac{(x-\textcolor{#3078db}{\mu})^2}"
                 r"{2\textcolor{#bd601c}{\sigma}^2}\right)")
LEGEND = "\n".join([
    "% legend",
    r"\begin{aligned}",
    r"\textcolor{#7d6cc4}{\tfrac{1}{\sigma\sqrt{2\pi}}} &\quad \textcolor{#7d6cc4}{\text{keeps the area under the curve at 1}}",
    r"\\ \textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{mean}\text{: where the bell is centered}}",
    r"\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: how wide the bell is}}",
    r"\end{aligned}",
])


def card(formula=GAUSS_COLORED, legend=LEGEND):
    return f"# T\n\nThe bell curve gives the density of a normal variable.\n\n```math\n{formula}\n```\n\n```math\n{legend}\n```\n"


def codes(found):
    return [f[1] for f in found]


def test_strip_annotations_removes_colors_and_braces():
    assert fc.strip_annotations(GAUSS_COLORED) == GAUSS
    assert fc.strip_annotations(r"\underbrace{K}_{\text{gain}}(z-\mu)") == "K(z-\\mu)"
    assert fc.strip_annotations(r"\overbrace{\textcolor{#3078db}{\mu}}^{\text{mean}}") == "\\mu"


def test_norm_ignores_spacing_and_synonyms():
    assert fc.norm(r"a \lt b,\; c \vert d \leq e") == fc.norm("a<b, c|d\\le e")
    assert fc.norm("σ^2 ≤ 1") == fc.norm(r"\sigma^2\le 1")
    assert fc.norm(r"\left(x\right)") != fc.norm("(x)")


def test_good_card_passes(tmp_path):
    f = tmp_path / "a.md"
    f.write_text(card())
    found = fc.check_file(f, None, parse=False)
    assert [c for c in codes(found) if c.startswith("F")] == []


def test_missing_legend_and_bad_color(tmp_path):
    f = tmp_path / "a.md"
    f.write_text(f"# T\n\n```math\n{GAUSS_COLORED.replace('#7d6cc4', '#ff0000')}\n```\n")
    c = codes(fc.check_file(f, None, parse=False))
    assert "F01" in c and "F03" in c


def test_legend_color_mismatch_and_switch(tmp_path):
    f = tmp_path / "a.md"
    f.write_text(card(legend=LEGEND.replace(r"\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}"
                                            r"{\textbf{standard deviation}\text{: how wide the bell is}}" + "\n", "")))
    assert "F05" in codes(fc.check_file(f, None, parse=False))
    g = tmp_path / "b.md"
    g.write_text(card(formula=GAUSS_COLORED + r" + {\color{#3078db} x}"))
    assert "F02" in codes(fc.check_file(g, None, parse=False))


def test_malformed_legend_entry(tmp_path):
    f = tmp_path / "a.md"
    f.write_text(card(legend=LEGEND.replace(r"&\quad \textcolor{#3078db}{\textbf{mean}", r"\quad \textcolor{#3078db}{\textbf{mean}")))
    assert "F06" in codes(fc.check_file(f, None, parse=False))


def test_changed_formula_is_found(tmp_path):
    old = tmp_path / "old" / "a.md"
    old.parent.mkdir()
    old.write_text(f"# T\n\n```math\n{GAUSS}\n```\n\nThe gain is $`K = 0.5`$ here.\n")
    new = tmp_path / "a.md"
    new.write_text(card(formula=GAUSS_COLORED.replace("2\\pi", "\\pi")))
    c = codes(fc.check_file(new, old, parse=False))
    assert "F09" in c and "F10" in c


def test_annotation_keeps_the_formula(tmp_path):
    old = tmp_path / "old" / "a.md"
    old.parent.mkdir()
    old.write_text(f"# T\n\nThe bell curve gives the density of a normal variable.\n\n```math\n{GAUSS}\n```\n")
    new = tmp_path / "a.md"
    new.write_text(card())
    assert [c for c in codes(fc.check_file(new, old, parse=False)) if c in ("F09", "F10", "F11")] == []


def test_meta_label_is_an_error(tmp_path):
    f = tmp_path / "a.md"
    f.write_text("# T\n\nPlain words: the gain is a share.\n")
    assert "F08" in codes(fc.check_file(f, None, parse=False))


def test_convert_dollar_syntax_keeps_the_math():
    old = ("Intro with $x_t < y$ and $|a|$ in text.\n\n$$\nA = B \\\\\nC = D\n$$\n\n"
           "| a | $p(z\\|x)$ |\n|---|---|\n\nA price of $5 and $10 is not math. Code `$HOME` stays.\n")
    new, st = fc.convert_text(old)
    ok, diff = fc.same_math(old, new)
    assert ok, diff
    assert "$`x_t \\lt y`$" in new and "$`\\vert a\\vert`$" in new
    assert "```math\nA = B\n\\\\ C = D\n```" in new
    assert "$`p(z\\vert x)`$" in new
    assert "$5 and $10" in new and "`$HOME`" in new
    assert st["display"] == 1 and st["inline"] == 3


def test_long_job_and_legend_order(tmp_path):
    long_job = LEGEND.replace(r"\text{: where the bell is centered}",
                              r"\text{: the one place where the bell has its highest point}")
    f = tmp_path / "a.md"
    f.write_text(card(legend=long_job))
    assert "F16" in codes(fc.check_file(f, None, parse=False))
    lines = LEGEND.split("\n")
    swapped = "\n".join(lines[:3] + [lines[4], lines[3]] + lines[5:])
    g = tmp_path / "b.md"
    g.write_text(card(legend=swapped))
    assert "F17" in codes(fc.check_file(g, None, parse=False))
    assert fc.job_words(r"\textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{prob}\text{: of state }i\text{ at }t-1}") == 5
