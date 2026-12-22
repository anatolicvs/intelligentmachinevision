"""Tests for tools/readme_figures: the Mermaid reader, the layout check and the figure registry.

Run from the repository root:
  python3 -m unittest tools.tests.test_readme_figures -v
"""

import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.readme_figures import lint, mermaid  # noqa: E402
from tools.readme_figures.__main__ import main  # noqa: E402
from tools.readme_figures.core import E, S, ff, grid, row  # noqa: E402
from tools.readme_figures.render import Loop, render  # noqa: E402

CHART = """flowchart LR
    subgraph SIM [Simulation]
        A["Train<br/>PPO"] --> B{Good?}
    end
    B -->|no| A
    B -- yes --> C[(Results)]
    C -.-> D & E
"""


class MermaidReader(unittest.TestCase):
    def test_nodes_links_and_subgraph(self):
        g = mermaid.parse_flowchart(CHART)
        self.assertEqual(list(g.nodes), ["A", "B", "C", "D", "E"])
        self.assertEqual(g.nodes["A"].text, "Train\nPPO")
        self.assertEqual(g.nodes["B"].shape, "diamond")
        self.assertEqual(g.nodes["C"].shape, "cylinder")
        labels = {(ln.src, ln.dst): ln.label for ln in g.links}
        self.assertEqual(labels[("B", "A")], "no")
        self.assertEqual(labels[("B", "C")], "yes")
        self.assertEqual(sum(1 for ln in g.links if ln.style == "dotted"), 2)
        self.assertEqual(g.subs[0].title, "Simulation")
        self.assertEqual(g.subs[0].members, ["A", "B"])

    def test_back_edge_is_found(self):
        g = mermaid.parse_flowchart(CHART)
        back = mermaid.back_edges(g)
        self.assertEqual([(g.links[k].src, g.links[k].dst) for k in back], [("B", "A")])

    def test_replace_block_keeps_the_rest(self):
        text = "a\n```mermaid\nflowchart LR\n  X --> Y\n```\nb\n```mermaid\nflowchart LR\n  P --> Q\n```\nc"
        self.assertEqual(len(mermaid.blocks(text)), 2)
        out = mermaid.replace_block(text, 1, "PICTURE")
        self.assertEqual(out, "a\n```mermaid\nflowchart LR\n  X --> Y\n```\nb\nPICTURE\nc")


class LayoutCheck(unittest.TestCase):
    def test_practice_loop_is_clean(self):
        fig, _ = ff.FIGURES["readme-loop"]
        self.assertEqual(lint.check(ff.render(fig)), [])

    def test_long_names_overlap(self):
        fig = row("t-long", "t", "d", S("a", "A name that is far too long for one tile"),
                  S("b", "Another name that is far too long"))
        self.assertTrue(any(p.startswith("overlap") for p in lint.check(ff.render(fig))))

    def test_edge_through_a_tile(self):
        fig = grid("t-skip", "t", "d", [S("a", "A", col=0), S("b", "B", col=1), S("c", "C", col=2)],
                   [E("a", "b"), E("b", "c"), E("a", "c")])
        self.assertTrue(any("arrow through tile" in p for p in lint.check(ff.render(fig))))

    def test_loop_under_the_row_is_clean(self):
        fig = grid("t-loop", "t", "d", [S("a", "A", col=0), S("b", "B", col=1), S("c", "C", col=2)],
                   [E("a", "b"), E("b", "c")])
        self.assertEqual(lint.check(render(fig, (Loop("c", "a", "again"),))), [])

    def test_group_with_a_stranger(self):
        fig = grid("t-group", "t", "d", [S("a", "A", col=0), S("b", "B", col=1), S("c", "C", col=2)],
                   [E("a", "b"), E("b", "c")], [ff.Group(("a", "c"), "G")])
        self.assertTrue(any("not a member" in p for p in lint.check_spec(fig)))


class Registry(unittest.TestCase):
    def test_every_figure_is_current_and_clean(self):
        self.assertEqual(main(["check"]), 0)


if __name__ == "__main__":
    unittest.main()
