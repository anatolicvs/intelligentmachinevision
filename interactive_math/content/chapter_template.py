# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np


@app.function
def line(x, slope, offset):
    """The idea of the chapter as a small function. The plot and the test below use it."""
    return slope * x + offset


@app.function
def test_line():
    assert line(0.0, 2.0, 1.0) == 1.0
    assert np.allclose(np.diff(line(np.arange(5.0), 2.0, 1.0)), 2.0)


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    return ObservablePlot, TangleLatex, mo


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # CHAPTER TITLE

    Which problem of a robot needs this idea? Say it in two or three short sentences.

    ## The idea

    Explain the idea in everyday words first. Then show the formula. Drag a colored number.
    """)
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    formula = mo.ui.anywidget(TangleLatex(
        latex=r"y = \note{slope}{\tangle{slope}} \cdot x + \note{offset}{\tangle{offset}}",
        parameters={
            "slope": {"value": 1.0, "min_value": -3.0, "max_value": 3.0, "step": 0.1, "digits": 1, "color": "#a23b78"},
            "offset": {"value": 0.5, "min_value": -2.0, "max_value": 2.0, "step": 0.1, "digits": 1, "color": "#246bce"},
        },
        notes={"slope": "how steep", "offset": "where it starts"},
        theme="light",
    ))
    formula
    return (formula,)


@app.cell(hide_code=True)
def _(ObservablePlot, formula, mo):
    slope, offset = formula.values["slope"], formula.values["offset"]
    x = np.linspace(-2, 2, 41)
    plot = ObservablePlot(
        """
        Plot.plot({
            width, height, grid: true, y: { domain: [-8, 8] },
            marks: [Plot.line(rows, { x: "x", y: "y", stroke: "#246bce", strokeWidth: 2 })],
        })
        """,
        variables={"rows": [{"x": float(a), "y": float(b)} for a, b in zip(x, line(x, slope, offset))]},
        width=620,
        height=300,
    )
    mo.vstack([plot, mo.md(f"At $x = 2$ the line has the value **{line(2.0, slope, offset):.2f}**.")])
    return


if __name__ == "__main__":
    app.run()
