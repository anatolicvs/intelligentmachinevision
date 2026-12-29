"""Tile figures of the mlsysbook lesson, drawn with shared/flow_figure.py.

    python -m integrations.mlsysbook.figures        # writes integrations/mlsysbook/assets/pipeline.{svg,png}

The PNG needs rsvg-convert (librsvg).
"""

import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import flow_figure as ff  # noqa: E402

ASSETS = HERE / "assets"


def pipeline():
    return ff.Figure(
        slug="mlsysbook-pipeline",
        title="The mlsysbook lesson from the book repository to the notebooks",
        desc=("The pinned book repository gives TinyTorch and MLSys·im. A CPU job exports and tests TinyTorch and times "
              "a small policy; a GPU job measures roofline, memory, quantization, serving and AllReduce. Both write "
              "results files. A check copies their numbers into the six notebooks."),
        stages=(
            ff.Stage("book", ("Book repository",), "input", "book", "pinned commit", col=0, row=0),
            ff.Stage("tiny", ("TinyTorch",), "step", "network", "20 modules, MIT", col=1, row=0),
            ff.Stage("cpu", ("CPU job",), "step", "terminal", "tests and latency", col=2, row=0),
            ff.Stage("res_cpu", ("results/",), "data", "doc", "tinytorch_*.json", col=3, row=0),
            ff.Stage("sim", ("MLSys·im",), "step", "chart", "datasheets, Apache-2.0", col=1, row=1),
            ff.Stage("gpu", ("GPU job",), "step", "gear", "five measurements", gpu=True, col=2, row=1),
            ff.Stage("res_gpu", ("results/",), "data", "doc", "roofline, serving", col=3, row=1),
            ff.Stage("check", ("Constants check",), "guard", "shield", "notebook_constants", col=4, row=0),
            ff.Stage("nb", ("Six notebooks",), "step", "exercise", "interactive_math/mlsys", col=5, row=0),
        ),
        edges=(
            ff.Edge("book", "tiny"), ff.Edge("tiny", "cpu"), ff.Edge("cpu", "res_cpu"),
            ff.Edge("book", "sim", bend="src"), ff.Edge("sim", "gpu"), ff.Edge("gpu", "res_gpu"),
            ff.Edge("res_cpu", "check"), ff.Edge("res_gpu", "check"), ff.Edge("check", "nb"),
        ),
        groups=(ff.Group(("cpu", "gpu"), "Slurm jobs"),),
        gpu_legend="runs on a GPU",
        pitch=260,
    )


def write(fig, name):
    ASSETS.mkdir(exist_ok=True)
    svg = ASSETS / f"{name}.svg"
    svg.write_text(ff.render(fig), encoding="utf-8")
    print(svg)
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", "2", "-o", str(svg.with_suffix(".png")), str(svg)], check=True)
        print(svg.with_suffix(".png"))


def main():
    write(pipeline(), "pipeline")


if __name__ == "__main__":
    main()
