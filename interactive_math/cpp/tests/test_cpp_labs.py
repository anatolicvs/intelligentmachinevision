"""Compile and run each C++ lab: as it is, and with each slider at both ends.

    python -m pytest -q interactive_math/cpp/tests

A lab passes if it compiles without a warning, prints a picture and no line WRONG, and stays inside the limits of the
compiler service of the page: 32 KB of output and a few seconds of run time.
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

CPP = pathlib.Path(__file__).resolve().parents[1]
LABS = sorted(CPP.glob("[0-9][0-9]_*.cpp"))
SLIDER = re.compile(r"^const (double|int|bool) (\w+) = ([^;]+);\s*// slider (\S+) (\S+) : (.+)$", re.M)
pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")


def variants(source: str):
    """(name, source): the program as it is, then one program for each end of each slider."""
    yield "as it is", source
    for m in SLIDER.finditer(source):
        for value in (m[4], m[5]):
            value = {"0": "false", "1": "true"}[value] if m[1] == "bool" else value
            line = m[0].replace(f"{m[2]} = {m[3]};", f"{m[2]} = {value};")
            yield f"{m[2]}={value}", source.replace(m[0], line)


def run(job):
    folder, name, source, number = job
    file = folder / f"v{number}.cpp"
    file.write_text(source)
    built = subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{CPP}", "-o", file.with_suffix(""), file],
                           capture_output=True, text=True)
    if name == "as it is" and (built.returncode or built.stderr):
        return f"compiler: {built.stderr[:500]}"
    if built.returncode:
        return f"{name}: {built.stderr[:500]}"
    try:
        out = subprocess.run([file.with_suffix("")], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return f"{name}: too slow"
    problems = [line for line in out.stdout.splitlines() if "WRONG" in line or "nan" in line.split("@image")[0]]
    if out.returncode or problems or out.stdout.count("@image") != 1 or len(out.stdout) > 32000 or out.stdout.count(", ok") < 1:
        return f"{name}: code {out.returncode}, {len(out.stdout)} characters, {problems}"
    return None


@pytest.mark.parametrize("lab", LABS, ids=lambda p: p.stem)
def test_lab_runs_at_each_end_of_each_slider(lab, tmp_path):
    source = lab.read_text()
    assert len(SLIDER.findall(source)) == source.count("// slider") >= 2, "a slider line does not have the right form"
    jobs = [(tmp_path, name, text, i) for i, (name, text) in enumerate(variants(source))]
    with ThreadPoolExecutor(6) as pool:
        failures = [f for f in pool.map(run, jobs) if f]
    assert not failures, "\n".join(failures)


def test_colab_notebooks_agree_with_the_sources():
    done = subprocess.run([sys.executable, CPP / "build_labs.py", "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_labs_json_names_each_program_and_real_chapters():
    labs = json.loads((CPP / "labs.json").read_text(encoding="utf-8"))["labs"]
    assert [lab["file"] for lab in labs] == [p.stem for p in LABS]
    for lab in labs:
        assert (CPP / "pictures" / f"{lab['file']}.png").exists() and len(lab["try"]) == 3 and lab["topics"]
        for chapter in lab["chapters"]:
            assert (CPP.parent / f"{chapter}.py").exists(), chapter


@pytest.mark.parametrize("path", sorted((CPP / "colab").glob("*.ipynb")), ids=lambda p: p.stem)
def test_colab_cells_run_in_an_empty_folder(path, tmp_path):
    """Do what Colab does with each cell: write the two files, run the shell line, open the picture."""
    code = ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
    for cell in code:
        first, _, rest = cell.partition("\n")
        if first.startswith("%%writefile "):
            (tmp_path / first.split()[1]).write_text(rest + "\n")
        elif cell.startswith("!"):
            shell = subprocess.run(["bash", "-c", cell[1:]], cwd=tmp_path, capture_output=True, text=True, timeout=60)
            assert shell.returncode == 0 and ", ok" in shell.stdout and "@image" not in shell.stdout, shell.stderr
        else:
            assert 'Image.open("picture.ppm")' in cell
    with open(tmp_path / "picture.ppm", "rb") as f:
        assert f.read(2) == b"P6"
