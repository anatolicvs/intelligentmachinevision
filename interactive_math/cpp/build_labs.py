"""The C++ labs: pictures, Colab notebooks and the content of the web pages.

    python interactive_math/cpp/build_labs.py            write pictures/ and colab/ (needs g++, numpy and Pillow)
    python interactive_math/cpp/build_labs.py --check    fail if colab/ does not agree with the sources

The web site calls lab_list() and lab_page() and puts the result between its own header and footer.
"""
import argparse
import html
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = "anatolicvs/intelligentmachinevision"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/main/interactive_math/cpp/colab/"
BUILD = "g++ -std=c++17 -O2 -DPPM -o lab lab.cpp && ./lab | grep -v @image"


def labs() -> list[dict]:
    return json.loads((HERE / "labs.json").read_text(encoding="utf-8"))["labs"]


def source(lab: dict) -> str:
    return (HERE / f"{lab['file']}.cpp").read_text(encoding="utf-8")


def notebook(lab: dict) -> str:
    """One Colab notebook: the text, the two files, the build command and the picture."""
    def cell(kind: str, text: str, number: int) -> dict:
        c = {"cell_type": kind, "id": f"c{number}", "metadata": {}, "source": text.splitlines(keepends=True)}
        return c | ({"execution_count": None, "outputs": []} if kind == "code" else {})

    tasks = "\n".join(f"- {t}" for t in lab["try"])
    cells = [
        ("markdown", f"# {lab['title']}\n\n{lab['idea']}\n\nRun the cells from top to bottom. Then change a number in the second code cell and run the last two cells again.\n\n"
                     f"The lab is a part of the book [Intelligent Machine Vision for Robots](https://intelligentmachinevision.xyz) by Aytac Oezkan."),
        ("code", "%%writefile canvas.h\n" + (HERE / "canvas.h").read_text(encoding="utf-8")),
        ("code", "%%writefile lab.cpp\n" + source(lab)),
        ("code", "!" + BUILD),
        ("code", "from PIL import Image\n\npicture = Image.open(\"picture.ppm\")\npicture.resize((picture.width * 5, picture.height * 5), Image.BICUBIC)"),
        ("markdown", f"## Try it\n\n{tasks}\n- Here the picture can be larger than on the web page. Change Canvas img(160, 96) and the numbers that belong to it."),
    ]
    book = {"cells": [cell(k, t, i) for i, (k, t) in enumerate(cells)], "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}}
    return json.dumps(book, indent=1, ensure_ascii=False) + "\n"


def picture(lab: dict, out: pathlib.Path) -> None:
    """Run the lab on this computer and keep its first picture for the page."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["g++", "-std=c++17", "-O2", "-DPPM", f"-I{HERE}", "-o", f"{tmp}/lab", HERE / f"{lab['file']}.cpp"], check=True)
        subprocess.run([f"{tmp}/lab"], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
        Image.open(f"{tmp}/picture.ppm").save(out, optimize=True)


def lab_list(assets: dict[str, str]) -> str:
    """The content of the page with all labs. `assets` gives the address of each picture by the name of its lab."""
    e = html.escape
    items = "".join(f'<li><a href="{e(lab["file"])}.html"><img src="{e(assets[lab["file"]])}" alt="" width="160" height="96" loading="lazy">{e(lab["title"])}</a>'
                    f'<p>{e(", ".join(lab["topics"]))}</p></li>' for lab in labs())
    return (f'<div class="wrap lab"><h1>C++ labs</h1><p class="intro">{len(labs())} short C++ programs show how a computer makes a picture. '
            "Change a number or the code, press Run, and see the new picture on the same page. You install nothing.</p>"
            f'<ul class="lab-cards">{items}</ul></div>')


def lab_page(lab: dict, asset: str, header: str, chapter_titles: dict[str, str]) -> str:
    """The content of one lab: text, picture, sliders, editor and tasks. `header` is the address of canvas.h."""
    e = html.escape
    order = labs()
    i = next(k for k, other in enumerate(order) if other["file"] == lab["file"])
    near = "".join(f'<a class="button" href="{e(order[k]["file"])}.html">{word}</a>' for k, word in ((i - 1, "Previous lab"), (i + 1, "Next lab")) if 0 <= k < len(order))
    chapters = ", ".join(f'<a href="../{e(c)}.html">{e(chapter_titles[c])}</a>' for c in lab["chapters"])
    tasks = "".join(f"<li>{e(t)}</li>" for t in lab["try"])
    return f"""<div class="wrap lab" data-lab="{e(lab['file'])}" data-header="{e(header)}">
<p class="byline">C++ lab {i + 1} of {len(order)}</p>
<h1>{e(lab['title'])}</h1>
<p class="intro">{e(lab['idea'])}</p>
<div class="lab-grid">
<div><label class="vh" for="code">C++ program</label>
<textarea id="code" spellcheck="false" autocapitalize="off" autocomplete="off" wrap="off">
{e(source(lab), quote=False)}</textarea></div>
<div class="lab-side"><div class="lab-picture"><img src="{e(asset)}" alt="Picture of the program {e(lab['title'])}" width="160" height="96"><canvas hidden role="img" aria-label="Picture of your run"></canvas></div>
<div class="lab-bar"><button type="button" class="button primary lab-run">Run</button><button type="button" class="button lab-reset">Reset</button>
<a class="button" href="{COLAB}{e(lab['file'])}.ipynb">Open in Colab</a></div>
<p class="lab-status" role="status">Ready. Ctrl + Enter also runs the program.</p>
<output aria-label="Text output of the program"></output>
<div class="sliders"></div></div>
</div>
<h2>Try it</h2>
<ul class="tasks">{tasks}</ul>
<p class="small">Chapters with the mathematics: {chapters}.</p>
<p class="small">Run sends the program text to the public service <a href="https://godbolt.org/">Compiler Explorer</a>, which compiles and runs it with GCC 13. Do not type private data.</p>
<div class="lab-bar">{near}<a class="button" href="./">All labs</a></div>
</div>"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare the notebooks with the sources and write nothing")
    args = parser.parse_args()
    old = []
    for lab in labs():
        path, text = HERE / "colab" / f"{lab['file']}.ipynb", notebook(lab)
        if args.check:
            old += [path.name] if not path.exists() or path.read_text(encoding="utf-8") != text else []
            continue
        for folder in ("colab", "pictures"):
            (HERE / folder).mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8")
        picture(lab, HERE / "pictures" / f"{lab['file']}.png")
    if old:
        print("not up to date:", ", ".join(old))
    return 1 if old else 0


if __name__ == "__main__":
    sys.exit(main())
