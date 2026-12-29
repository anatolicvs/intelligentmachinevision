# Intelligent Machine Vision for Robots

<p align="center">
  <img src="assets/cover.jpg" alt="The book as a black hardcover with a yellow robot arm that holds a red apple" width="520">
</p>

An open book by Aytac Oezkan on the ideas behind robots that see, decide and move.
Read it at [intelligentmachinevision.xyz](https://intelligentmachinevision.xyz).

Each chapter explains one idea with a formula that you can change.
You drag a colored number, and the plot and the text answer at once.
Python runs in your browser, so you install nothing.
[Benchmarks](evidence/EVIDENCE.md): each number with its raw file and the command that makes it again.

## Work on the book

One command does everything. The first call installs what it needs.
It needs Linux or macOS, `bash` and [pixi](https://pixi.sh).

```bash
cd interactive_math
./book
```

| You want to | Command |
|---|---|
| see all chapters | `./book list` |
| start a new chapter | `./book new perception "Stereo vision"` |
| write or change a chapter in the browser | `./book edit perception/09` |
| run a chapter and its tests | `./book check perception/09` |
| look at the web site on your computer | `./book preview perception/09` |
| refresh the generated files | `./book update` |
| publish the web site | `./book deploy` |

A chapter has a short name: its folder and its number.

### Add a chapter

1. Run `./book new perception "Stereo vision"`. This writes `perception/09_stereo_vision.py` from a template.
2. Run `./book edit perception/09`. Replace the text, the formula and the plot. The page saves as you work.
3. Run `./book check perception/09`.
4. Run `./book preview perception/09` and open the address that it prints.
5. Commit the file.

The site finds the chapter without a list. The number gives its place, and the first heading gives its title.
A file without a number is a draft, and the site does not show it.
[AUTHORING.md](AUTHORING.md) says what makes a good chapter.

### Change a text of the web site

| Text | File |
|---|---|
| title, introduction, author, links, areas, projects, key figures, names of the GPU types | [`content/site.toml`](content/site.toml) |
| models and datasets on the benchmarks page | [`content/models.toml`](content/models.toml) |

Run `./book preview`, change the file, save it and reload the page.

To add an area, copy an `[[area]]` block in `content/site.toml`. Then run `./book new` with its folder name.

### Add a C++ lab

1. Write `cpp/18_name.cpp`. Copy the form of a lab that exists.
2. Add its title, text and tasks to [`cpp/labs.json`](cpp/labs.json).
3. Run `./book update`.

The web site links the labs only while `show_cpp_labs` in [`content/site.toml`](content/site.toml) is `true`.

### Add a measured result

A result goes on the page only when all four points hold:

- A command of the repository makes its raw file again.
- The raw file is in the repository and holds the shown values.
- The raw file records the hardware and the version of the software that does the measured work.
- The card says in one sentence how to read the chart, and the unit is plain.

1. Put the raw result file into the repository.
2. Add a group to [`evidence/collect.py`](evidence/collect.py). Each `row(...)` names the file and the place of the number in it. `command=` is the command that makes the file again.
   Each sentence of `conditions=` and `reasons=` is a pair of text and proof. The proof is the keys of the raw file that show the sentence, a program of the repository, or the address of a public source. Without a proof, leave the sentence out.
3. Run `./book update`.

The benchmarks page draws a group as bars. Rows with `x` make a line chart.

| You want | Write |
|---|---|
| a curve | `x=...` in each `row(...)` and `x_name="Clients"` in the group |
| several lines in one curve | `series="batched"` in each `row(...)` |
| a logarithmic axis | `log="x"` or `log="xy"` in the group |
| a dashed line to compare with | `limit=full_share(rows, "higher", "each GPU adds one full share")` in the group |
| a new GPU type | its name at the end of `[gpus]` in [`content/site.toml`](content/site.toml), and its color in `deploy/style/site.css`: copy the three lines of `--gpu-5` |

`deploy/style/evidence.js` draws the charts and runs the buttons of the page.
Its chart code follows the charts of the "Interactive Data Dashboard Template" of Google AI Studio, cut to this page.

## What is where

| Path | Content |
|---|---|
| `foundations/`, `perception/`, `robotics/`, ... | the chapters, one file each |
| [`content/`](content/) | the texts of the web site and the template of a chapter |
| [`cpp/`](cpp/) | short C++ programs that make pictures |
| [`evidence/`](evidence/) | measured results and the program that collects them |
| [`recall/`](recall/) | questions and answers of the chapters, for the recall app and for Anki |
| [`kaggle/`](kaggle/) | copies of the chapters for Kaggle |
| `book`, `book.py`, `chapters.py` | the command and the list of chapters |
| `check.py`, `site_links.py`, `tests/` | the strict checks, and the links between chapters |

The [Apache License 2.0](../LICENSE) covers the chapters and the programs.
