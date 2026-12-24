# Intelligent Machine Vision for Robots

<p align="center">
  <img src="assets/cover.jpg" alt="The book as a black hardcover with a yellow robot arm that holds a red apple" width="520">
</p>

An open book by Aytac Oezkan on the ideas behind robots that see, decide and move.
Read it at [intelligentmachinevision.xyz](https://intelligentmachinevision.xyz).

Each chapter explains one idea with a formula that you can change.
You drag a colored number, and the plot and the text answer at once.
Python runs in your browser, so you install nothing.
[Measured results](evidence/EVIDENCE.md) show what the ideas give on real GPUs.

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
| title, introduction, author, links, areas, projects, key figures | [`content/site.toml`](content/site.toml) |
| models and datasets on the evidence page | [`content/models.toml`](content/models.toml) |

Run `./book preview`, change the file, save it and reload the page.

To add an area, copy an `[[area]]` block in `content/site.toml`. Then run `./book new` with its folder name.

### Add a C++ lab

1. Write `cpp/18_name.cpp`. Copy the form of a lab that exists.
2. Add its title, text and tasks to [`cpp/labs.json`](cpp/labs.json).
3. Run `./book update`.

The web site links the labs only while `show_cpp_labs` in [`content/site.toml`](content/site.toml) is `true`.

### Add a measured result

1. Put the result file into the repository.
2. Add a group to [`evidence/collect.py`](evidence/collect.py). It names the file and the place of the number in it.
3. Run `./book update`.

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
