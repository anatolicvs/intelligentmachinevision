# Kaggle copies of the chapters

Most chapters have a copy on [Kaggle](https://www.kaggle.com/aytacozkan/code). It runs there without marimo and without internet.
The copy has the same text, mathematics and tests. A slider replaces the drag.

| Step | Command |
|---|---|
| Write the copy of a chapter | `./book kaggle perception/01` |
| Write the folder for an upload | `./book kaggle perception/01 --stage FOLDER` |
| Upload it with the Kaggle program | `kaggle kernels push -p FOLDER/NAME` |

The site shows a Kaggle link when `deploy/static/kaggle_links.json` holds the address of the copy.

| File | Content |
|---|---|
| [`build_kaggle.py`](build_kaggle.py) | makes a copy from a chapter |
| [`imshim.py`](imshim.py) | gives a copy the parts of marimo that it needs |
| [`notebooks/`](notebooks/) | the copies, and `index.json` with their Kaggle names |
| [`collect_runs.py`](collect_runs.py) | reads the results of the runs on Kaggle |

A cell does not run by itself after a change: run the cells below it.
The plots need a browser that can reach cdn.jsdelivr.net.
