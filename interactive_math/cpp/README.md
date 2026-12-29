# C++ labs

## Overview

This folder has 17 short C++ programs that make pictures. Examples are a ray tracer, a rasterizer, soft shadows, smoke and a sky.
Each program is one file with 33 to 98 lines, and it needs only a C++17 compiler.
The labs run on [the web site of the book](https://intelligentmachinevision.xyz/cpp/). You change a number or the code and press Run. The new picture appears on the same page.
Each lab also opens in Google Colab.

The order of the topics follows the lessons of Scratchapixel, a free course on computer graphics.
All programs and texts are our own work.
[`labs.json`](labs.json) lists the topics of each lab and the chapters of this book with the mathematics.

## Quickstart

```bash
cd interactive_math/cpp
g++ -std=c++17 -O2 -DPPM -o /tmp/lab 01_ray_tracer.cpp && /tmp/lab | grep -v @image
```

The program writes `picture.ppm` into the current folder and prints its checks.

## API/Interface

| File | Content |
|---|---|
| `NN_name.cpp` | One lab. A line `const double NAME = 3; // slider 0 10 : text` becomes a slider on the page. |
| [`canvas.h`](canvas.h) | The class `Canvas`, the vector `Vec3` and the function `check()`. |
| [`labs.json`](labs.json) | Title, text, tasks, topics and chapters of each lab. |
| [`build_labs.py`](build_labs.py) | Writes `pictures/` and `colab/`, and gives the content of the web pages. |
| [`lab.js`](lab.js), [`lab.css`](lab.css) | The Run button, the sliders and the look of a lab. |

The web page sends the program text to the public service [Compiler Explorer](https://godbolt.org).
The service compiles it with GCC 13 and runs it for a few seconds. It returns up to 32 KB of text.
`Canvas::show()` packs a picture of 160 x 96 pixels into this space.
Google Colab does not permit other sites to show its notebooks inside a page. So the labs open there in a new page.

## Verification

```bash
python interactive_math/cpp/build_labs.py --check
python -m pytest -q interactive_math/cpp/tests
```

The tests compile each lab and run it with each slider at both ends. They also run the cells of each Colab notebook in an empty folder.
