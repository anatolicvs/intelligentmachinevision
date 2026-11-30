# ch08-correlation-filter

Notebook: `pora_solutions/ch08/exercises/correlation_filter.ipynb` (Problem 1 of chapter 8, parts 2 and 3).
Chapter files: `third_party/_digests/pora/classical-perception.md` and `third_party/_web/pora/classical-perception.md`.

## The idea

A mask is a small table of weights, here 3 x 3.
The correlation filter puts the mask on each position of the image.
At each position it multiplies each weight with the pixel below it and adds the 9 products.
That sum is one pixel of the new image.
The weights decide the effect: weights that sum to 0 find edges, positive weights that sum to 1 blur.
The Gaussian mask is a blur mask whose weights fall with the distance from the center pixel.

| Term | Meaning in this note |
|---|---|
| image | The grayscale input `I`, 256 x 256 pixels, type `uint8`. |
| mask | The filter `F` with `K` rows and `L` columns. The book also says "kernel". |
| window | The `K` x `L` image area below the mask at one position. |
| result | The filtered image `I'`. |

## Blocks

### Block 0: `correlate_image` (Exercise 1.2)

| Item | Content |
|---|---|
| What the exercise asks | Correlate a grayscale image `(N, M)` with a mask `(K, L)`. Return a result of shape `(N-K+1, M-L+1)`. |
| Approach | Convert the image to `float64`. Loop over the `K * L` mask entries. For each entry, add `F[i, j]` times the image slice that starts at `(i, j)`. |
| Key formula | Equation 8.3 in Example 8.1.1 (Section 8.1.1), top-left indexing. See below. |
| Chapter section | Section 8.1.1, "Image Filtering", Example 8.1.1 "Practical tricks for image filtering". |

Equation 8.3 computes one result pixel from the window below the mask.
A robot uses this step to find edges and to blur camera images.

```math
I'(x, y) = \sum_{i=0}^{\textcolor{#7d6cc4}{K-1}} \sum_{j=0}^{\textcolor{#7d6cc4}{L-1}} \textcolor{#c05192}{F(i, j)}\, \textcolor{#168874}{I(x + i, y + j)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{K-1} &\quad \textcolor{#7d6cc4}{\textbf{mask rows}\text{: last row index of the mask}}
\\ \textcolor{#7d6cc4}{L-1} &\quad \textcolor{#7d6cc4}{\textbf{mask columns}\text{: last column index of the mask}}
\\ \textcolor{#c05192}{F(i, j)} &\quad \textcolor{#c05192}{\textbf{mask weight}\text{: multiplies the pixel below it}}
\\ \textcolor{#168874}{I(x + i, y + j)} &\quad \textcolor{#168874}{\textbf{image pixel}\text{: input pixel below mask cell } (i, j)}
\end{aligned}
```

Pixel `(x, y)` is at row `x` and column `y`.
The slice `image[i:i+H, j:j+W]` holds `I(x+i, y+j)` for all result pixels `(x, y)` at one time.
Thus the two sums of Equation 8.3 become two short loops over `i` and `j`.
A loop over all 64 516 result pixels gives the same numbers but is much slower in Python.

Three facts that the notebook text leaves open:

- The notebook formula shows `F(x, y)`. This is a misprint. Equation 8.3 of the book has `F(i, j)`.
- The docstring fixes the result shape to `(N-K+1, M-L+1)`. Thus the function does not pad.
- Example 8.1.1 also describes zero-padding. To keep the image size, pad first: `correlate_image(np.pad(image, 1), mask)` for a 3 x 3 mask.

Common mistakes:

| Mistake | Effect | Seen in |
|---|---|---|
| The result array has the type of the image (`np.zeros_like(image)`, `uint8`). | Negative sums and sums above 255 wrap around modulo 256. The error is up to 768 gray levels. | `mutation_test.py` |
| The code flips the mask. | This is a convolution (Equation 8.2). The two notebook masks are symmetric, so the plot does not show the mistake. | `mutation_test.py` |
| The result has the size of the image without padding. | The index `x + i` leaves the image at the last rows and columns. | Shape check |
| The code exchanges rows and columns for a mask that is not square. | The shape is wrong for a 2 x 3 mask. | Shape check |

### Block 1: `create_gaussian_filter` (Exercise 1.3)

| Item | Content |
|---|---|
| What the exercise asks | Build a normalized 3 x 3 Gaussian mask for a given `sigma`. |
| Approach | Make the offsets `[-1, 0, 1]`. Build the grids `x` and `y` with `np.meshgrid`. Sample `G_sigma(x, y)`. Divide by the sum of the 9 samples. |
| Key formula | The Gaussian function of Section 8.1.1, "Gaussian smoothing filter". See below. |
| Chapter section | Section 8.1.1. The book samples the function "about the center pixel": the center cell is `G_sigma(0, 0)`. |

The Gaussian function gives a weight that falls with the distance from the center pixel.
The division makes the 9 mask weights sum to 1, so the blur keeps the brightness.

```math
G_\sigma(x, y) = \textcolor{#7d6cc4}{\frac{1}{2\pi\sigma^2}} \exp\left(-\frac{\textcolor{#3078db}{x^2 + y^2}}{2\textcolor{#bd601c}{\sigma}^2}\right), \qquad \textcolor{#c05192}{F(i, j)} = \frac{G_\sigma(i, j)}{\textcolor{#7d6cc4}{\sum_{a=-1}^{1} \sum_{b=-1}^{1} G_\sigma(a, b)}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{2\pi\sigma^2}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: keeps the volume under the surface at 1}}
\\ \textcolor{#3078db}{x^2 + y^2} &\quad \textcolor{#3078db}{\textbf{squared distance}\text{: offset of the cell from the center}}
\\ \textcolor{#bd601c}{\sigma} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: how wide the blur is}}
\\ \textcolor{#c05192}{F(i, j)} &\quad \textcolor{#c05192}{\textbf{mask weight}\text{: normalized sample at cell } (i, j)}
\\ \textcolor{#7d6cc4}{\sum_{a=-1}^{1} \sum_{b=-1}^{1} G_\sigma(a, b)} &\quad \textcolor{#7d6cc4}{\textbf{sample sum}\text{: total of the 9 samples}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py).

The factor $`1 / (2\pi\sigma^2)`$ cancels in the division. The code keeps it to match the formula of the book.

Common mistakes:

| Mistake | Effect |
|---|---|
| The offsets are `[0, 1, 2]`. | The largest weight is in the top-left cell. The filter moves the image and blurs it unevenly. |
| No normalization. | The 9 samples sum to 1.028 for `sigma = 0.5` and to 0.304 for `sigma = 2`. The second image becomes dark (mean 36 in place of 119). |
| Normalization with $`1 / (2\pi\sigma^2)`$ only. | That factor normalizes the continuous function on the full plane. It does not normalize 9 samples. |

Answer to the question of Problem 1.3, "impact of varying sigma":

- A small `sigma` puts almost all weight on the center pixel. The image stays almost unchanged.
- A large `sigma` makes the 9 weights almost equal. The mask approaches the moving average mask `1/9`.
- The blur grows with `sigma`, but a 3 x 3 mask limits it. A pixel that is 2 pixels away has no effect.

| `sigma` | Center weight | Edge weight | Corner weight |
|---|---|---|---|
| 0.5 | 0.61935 | 0.08382 | 0.01134 |
| 0.85 | 0.24972 | 0.12500 | 0.06257 |
| 2.0 | 0.13080 | 0.11543 | 0.10187 |
| Moving average | 0.11111 | 0.11111 | 0.11111 |

### Hand calculation of Problem 1.1 (not in the notebook)

The code gives these results for the zero-padded 3 x 3 image of the book. Each agrees with a calculation by hand.

| Mask | Result `I'` | Effect |
|---|---|---|
| One in the center | `[[7, 4, 1], [8, 5, 2], [9, 6, 3]]` | Identity. With padding and top-left indexing, the center cell of the mask is on pixel `(x, y)`. |
| One in the top-left cell | `[[0, 0, 0], [0, 7, 4], [0, 8, 5]]` | Moves the image one pixel down and one pixel right. |
| `[[1, 1, 1], [0, 0, 0], [-1, -1, -1]]` | `[[-13, -15, -7], [-4, -6, -4], [13, 15, 7]]` | Row above minus row below: a vertical derivative that finds horizontal edges. `F'` does the same for columns and finds vertical edges. |
| `1/16 [[1, 2, 1], [2, 4, 2], [1, 2, 1]]` | `1/16 [[57, 52, 21], [84, 80, 36], [69, 68, 33]]` | Gaussian blur. `F'` (moving average) weights all 9 pixels equally. |

## Verification

"Done when" in `third_party/TEACHING.md`, section 6, step C4: "Your filter blurs the test image."
Check script: `pora_solutions/_notes/_review/ch08-correlation-filter/check_correlation_filter.py`. It takes the two functions from the notebook file. All 48 checks pass.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run (`run-one`) | `"ok": true` | `"ok": true`, 2 of 2 blocks filled | Yes |
| Diff against upstream notebook | Changes only between the markers | 21 lines added, 4 removed, all between the markers | Yes |
| Result shape for 3x3, 2x2, 2x3, 3x2, 5x1 masks | `(N-K+1, M-L+1)` | `(254, 254)`, `(255, 255)`, `(255, 254)`, `(254, 255)`, `(252, 256)` | Yes |
| `scipy.signal.correlate2d(..., mode="valid")`, both edge masks | Max abs error < 1e-9 | 0.0 | Yes |
| Same, random 3 x 4 mask that is not symmetric | Max abs error < 1e-9 | 2.6e-13 | Yes |
| Correlation, not convolution (random 3 x 4 mask) | Differs from `convolve2d` | Max difference 1010.3 | Yes |
| `cv2.filter2D` interior, both edge masks | Max abs error < 1e-9 | 0.0 | Yes |
| Literal four-loop Equation 8.3 on a 7 x 9 image | Max abs error < 1e-12 | 0.0 | Yes |
| Hand calculation, 4 masks of Problem 1.1 | The table above | Identical | Yes |
| `uint8` input against `float64` input | Identical | Identical | Yes |
| Edge response has both signs | Min < 0 < max | Min -620, max 754, `float64` | Yes |
| Input image unchanged | Identical | Identical | Yes |
| Edge masks on a flat image | 0 | 0.0 and 0.0 | Yes |
| Horizontal mask on a horizontal line, on a vertical line | 6 and 0 | 6 and 0 | Yes |
| Vertical mask on a vertical line, on a horizontal line | 6 and 0 | 6 and 0 | Yes |
| Gaussian mask: shape and sum, `sigma` = 0.5, 0.85, 2.0 | `(3, 3)`, sum 1 | `(3, 3)`, sum 1.000000000000000 | Yes |
| Gaussian mask: symmetric, largest weight in the center | True | True | Yes |
| Ratio edge/center $`= e^{-1/(2\sigma^2)}`$, `sigma` = 0.5, 0.85, 2.0 | 0.135335, 0.500553, 0.882497 | 0.135335, 0.500553, 0.882497 | Yes |
| Ratio corner/center $`= e^{-1/\sigma^2}`$, `sigma` = 0.5, 0.85, 2.0 | 0.018316, 0.250553, 0.778801 | 0.018316, 0.250553, 0.778801 | Yes |
| Outer product of `cv2.getGaussianKernel(3, sigma)` | Max abs error < 1e-12 | 1.1e-16 or less | Yes |
| Separable mask (Section 8.1.1): matrix rank | 1 | 1 | Yes |
| Book mask for `sigma = 0.85`: `1/16 [[1, 2, 1], [2, 4, 2], [1, 2, 1]]` | Max abs error < 1e-3 ("approximately") | 2.8e-4 | Yes |
| `sigma = 1000` gives the moving average mask | Max abs error < 1e-6 | 7.4e-8 | Yes |
| `sigma = 0.05` gives the identity mask | Max abs error < 1e-12 | 1.4e-87 | Yes |
| Blur: variance of the Laplacian (original, 0.5, 2.0) | Falls | 2255.0 > 930.1 > 177.0 | Yes |
| Blur: mean absolute neighbor difference | Falls | 17.38 > 13.11 > 8.78 | Yes |
| Blur: standard deviation of the gray values | Falls | 62.63 > 61.41 > 60.01 | Yes |
| Blur keeps the mean brightness | Difference < 0.1 gray level | 118.407, 118.406, 118.404 | Yes |
| Blur keeps the gray range | Inside [0, 255] | [5.9, 247.1] | Yes |
| `cv2.GaussianBlur` 3 x 3 interior, `sigma` = 0.5 and 2.0 | Max abs error < 1e-9 | 8.5e-14 | Yes |
| Gaussian mask on a constant image (37) | 37 everywhere | 37.000000000000 | Yes |
| Mutation: `uint8` result array | The check must fail | Error 768 against scipy | Yes |
| Mutation: Gaussian mask without normalization | The check must fail | Sum 1.028 and 0.304 | Yes |

Limit of the notebook as a test: the two edge masks and the Gaussian mask are symmetric.
A convolution gives the same three plots. Only the random mask in the check script separates the two.

## What to look at in the output

Executed copy: `pora_solutions/_executed/ch08/exercises/correlation_filter.ipynb`.
The default `run-one` sets the `Agg` backend and stores no pictures.
This command stores the pictures in the executed copy:

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch08/exercises/correlation_filter.ipynb --timeout 3000
```

| Plot | What shows success |
|---|---|
| Cell 6, "Horizontally Filtered Image" | Mid-gray background (value 0). Bright and dark lines at horizontal structures: the horizon, the shoulder, the camera body. The tripod legs are faint. |
| Cell 6, "Vertically Filtered Image" | Mid-gray background. Strong lines at vertical structures: the tripod legs, the tower, the edge of the coat. The horizon is gone. |
| Cell 10, "Gaussian Blur sigma = 0.5" | Almost identical to the original. The grass texture is a little softer. |
| Cell 10, "Gaussian Blur sigma = 2.0" | Much softer: the grass texture and the fine camera details lose contrast. The brightness is the same as in the original. |

Signs of an error: a noisy black-and-white edge image (wrap-around of `uint8`), or a dark `sigma = 2.0` image (no normalization).
Copies of the two plots: `pora_solutions/_notes/_review/ch08-correlation-filter/cell6_0.png` and `cell10_0.png`.

## Run time

| Step | Time |
|---|---|
| Full notebook with `run-one` | 5 to 7 s (3 runs: 6.8 s, 4.8 s and 6.0 s), most of it kernel start |
| Check script | About 2 s |

No training. The 40 minute limit does not apply.

## Link to the SO-101 pipeline

The deploy loop crops the wrist camera frame and shrinks it to 16 x 16 pixels.
Source: `third_party/SIM2REAL.md`, section 12, step 5.
A shrink step must average neighbor pixels first, as the Gaussian mask does here.
Section 8.3.1 of the book calls the smooth-then-subsample sequence a Gaussian pyramid.
The same sliding-mask operation is the first layer of the CNN encoder of the vision policy (`ch09/exercises/cnn.ipynb`).
