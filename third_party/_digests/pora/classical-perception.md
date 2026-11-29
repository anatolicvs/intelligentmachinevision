# Classical Methods for Perception

Source: <https://porabook.com/book/classical-perception/>. Book part: perception, chapter 8. Notebook folder: `third_party/pora-exercises/ch08/`.

## Core Idea

Raw images and range data hold no explicit structure. The robot must extract it.
The chapter builds a pipeline: filter, detect a feature, describe it, match it, verify the geometry, estimate a pose.
Keep one mental model: a local linear operation finds candidates, and a robust geometric fit removes the wrong ones.
RANSAC and ICP are the two robust fits to remember.
Classical methods stay dominant for instance detection and registration.
They need few examples, give an explicit pose and are open to inspection.

## Chapter Map

```mermaid
flowchart TD
    A[8.1.1 Correlation and convolution filters] --> B[Smoothing: moving average, Gaussian]
    A --> C[Differentiation: central difference, Sobel]
    A --> D[Similarity: SAD, SSD]
    B --> E[8.1.2 Edge detection]
    C --> E
    C --> F[Corner detection: Harris, SIFT]
    F --> G[8.1.3 Descriptors]
    H[8.2.1 Line segmentation] --> H1[Split-and-merge]
    H --> H2[RANSAC]
    H --> H3[Hough transform]
    I[8.2.2 Point cloud registration: ICP]
    D --> J[8.3.1 Template matching and image pyramids]
    G --> K[8.3.2 Bag of visual words]
    G --> L[8.3.3 Instance detection pipeline]
    H2 --> L
    I --> L
    L --> M[Chapters 9 and 10: learned features and detectors]
```

| Section | What it establishes |
|---|---|
| 8.1.1 Image Filtering | Linear spatial filters, masks, padding, separable masks, derivative masks, similarity measures. |
| 8.1.2 Image Feature Detection | Edges by smoothing plus differentiation. Corners, repeatability, distinctiveness. |
| 8.1.3 Image Descriptors | A descriptor makes features comparable across images. A raw pixel window is a poor descriptor. |
| 8.2.1 Line Segmentation | Three algorithms for lines in 2D range data: split-and-merge, RANSAC, Hough transform. |
| 8.2.2 Point Cloud Registration | The registration error and the ICP algorithm with its closed-form SVD step. |
| 8.3.1 Template Matching | Cross-correlation or SAD against a template. Image pyramids for scale. |
| 8.3.2 Bag of Visual Words | An object as a histogram of visual words. |
| 8.3.3 Classical Perception Approaches Today | The instance detection pipeline. Hybrid pipelines with learned features. |

## Key Results

### Correlation filter

A correlation filter replaces each pixel by a weighted sum of its neighbors. Smoothing, differentiation and template matching all build on it.

```math
I'(x, y) = F \circ I = \sum_{i=-\textcolor{#7d6cc4}{N}}^{\textcolor{#7d6cc4}{N}} \sum_{j=-\textcolor{#7d6cc4}{M}}^{\textcolor{#7d6cc4}{M}} \textcolor{#c05192}{F(i, j)}\, \textcolor{#168874}{I(x + i, y + j)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{N, M} &\quad \textcolor{#7d6cc4}{\textbf{half sizes}\text{: the mask spans }(2N+1) \times (2M+1)\text{ pixels}}
\\ \textcolor{#c05192}{F(i, j)} &\quad \textcolor{#c05192}{\textbf{mask weight}\text{: how much neighbor }(i, j)\text{ counts}}
\\ \textcolor{#168874}{I(x + i, y + j)} &\quad \textcolor{#168874}{\textbf{neighbor pixel}\text{: the input image at offset }(i, j)}
\end{aligned}
```

$`I`$ is the image. $`F`$ is the mask (kernel) of size $`(2N+1) \times (2M+1)`$.
Use it for template matching and for each symmetric mask.

### Convolution filter

A convolution filter also sums weighted neighbors, but it mirrors the image indices.

```math
I'(x, y) = F * I = \sum_{i=-N}^{N} \sum_{j=-M}^{M} \textcolor{#c05192}{F(i, j)}\, \textcolor{#168874}{I(x - i, y - j)}, \qquad F * (G * I) = (\textcolor{#c05192}{F * G}) * I
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{F(i, j)} &\quad \textcolor{#c05192}{\textbf{mask weight}\text{: how much neighbor }(i, j)\text{ counts}}
\\ \textcolor{#168874}{I(x - i, y - j)} &\quad \textcolor{#168874}{\textbf{mirrored neighbor}\text{: the input image at offset }(-i, -j)}
\\ \textcolor{#c05192}{F * G} &\quad \textcolor{#c05192}{\textbf{combined mask}\text{: one pass applies both masks}}
\end{aligned}
```

Convolution is associative. Combine a derivative mask and a smoothing mask into one mask first.
Use it when you chain filters.

### Top-left indexing and zero-padding (Example 8.1.1)

With top-left indexing, pixel $`(x, y)`$ is the top-left corner of the window, not its center.

```math
I'(x, y) = F \circ I = \sum_{i=0}^{\textcolor{#7d6cc4}{K}-1} \sum_{j=0}^{\textcolor{#7d6cc4}{L}-1} \textcolor{#c05192}{F(i, j)}\, \textcolor{#168874}{I(x + i, y + j)}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{K, L} &\quad \textcolor{#7d6cc4}{\textbf{mask size}\text{: }K \times L\text{ entries, even or odd}}
\\ \textcolor{#c05192}{F(i, j)} &\quad \textcolor{#c05192}{\textbf{mask weight}\text{: how much neighbor }(i, j)\text{ counts}}
\\ \textcolor{#168874}{I(x + i, y + j)} &\quad \textcolor{#168874}{\textbf{window pixel}\text{: offset }(i, j)\text{ from the corner }(x, y)}
\end{aligned}
```

$`K`$ and $`L`$ are the width and height of the filter.
Pad $`\lfloor K/2 \rfloor`$ zero columns left and right. Pad $`\lfloor L/2 \rfloor`$ zero rows top and bottom.
Use it in an implementation: even and odd masks need no special case, and the output keeps the input size.

### Smoothing masks

A smoothing mask replaces each pixel by a weighted average of its neighborhood. The average suppresses pixel noise.

```math
F_{\text{avg}} = \textcolor{#7d6cc4}{\frac{1}{9}} \begin{bmatrix} 1 & 1 & 1 \\ 1 & 1 & 1 \\ 1 & 1 & 1 \end{bmatrix}, \qquad G_\sigma(x, y) = \frac{1}{2\pi\sigma^2} \exp\left(-\frac{\textcolor{#7d6cc4}{x^2 + y^2}}{2\textcolor{#7d6cc4}{\sigma}^2}\right), \qquad F_{\sigma = 0.85} \approx \textcolor{#7d6cc4}{\frac{1}{16}} \begin{bmatrix} 1 & 2 & 1 \\ 2 & \textcolor{#c05192}{4} & 2 \\ 1 & 2 & 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{9}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: makes the nine equal weights sum to 1}}
\\ \textcolor{#7d6cc4}{x^2 + y^2} &\quad \textcolor{#7d6cc4}{\textbf{squared distance}\text{: of a mask cell from the center}}
\\ \textcolor{#7d6cc4}{\sigma} &\quad \textcolor{#7d6cc4}{\textbf{standard deviation}\text{: the mask width; larger blurs more}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{16}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: the nine integers sum to 16}}
\\ \textcolor{#c05192}{4} &\quad \textcolor{#c05192}{\textbf{center weight}\text{: the largest; weights fall with distance}}
\end{aligned}
```

The Gaussian mask gives more weight to nearer pixels.
Use a smoothing mask before each differentiation.

### Separable masks

A separable mask is the convolution of two smaller masks. Two cheap passes then replace one expensive pass.

```math
F = \textcolor{#c05192}{F_1 * F_2}, \qquad G_\sigma(x, y) = \textcolor{#c05192}{g_\sigma(x) \cdot g_\sigma(y)}, \qquad O(\textcolor{#7d6cc4}{M^2} w h) \to O(\textcolor{#7d6cc4}{2 M} w h)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{F_1 * F_2} &\quad \textcolor{#c05192}{\textbf{two smaller masks}\text{: applied one after the other}}
\\ \textcolor{#c05192}{g_\sigma(x) \cdot g_\sigma(y)} &\quad \textcolor{#c05192}{\textbf{two 1D Gaussians}\text{: one along }x\text{, one along }y}
\\ \textcolor{#7d6cc4}{M^2} &\quad \textcolor{#7d6cc4}{\textbf{cost per pixel}\text{: one pass with the full mask}}
\\ \textcolor{#7d6cc4}{2 M} &\quad \textcolor{#7d6cc4}{\textbf{cost per pixel}\text{: two passes with 1D masks}}
\end{aligned}
```

$`M \times M`$ is the mask size. $`w \times h`$ is the image size.
The moving average mask, the Gaussian mask and the Sobel masks are separable.
Use two 1D passes for large masks.

### Differentiation

The central difference estimates the image derivative from the two neighbors of a pixel. A large derivative marks an intensity jump.

```math
\frac{\partial I}{\partial x} = \frac{\textcolor{#168874}{I(x+1, y) - I(x-1, y)}}{\textcolor{#7d6cc4}{2}}, \qquad \frac{\partial I}{\partial y} = \frac{\textcolor{#168874}{I(x, y+1) - I(x, y-1)}}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{I(x+1, y) - I(x-1, y)} &\quad \textcolor{#168874}{\textbf{change along }x\text{: next pixel minus previous pixel}}
\\ \textcolor{#7d6cc4}{2} &\quad \textcolor{#7d6cc4}{\textbf{pixel distance}\text{: the two neighbors lie 2 pixels apart}}
\\ \textcolor{#168874}{I(x, y+1) - I(x, y-1)} &\quad \textcolor{#168874}{\textbf{change along }y\text{: next pixel minus previous pixel}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../../interactive_math/foundations/03_derivatives_jacobians.py).

The Sobel masks also differentiate the image along $`x`$ and $`y`$, and they smooth in the other direction.

```math
\textcolor{#c05192}{S_x} = \begin{bmatrix} 1 & 0 & -1 \\ \textcolor{#c05192}{2} & 0 & \textcolor{#c05192}{-2} \\ 1 & 0 & -1 \end{bmatrix}, \qquad \textcolor{#c05192}{S_y} = \begin{bmatrix} 1 & \textcolor{#c05192}{2} & 1 \\ 0 & 0 & 0 \\ -1 & \textcolor{#c05192}{-2} & -1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{S_x} &\quad \textcolor{#c05192}{\textbf{Sobel mask for }x\text{: differences along }x\text{, smooths along }y}
\\ \textcolor{#c05192}{2, -2} &\quad \textcolor{#c05192}{\textbf{center weights}\text{: the middle row or column counts twice}}
\\ \textcolor{#c05192}{S_y} &\quad \textcolor{#c05192}{\textbf{Sobel mask for }y\text{: differences along }y\text{, smooths along }x}
\end{aligned}
```

$`S_x`$ and $`S_y`$ are the Sobel masks for a convolution filter. They use more neighbors than the central difference.
Use them for image gradients.

### Similarity measures

SAD and SSD score how different two image windows are. Stereo matching and template matching use them to find corresponding pixels.

```math
\text{SAD} = \sum_{i=-N}^{N} \sum_{j=-M}^{M} \textcolor{#bd601c}{\left| \textcolor{#168874}{I_1(x+i, y+j)} - \textcolor{#168874}{I_2(x'+i, y'+j)} \right|}, \qquad \text{SSD} = \sum_{i=-N}^{N} \sum_{j=-M}^{M} \textcolor{#bd601c}{\left[ \textcolor{#168874}{I_1(x+i, y+j)} - \textcolor{#168874}{I_2(x'+i, y'+j)} \right]^2}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\lvert I_1 - I_2 \rvert} &\quad \textcolor{#bd601c}{\textbf{absolute difference}\text{: counts each gap by its size}}
\\ \textcolor{#168874}{I_1(x+i, y+j)} &\quad \textcolor{#168874}{\textbf{first window}\text{: pixels around }(x, y)\text{ in }I_1}
\\ \textcolor{#168874}{I_2(x'+i, y'+j)} &\quad \textcolor{#168874}{\textbf{second window}\text{: pixels around }(x', y')\text{ in }I_2}
\\ \textcolor{#bd601c}{[I_1 - I_2]^2} &\quad \textcolor{#bd601c}{\textbf{squared difference}\text{: large gaps count much more}}
\end{aligned}
```

Use them to compare a window around $`(x, y)`$ in $`I_1`$ with a window around $`(x', y')`$ in $`I_2`$. A low score means similar.

### Edge detection (Examples 8.1.2 and 8.1.3)

The gradient of the smoothed image is large where the intensity jumps. Here $`S_x`$ and $`S_y`$ name the two derivative images, not the Sobel masks.

```math
\nabla S = \begin{bmatrix} \textcolor{#c05192}{G_{\sigma,x}} * I \\ \textcolor{#c05192}{G_{\sigma,y}} * I \end{bmatrix} = \begin{bmatrix} S_x \\ S_y \end{bmatrix}, \qquad \textcolor{#168874}{\|\nabla S\|} = \sqrt{S_x^2 + S_y^2}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{G_{\sigma,x}} &\quad \textcolor{#c05192}{\textbf{combined mask}\text{: smoothing and }x\text{-derivative in one mask}}
\\ \textcolor{#c05192}{G_{\sigma,y}} &\quad \textcolor{#c05192}{\textbf{combined mask}\text{: smoothing and }y\text{-derivative in one mask}}
\\ \textcolor{#168874}{\|\nabla S\|} &\quad \textcolor{#168874}{\textbf{gradient magnitude}\text{: edge strength, compared with a threshold}}
\end{aligned}
```

1. Combine the Gaussian mask and the derivative mask into $`G_{\sigma,x}`$ and $`G_{\sigma,y}`$.
2. Convolve the image with both masks.
3. Compute the gradient magnitude.
4. Keep the pixels above a threshold.
5. Remove the pixels that are no local maxima. The edges become thin.

Quality criteria: accuracy, localization, single response.

### Corner detection

| Detector | Invariant to | Not invariant to |
|---|---|---|
| Harris | Rotation, linear intensity change. | Scale change, affine change. |
| Harris-Laplacian, SIFT | Scale also. | - |

Quality criteria: repeatability and distinctiveness.

### Split-and-merge (Algorithm 1)

Input: a set $`S`$ of $`N`$ points and a distance threshold $`d \gt0`$. Output: a list $`L`$ of point sets, one per line.

1. Set $`L \leftarrow [S]`$ and $`i \leftarrow 1`$.
2. Fit a line $`(\alpha, r)`$ to the set $`L[i]`$.
3. Find the point $`P \in L[i]`$ with the maximum distance $`D`$ to the line.
4. If $`D \lt d`$, set $`i \leftarrow i + 1`$.
5. If not, split $`L[i]`$ at $`P`$ into $`S_1`$ and $`S_2`$. Set $`L[i] \leftarrow S_1`$ and $`L[i+1] \leftarrow S_2`$.
6. Repeat steps 2 to 5 while $`i \leq \text{length}(L)`$.
7. Merge the collinear sets in $`L`$.

The iterative-end-point-fit variant connects the first and the last point of the set in step 2.
Use it for fast line extraction from ordered range scans with few outliers.

### RANSAC for line extraction (Algorithm 2)

1. Select two points from $`S`$ at random.
2. Fit the line $`l_i`$ through them.
3. Compute the distance of all other points to $`l_i`$.
4. Build the inlier set $`\tilde{S}_i`$: all points with a distance below $`d`$.
5. Store $`l_i`$ and $`\tilde{S}_i`$.
6. Repeat steps 1 to 5 for $`k`$ iterations.
7. Return the set with the most points.

RANSAC succeeds when at least one random pair holds two inliers. These formulas give the number of pairs for a desired success probability.

```math
\textcolor{#c05192}{w} := \frac{\#\text{ inliers}}{\textcolor{#7d6cc4}{N}}, \qquad 1 - \textcolor{#c05192}{p} = \textcolor{#c05192}{(1 - w^2)^k}, \qquad \textcolor{#7d6cc4}{\bar{k}} = \frac{\log(1 - p)}{\log(1 - w^2)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w} &\quad \textcolor{#c05192}{\textbf{inlier ratio}\text{: chance that a random point is an inlier}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{point count}\text{: }\bar{k}\text{ does not depend on it}}
\\ \textcolor{#c05192}{p} &\quad \textcolor{#c05192}{\textbf{desired probability}\text{: at least one pair is outlier-free}}
\\ \textcolor{#c05192}{(1 - w^2)^k} &\quad \textcolor{#c05192}{\textbf{failure probability}\text{: each of the }k\text{ pairs holds an outlier}}
\\ \textcolor{#7d6cc4}{\bar{k}} &\quad \textcolor{#7d6cc4}{\textbf{minimum iteration count}\text{: enough pairs to reach }p}
\end{aligned}
```

$`p`$ is the desired probability of one outlier-free sample. $`w`$ is the inlier ratio. $`\bar{k}`$ is the minimum iteration count.
$`\bar{k}`$ depends on $`w`$ only, not on $`N`$. A brute-force search needs $`N(N-1)/2`$ pairs.
Use RANSAC for each model fit on data with outliers: lines, planes, homographies, structure from motion.

### Hough transform

The Hough transform maps each data point to the set of all lines through it. A parameter pair with many votes marks a line in the data.

```math
\textcolor{#3078db}{b} = -\textcolor{#3078db}{m} \textcolor{#168874}{x_i} + \textcolor{#168874}{y_i}, \qquad x \cos\textcolor{#3078db}{\alpha} + y \sin\textcolor{#3078db}{\alpha} = \textcolor{#3078db}{r}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{b} &\quad \textcolor{#3078db}{\textbf{intercept}\text{: where the line crosses the }y\text{-axis}}
\\ \textcolor{#3078db}{m} &\quad \textcolor{#3078db}{\textbf{slope}\text{: unbounded, so no finite grid covers it}}
\\ \textcolor{#168874}{x_i, y_i} &\quad \textcolor{#168874}{\textbf{data point}\text{: fixed; it votes for each line through it}}
\\ \textcolor{#3078db}{\alpha} &\quad \textcolor{#3078db}{\textbf{normal angle}\text{: direction of the line normal}}
\\ \textcolor{#3078db}{r} &\quad \textcolor{#3078db}{\textbf{distance}\text{: from the origin to the line}}
\end{aligned}
```

1. Discretize the parameter space $`(\alpha, r)`$ with a grid.
2. For each point $`(x_i, y_i)`$, add one vote to each cell on its curve.
3. Select the local maxima of the cells. Each maximum is one line.

A point maps to a line in $`(m, b)`$ space and to a sinusoid in $`(\alpha, r)`$ space.
Use the polar form. The slope $`m`$ has an infinite range.

### Point cloud registration and ICP (Algorithm 3)

Registration finds the rotation and translation that align the source cloud with the reference cloud. The error adds the squared distances to the closest reference points.

```math
\textcolor{#bd601c}{E}(R, t) = \sum_{i=1}^{N} \left\| \textcolor{#3078db}{R} \textcolor{#168874}{p_i} + \textcolor{#3078db}{t} - \textcolor{#168874}{q_i^*} \right\|^2
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{E} &\quad \textcolor{#bd601c}{\textbf{alignment error}\text{: sum of the squared gaps}}
\\ \textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: estimated; it turns the source cloud}}
\\ \textcolor{#168874}{p_i} &\quad \textcolor{#168874}{\textbf{source point}\text{: point }i\text{ of the cloud to align}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: estimated; it shifts the source cloud}}
\\ \textcolor{#168874}{q_i^*} &\quad \textcolor{#168874}{\textbf{closest reference point}\text{: the current match of }p_i}
\end{aligned}
```

$`P = \{p_1, \ldots, p_N\}`$ is the source cloud. $`Q = \{q_1, \ldots, q_M\}`$ is the reference cloud.
$`q_i^*`$ is the closest point in $`Q`$ to $`R p_i + t`$. $`R \in SO(3)`$, $`t \in \mathbb{R}^3`$.

For fixed matches, the best rotation and translation have a closed form. The SVD of the cross-covariance matrix gives them.

```math
\textcolor{#168874}{\bar{p}} = \frac{1}{N} \sum_{i=1}^{N} p_i, \quad \textcolor{#168874}{\bar{q}} = \frac{1}{N} \sum_{i=1}^{N} q_i^*, \quad H = \sum_{i=1}^{N} (p_i - \bar{p})(q_i^* - \bar{q})^T, \quad H = U \Sigma V^T, \quad R = \textcolor{#3078db}{V U^T}, \quad t = \textcolor{#3078db}{\bar{q} - R \bar{p}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\bar{p}} &\quad \textcolor{#168874}{\textbf{source centroid}\text{: mean of the source points}}
\\ \textcolor{#168874}{\bar{q}} &\quad \textcolor{#168874}{\textbf{reference centroid}\text{: mean of the matched reference points}}
\\ \textcolor{#3078db}{V U^T} &\quad \textcolor{#3078db}{\textbf{best rotation}\text{: valid when }\det(V U^T) = +1}
\\ \textcolor{#3078db}{\bar{q} - R \bar{p}} &\quad \textcolor{#3078db}{\textbf{best translation}\text{: moves the rotated }\bar{p}\text{ onto }\bar{q}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/12_icp_procrustes.py`](../../../interactive_math/robotics/12_icp_procrustes.py).

1. Set $`(R, t)`$ to the initial guess, or to $`(I, 0)`$.
2. For each $`p_i`$, find the closest point $`q_i^*`$ to $`R p_i + t`$.
3. Compute the centroids and the cross-covariance matrix $`H`$.
4. Compute the SVD of $`H`$. Set $`R = V U^T`$ and $`t = \bar{q} - R\bar{p}`$.
5. Compute the error $`E`$.
6. Repeat steps 2 to 5 until $`\vert E - E_{\text{prev}}\vert\lt\epsilon`$.

The error decreases monotonically. ICP converges to a local minimum.
A KD-tree reduces the search from $`O(NM)`$ to $`O(N \log M)`$ on average.
Use ICP to refine an alignment that is already approximately correct.

### Template matching and image pyramids

1. Normalize the template $`T`$. Use it as the mask of a correlation filter on the source image $`I`$ (cross-correlation).
2. As an alternative, compute the SAD for each pixel. A low SAD marks a match.
3. For scale, build a Gaussian pyramid: smooth, then subsample. Repeat.
4. Find the object at a coarse level. Refine at finer levels.

### Bag of visual words

1. Search the image for visual words (object subparts).
2. Build the histogram of the visual words.
3. Compare the histogram with the histograms of training images.

### Instance detection pipeline (Section 8.3.3)

1. Detect and describe key points in the query image and in the scene image, for example with SIFT.
2. Match the features by descriptor similarity.
3. Verify the geometry: fit a homography or a rigid transformation with RANSAC. Discard the outlier matches.
4. Estimate the 3D pose of the object relative to the camera.

Use it to find one specific, known object and its pose.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Correlation or convolution filter | The mask fits inside the image. | The output is smaller at the borders. Pad, crop, extend or wrap. |
| Differentiation | Low noise. | Noise hides the intensity jump. Smooth first. |
| Edge threshold | One response per edge. | Thick edges. Suppress the non-maxima. |
| Harris detector | Constant scale. | It is not invariant to scale or affine change. |
| Pixel-window descriptor | Same pose and scale in both images. | It is not invariant and not distinctive. |
| Split-and-merge | Few outliers. | It is fast and not robust to outliers. |
| RANSAC | Enough iterations for the inlier ratio $`w`$. | It is non-deterministic and gives no optimality guarantee. One run extracts one model. |
| RANSAC iteration count | $`w`$ is known. | $`w`$ is an estimate. A low $`w`$ makes $`\bar{k}`$ large. |
| Hough transform | A suitable grid. | The grid trades range against resolution. |
| ICP nearest neighbor | The clouds are near alignment and overlap well. | Wrong correspondences. ICP stops in a wrong local minimum. |
| ICP in general | A good initial transformation. | The result is highly sensitive to the start. Use odometry, inertial sensors or a coarse global registration. |
| Basic ICP | No outliers. | Outlier pairs corrupt the fit. Reject pairs above a distance threshold. |
| Template matching | Same rotation and scale as the template. | It does not handle rotation or scale change. Pyramids help for scale only. |
| Classical instance detection | The object has texture for key points. | Judgment: a single-color cube gives few key points. Use color or shape. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Color and edge filters for a cube detector | Success check on the real arm with the overhead camera. | Judgment: threshold the cube color, take the blob centroid, project it to the table plane with the chapter 6 homography. |
| Same, simulation side | `randomize_contrasting_geom_rgba` in `pick_cube/so101/task.py` keeps cube and floor colors 0.50 apart. | The policy needs contrast, not one color. Select a real cube and mat with strong contrast. |
| Template matching, SAD | Not used directly. | Judgment: a quick wrist-image check "gripper holds the cube" against a stored template of the closed, empty gripper. |
| Gaussian smoothing before subsampling | The real 320 x 240 wrist image becomes a 64 x 64 policy input. | Use an area or Gaussian resize, not row dropping. This is the Gaussian pyramid argument. |
| Convolution, padding, separable masks | First layers of the vision encoder in `SO101PickCubeVision`, ACT and SmolVLA backbones. | Chapter 9 uses these terms again. Do `correlation_filter.ipynb` once. |
| RANSAC | Calibration and success checks: homography and pose fits on noisy detections. | Use `cv2.findHomography` with RANSAC for the board corners. Compute $`\bar{k}`$ for your inlier ratio. |
| RANSAC plane fit | A later depth camera above the table. | Fit the table plane. Points above it are object candidates. |
| ICP | Real-to-sim alignment: a scanned table scene against the MJCF geometry. | Judgment: initialize with the hand-eye result. Refine with open3d ICP. The residual measures the calibration error. |
| ICP with a depth camera | Cube pose from a point cloud against a cube model. | Not needed for the RGB policy. Useful as a ground-truth pose for evaluation. |
| Instance detection pipeline | Fiducial-free pose of a textured object. | Judgment: use it for a textured target object. For the plain cube, use color or a learned mask. |
| Hybrid pipelines with learned features | `examples-monorepo` `mast3r-slam` and `pysfm`: learned or SIFT matches plus geometric verification. | Use these for scene geometry. They follow the same detect, match, verify structure. |
| Learned segmentation in place of classical detection | `examples-monorepo` `sam3`: text prompt to cube masks. | Use the mask centroid as the detection. Verify it with the classical color detector. |
| Registration of 3D maps | `VLSplat` gives 3D boxes per object in the COLMAP frame. | Judgment: register the COLMAP frame to the robot base frame with known points, then ICP. |
| TSDF mesh | `examples-monorepo` `tsdf-rs`. | Align the mesh to the simulation frame with ICP before you make a MuJoCo asset. |
| Split-and-merge, Hough transform on 2D range data | Not used directly. The SO-101 has no lidar. | Useful for a mobile base and for stage 5 (EKF localization with line features). |
| Bag of visual words | Not used directly. | Useful for place recognition in loop closure (chapter 7). |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch08/exercises/correlation_filter.ipynb` | `correlate_image` with top-left indexing and zero-padding. `create_gaussian_filter` with $`\sigma = 0.5`$ and $`\sigma = 2`$. | 1 |
| `ch08/exercises/camera_man_grayscale.jpeg` | Test image for the filters. | Data |
| `ch08/exercises/icp.ipynb` | RANSAC initial estimate (provided), `nearest_neighbor`, `icp`, then the open3d ICP. | 2 |
| `ch08/exercises/bun_zipper.ply`, `bun045.ply` | Full and partial Stanford bunny point clouds. | Data |
| `ch06/sift_feature_matching.ipynb` (complete example) | SIFT detection, description and matching for the instance detection pipeline. | 3 |

Problem 1 has a hand calculation first: four masks on a 3 x 3 image. The ICP notebook uses `ipywidgets` and open3d.

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| What is the difference between correlation and convolution? | Convolution uses reversed image indices. Symmetric masks give identical results. |
| Why smooth before differentiation? | Differentiation alone gives false positives from image noise. |
| On what does the RANSAC iteration count depend? | On the inlier ratio $`w`$ and the desired probability $`p`$, not on the point count $`N`$. |
| What does ICP guarantee? | The error decreases monotonically. ICP reaches a local minimum only. |
| Why are classical methods still used for instance detection? | Few examples are sufficient, the pose is explicit, and the steps are open to inspection. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Szeliski (2010), "Computer Vision: Algorithms and Applications" | Comprehensive introduction to the vision algorithms. |
| Fischler and Bolles (1981) | Original RANSAC paper. |
| Harris and Stephens (1988) | Original corner detector paper. |
| Zhang (1994) | ICP. |
| Lowe (2004) | SIFT descriptors. |
| SuperPoint | Learned detector and descriptor for hybrid pipelines. |
| Siegwart, Nourbakhsh, Scaramuzza (2011) | Classical techniques in robot systems. |
