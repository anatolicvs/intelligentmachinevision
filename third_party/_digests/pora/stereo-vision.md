# Stereo Vision and Structure From Motion

Source: <https://porabook.com/book/stereo-vision/>. Book part: perception, chapter 7. Notebook folder: none (`pora-exercises` has no `ch07`).

## Core Idea

One calibrated image gives a ray for each pixel, not a depth.
Two or more views of the same point give the depth by triangulation.
Stereo vision takes the views at one time with two cameras. Structure from motion (SFM) takes them in sequence with one camera.
Keep one mental model: correspondence first, then triangulation.
Epipolar geometry reduces the correspondence search to one line. Rectification makes that line an image row.
SFM alone cannot recover the absolute scale of the scene.

## Chapter Map

```mermaid
flowchart TD
    A[Chapter 6: K, R, t and calibration] --> B[7.1.1 Epipolar constraint]
    B --> C[Fundamental matrix F and essential matrix E]
    C --> D[Eight-point estimate of F]
    C --> E[Image rectification]
    E --> F[7.2 Correspondence problem]
    F --> G[Triangulation: z = b f / d]
    G --> H[Disparity map]
    C --> I[7.3.1 Two-view geometry: E to R, t, then triangulate]
    I --> J[7.3.2 Sequential SFM: PnP, triangulation, bundle adjustment]
    J --> K[Global SFM]
    J --> L[7.3.3 Visual odometry]
    L --> M[7.3.4 Loop closure and drift]
```

| Section | What it establishes |
|---|---|
| 7.1 Stereo Vision | Two steps: fusion (correspondence) and reconstruction (triangulation). |
| 7.1.1 Epipolar Geometry | Epipolar plane, epipolar lines, epipoles. The search becomes one-dimensional. |
| 7.1.1 Fundamental and essential matrices | $`p^\top F p' = 0`$. $`F`$ from $`n \geq 8`$ correspondences. Rank 2 enforcement. |
| 7.1.1 Image rectification | Epipolar lines become aligned image rows. |
| 7.2 Correspondence and Reconstruction | Why matching fails. The stereo equation. The baseline trade-off. Disparity maps. |
| 7.3 Structure From Motion | $`m`$ projection matrices and $`n`$ points from 2D observations. Scale ambiguity and drift. |
| 7.3.1 Two-View Geometry | $`E = K^\top F K`$, four pose candidates, positive-depth test, linear triangulation. |
| 7.3.2 Sequential Reconstruction | PnP registration, bundle adjustment, sliding window. Global SFM as the alternative. |
| 7.3.3 Visual Odometry | Real-time SFM with a sliding window. Feature-based, direct and hybrid methods. |
| 7.3.4 Loop Closure and Drift Mitigation | Place recognition gives constraints that correct accumulated drift. |

## Key Results

### Epipolar constraint (coplanarity)

The two viewing rays of one scene point and the baseline lie in one plane. The triple product of three vectors in one plane is zero.

```math
\textcolor{#168874}{\overline{Op}} \cdot \left[ \textcolor{#7d6cc4}{\overline{OO'}} \times \textcolor{#168874}{\overline{O'p'}} \right] = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\overline{Op}} &\quad \textcolor{#168874}{\textbf{first ray}\text{: from center }O\text{ through pixel }p}
\\ \textcolor{#7d6cc4}{\overline{OO'}} &\quad \textcolor{#7d6cc4}{\textbf{baseline}\text{: from center }O\text{ to center }O'}
\\ \textcolor{#168874}{\overline{O'p'}} &\quad \textcolor{#168874}{\textbf{second ray}\text{: from center }O'\text{ through pixel }p'}
\end{aligned}
```

$`O`$ and $`O'`$ are the optical centers. $`p`$ and $`p'`$ are the two projections of the scene point $`P`$.
Use it to see why a match must lie on one line.

### Fundamental matrix

The fundamental matrix writes the coplanarity test as one equation in pixel coordinates. The camera matrices link it to the essential matrix.

```math
\textcolor{#168874}{p}^\top \textcolor{#7d6cc4}{F} \textcolor{#168874}{p'} = 0, \qquad F = K^{-\top} \textcolor{#7d6cc4}{E} K'^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p} &\quad \textcolor{#168874}{\textbf{pixel}\text{: homogeneous pixel in the first image}}
\\ \textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{fundamental matrix}\text{: epipolar geometry of the pair, in pixels}}
\\ \textcolor{#168874}{p'} &\quad \textcolor{#168874}{\textbf{matching pixel}\text{: homogeneous pixel in the second image}}
\\ \textcolor{#7d6cc4}{E} &\quad \textcolor{#7d6cc4}{\textbf{essential matrix}\text{: the same geometry, with }K, K'\text{ removed}}
\end{aligned}
```

$`F \in \mathbb{R}^{3 \times 3}`$ has seven degrees of freedom: it has rank 2 and a free scale.
$`K`$ and $`K'`$ are the camera matrices of the two cameras. $`p`$ and $`p'`$ are homogeneous pixels.
Use it when the cameras are not calibrated, or to test a candidate match.

### Essential matrix

The essential matrix encodes the epipolar geometry of two calibrated cameras. It depends only on their relative rotation and translation.

```math
\textcolor{#7d6cc4}{E} = \textcolor{#3078db}{[t]_\times} \textcolor{#3078db}{R} = \begin{bmatrix} 0 & -t_3 & t_2 \\ t_3 & 0 & -t_1 \\ -t_2 & t_1 & 0 \end{bmatrix} R
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{E} &\quad \textcolor{#7d6cc4}{\textbf{essential matrix}\text{: epipolar geometry of calibrated cameras}}
\\ \textcolor{#3078db}{[t]_\times} &\quad \textcolor{#3078db}{\textbf{translation}\text{: }t\text{ as a cross-product matrix}}
\\ \textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: second camera frame to the first}}
\end{aligned}
```

$`R`$ and $`t = [t_1, t_2, t_3]^\top`$ transform points from the second camera frame to the first.
Use it when $`K`$ is known. It gives the relative pose of the two views.

### Epipolar lines and epipoles

The fundamental matrix maps a pixel in one image to a line in the other. In each image, all epipolar lines meet at one point: the epipole.

```math
\textcolor{#168874}{l} = \textcolor{#7d6cc4}{F} \textcolor{#168874}{p'}, \qquad l' = F^\top p, \qquad F^\top \textcolor{#7d6cc4}{e} = 0, \qquad F \textcolor{#7d6cc4}{e'} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{l} &\quad \textcolor{#168874}{\textbf{epipolar line}\text{: where the match of }p'\text{ must lie}}
\\ \textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{fundamental matrix}\text{: maps a pixel to a line}}
\\ \textcolor{#168874}{p'} &\quad \textcolor{#168874}{\textbf{pixel}\text{: homogeneous pixel in the second image}}
\\ \textcolor{#7d6cc4}{e} &\quad \textcolor{#7d6cc4}{\textbf{epipole}\text{: image of center }O'\text{ in the first view}}
\\ \textcolor{#7d6cc4}{e'} &\quad \textcolor{#7d6cc4}{\textbf{epipole}\text{: image of center }O\text{ in the second view}}
\end{aligned}
```

$`l`$ and $`l'`$ are the epipolar lines. $`e`$ and $`e'`$ are the epipoles.
Use the lines to restrict the search. The epipole equations show that $`F`$ is singular.

### Estimate of the fundamental matrix from correspondences

Each correspondence turns the epipolar constraint into one linear equation in the nine entries of $`F`$.

```math
\textcolor{#168874}{\begin{bmatrix} u u' & u v' & u & v u' & v v' & v & u' & v' & 1 \end{bmatrix}} \textcolor{#7d6cc4}{f} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{[u u' \;\; \cdots \;\; 1]} &\quad \textcolor{#168874}{\textbf{data row}\text{: built from one match }(u, v), (u', v')}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{unknown vector}\text{: the 9 entries of }F\text{, row by row}}
\end{aligned}
```

With more than eight noisy matches, no nonzero $`f`$ solves all equations exactly. The estimate takes the unit vector with the smallest residual.

```math
\min_f \textcolor{#bd601c}{\|W f\|^2} \quad \text{subject to} \quad \textcolor{#7d6cc4}{\|f\|^2 = 1}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|W f\|^2} &\quad \textcolor{#bd601c}{\textbf{squared residual}\text{: how far the stacked equations miss zero}}
\\ \textcolor{#7d6cc4}{\|f\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{scale fix}\text{: excludes the trivial answer }f = 0}
\end{aligned}
```

$`p = [u, v, 1]^\top`$, $`p' = [u', v', 1]^\top`$. $`f`$ is the vectorized $`F`$. $`W`$ stacks one row per correspondence.

1. Collect $`n \geq 8`$ correspondences.
2. Stack the rows into $`W`$.
3. Take $`f`$ as the eigenvector of $`W^\top W`$ with the smallest eigenvalue.
4. Reshape $`f`$ into $`\tilde{F}`$.
5. Compute the SVD of $`\tilde{F}`$.
6. Set the smallest singular value to zero. The result has rank 2.

Use it as the first step of each two-view reconstruction.

### Stereo equation

For a rectified pair, similar triangles give the depth of a matched point from its disparity. A stereo camera uses it to turn each match into metric depth.

```math
\textcolor{#3078db}{z} = \frac{\textcolor{#7d6cc4}{b} \textcolor{#7d6cc4}{f}}{\textcolor{#168874}{d}}, \qquad d := p_u - p_u'
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{z} &\quad \textcolor{#3078db}{\textbf{depth}\text{: distance along the parallel optical axes}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{baseline}\text{: distance between the two optical centers}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: same unit as the disparity }d}
\\ \textcolor{#168874}{d} &\quad \textcolor{#168874}{\textbf{disparity}\text{: horizontal shift of the match between the images}}
\end{aligned}
```

$`z`$ is the depth. $`b`$ is the baseline. $`f`$ is the focal length. $`d`$ is the disparity.
Use it for a rectified pair with parallel optical axes.
The depth resolution decreases quadratically with distance. A larger baseline helps far objects and adds occlusions.

### SFM projection relations

SFM explains each observed pixel as a projection of one fixed 3D point.

```math
\textcolor{#168874}{p_{j,k}^h} = \textcolor{#7d6cc4}{\mathcal{P}_k} \textcolor{#3078db}{P_j^h}, \qquad \mathcal{P}_k = \textcolor{#7d6cc4}{K} \textcolor{#3078db}{[R_k \; t_k]}, \qquad j = 1, \ldots, n, \;\; k = 1, \ldots, m
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p_{j,k}^h} &\quad \textcolor{#168874}{\textbf{observed pixel}\text{: point }j\text{ in image }k\text{, homogeneous}}
\\ \textcolor{#7d6cc4}{\mathcal{P}_k} &\quad \textcolor{#7d6cc4}{\textbf{projection matrix}\text{: maps a 3D point into image }k}
\\ \textcolor{#3078db}{P_j^h} &\quad \textcolor{#3078db}{\textbf{3D point}\text{: unknown scene point }j\text{, homogeneous}}
\\ \textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{camera matrix}\text{: known and the same for all images}}
\\ \textcolor{#3078db}{[R_k \; t_k]} &\quad \textcolor{#3078db}{\textbf{camera pose}\text{: unknown rotation and translation of image }k}
\end{aligned}
```

$`m`$ images observe $`n`$ fixed 3D points $`P_j`$. $`K`$ is constant and known. $`R_k`$, $`t_k`$ differ per image.
Use it to state the SFM unknowns: $`m`$ poses and $`n`$ points.

### Two-view reconstruction

With known intrinsics, the essential matrix follows from $`F`$. A pixel and the projection of its 3D point are parallel vectors. Their cross product is zero, and this equation is linear in the point.

```math
\textcolor{#7d6cc4}{E} = K^\top F K, \qquad \begin{bmatrix} \textcolor{#168874}{(p_{j,1} \times)} \textcolor{#7d6cc4}{\mathcal{P}_1} \\ (p_{j,2} \times) \mathcal{P}_2 \end{bmatrix} \textcolor{#3078db}{P_j} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{E} &\quad \textcolor{#7d6cc4}{\textbf{essential matrix}\text{: }F\text{ with the camera matrix removed}}
\\ \textcolor{#168874}{(p_{j,1} \times)} &\quad \textcolor{#168874}{\textbf{observed pixel}\text{: skew matrix of match }j\text{ in view 1}}
\\ \textcolor{#7d6cc4}{\mathcal{P}_1} &\quad \textcolor{#7d6cc4}{\textbf{projection matrix}\text{: maps a 3D point into view 1}}
\\ \textcolor{#3078db}{P_j} &\quad \textcolor{#3078db}{\textbf{3D point}\text{: unknown scene point of match }j}
\end{aligned}
```

$`(p \times)`$ is the skew-symmetric matrix of the homogeneous pixel $`p`$.

1. Estimate $`F`$ from the correspondences.
2. Compute $`E = K^\top F K`$.
3. Decompose $`E`$. The result is four candidates for $`(R, t)`$.
4. Triangulate the points with each candidate.
5. Keep the candidate that gives positive depth in both views.
6. Solve the linear triangulation system for each match with the SVD.

Use it to start an SFM reconstruction.

### Sequential SFM

1. Reconstruct the first two views.
2. Select the next image. Prefer the image with the most correspondences to the current reconstruction.
3. Estimate its pose $`(R_k, t_k)`$ with perspective-n-point (PnP) from 2D-to-3D correspondences.
4. Triangulate new points with the earlier registered views.
5. Run local bundle adjustment over a sliding window of recent images.
6. Repeat steps 2 to 5 for all images.
7. Run one global bundle adjustment at the end.

### Bundle adjustment

Bundle adjustment refines all camera poses and all 3D points together. It minimizes the total reprojection error over all observations.

```math
\min_{\textcolor{#3078db}{\{R_k, t_k\}}, \textcolor{#3078db}{\{P_j\}}} \; \sum_k \sum_{j \in \mathcal{V}_k} \left\| \textcolor{#168874}{p_{j,k}} - \textcolor{#7d6cc4}{\pi}(K, R_k, t_k, P_j) \right\|^2
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\{R_k, t_k\}} &\quad \textcolor{#3078db}{\textbf{camera poses}\text{: rotation and translation of each view}}
\\ \textcolor{#3078db}{\{P_j\}} &\quad \textcolor{#3078db}{\textbf{3D points}\text{: the structure in structure from motion}}
\\ \textcolor{#168874}{p_{j,k}} &\quad \textcolor{#168874}{\textbf{observed pixel}\text{: point }j\text{ as seen in view }k}
\\ \textcolor{#7d6cc4}{\pi} &\quad \textcolor{#7d6cc4}{\textbf{projection}\text{: predicts the pixel of }P_j\text{ in view }k}
\end{aligned}
```

$`p_{j,k}`$ is the observed projection of point $`P_j`$ in view $`k`$. $`\mathcal{V}_k`$ is the set of points visible in view $`k`$.
$`\pi`$ is the projection function.
Use it to keep poses and points consistent. A global run after each image is too expensive.

### Method comparison

| Method | Views | Output | Speed |
|---|---|---|---|
| Stereo vision | Two cameras, one instant, fixed baseline. | Metric depth, dense disparity map. | Real time. |
| Sequential SFM | One moving camera. | Poses and points, no absolute scale. | Offline or windowed. |
| Global SFM | All image pairs in an epipolar graph. | All poses by rotation and translation averaging, then points. | Large optimization. |
| Visual odometry | Sliding window of recent frames. | Robot motion at camera frame rate. | Real time, local accuracy only. |

| Visual odometry type | Principle | Weak point |
|---|---|---|
| Feature-based | Tracks distinctive features across frames. | Fails in textureless environments. |
| Direct | Minimizes photometric error on raw pixel intensities. | Needs a good initialization and small motion between frames. |
| Hybrid | Features for robustness, direct alignment for accuracy. | More complex. |

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Epipolar constraint | Both views see the same static point. | A wrong match on the epipolar line still passes the constraint. |
| Linear estimate of $`F`$ | $`n \geq 8`$ correct correspondences. | The raw result does not have rank 2. Enforce it with the SVD. |
| Correspondence search | Visible, textured, distinctive surfaces. | Occlusions, repetitive patterns, uniform regions and perspective distortion give wrong or no matches. |
| Stereo equation | Rectified pair, parallel axes, known baseline $`b`$. | A calibration error shifts the rows. The disparity is then wrong. |
| Stereo depth | The object is near, compared with the baseline. | Far objects give small disparities. Depth error grows quadratically with distance. |
| Large baseline | Both cameras see the point. | Occlusions increase. One camera cannot see points that the other sees. |
| Disparity map | Regularization handles ambiguous regions. | Occluded regions have no correspondence. Depth edges blur without care. |
| SFM | Fixed 3D points. Known, constant $`K`$. | The absolute scale is ambiguous. Images alone cannot fix it. |
| Sequential SFM | Errors stay small. | Errors accumulate into drift over long sequences. |
| Global SFM | Clean pairwise matches. | It is less robust to outliers than incremental methods. |
| Direct visual odometry | Good initialization, small motion between frames. | A fast camera motion breaks the photometric alignment. |
| Loop closure | The system recognizes a revisited place. | A change of viewpoint or lighting hides the place. |

Scale fixes that the chapter names: known scene dimensions, an IMU (visual-inertial odometry), or a stereo pair.

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Stereo vision with a fixed baseline | Not used directly. The wrist camera and the overhead camera are no rectified pair. | Judgment: their baseline is large and their views differ too much for dense matching. |
| Triangulation from two calibrated views | Real-arm success check with the overhead camera and the wrist camera. | Judgment: detect the cube center in both images. Triangulate with the two projection matrices from chapter 6. Compare with the 0.05 m success threshold. |
| Epipolar constraint | Check of the hand-eye calibration. | Judgment: compute $`F`$ from both calibrations at one arm pose. Draw the epipolar line of the cube pixel in Rerun. |
| Stereo equation $`z = bf/d`$ | A later RealSense D-series camera is a stereo infrared sensor. | Use the equation to estimate its depth error at the table distance before you buy it. |
| Depth error grows quadratically | Same. `render_depth=False` in `so101_pick_cube_pixels_env` today. | If you add depth to the policy, add depth noise that grows with $`z^2`$ in simulation (Judgment). |
| Motion stereo with the wrist camera | Wrist camera plus forward kinematics gives $`R`$, $`t`$ between two arm poses. | Judgment: this gives metric depth of a static cube with one camera. Backlash limits the pose accuracy. |
| SFM scale ambiguity | Real-to-sim capture of the table scene. | Put an object of known size in the scene. Scale the reconstruction with it. |
| Sequential SFM, bundle adjustment | `examples-monorepo` `pysfm`: COLMAP through pycolmap. | Run `pysfm-vid-recon-demo` on a phone video of the workspace. It writes a COLMAP model and a recording. |
| SFM poses as input | `VLSplat` reads `images/` and `sparse/0/`. | Give it the `pysfm` output. The result is an object-level 3D map of the table. |
| Visual odometry and dense SLAM | `examples-monorepo` `mast3r-slam`, `dpvo`, `metrictrail`. | Use `mast3r-slam` for dense table geometry. Use `metrictrail` when you need metric scale. |
| Loss of tracking | `mast3r-slam` README: tracking does not recover after loss. | Move the camera slowly. Keep textured objects in view. |
| Learned depth in place of stereo | `examples-monorepo` `monoprior` (MoGe-2 metric depth), `zipdepth`. | Judgment: use it for a coarse wrist depth. Validate it against a triangulated cube position first. |
| Mesh from depth and poses | `examples-monorepo` `tsdf-rs`. | Fuse depth with known $`K`$ and pose. The repo has no MuJoCo export. |
| Loop closure | Not used directly. The arm workspace is small and the base is fixed. | Useful for a mobile base and for stage 5 (`pora-exercises/ch14`). |
| Visual odometry for robot motion | Not used directly. Joint encoders give the arm pose. | Useful for flying, legged and wheeled robots. |

The RL policy in `SO101PickCubeVision` uses one 64 x 64 wrist RGB image and no explicit depth.
Judgment: the policy must infer depth from apparent cube size. The `geom_size` randomization of the cube makes this harder.

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| None for this chapter | `third_party/pora-exercises` has no `ch07` folder. The chapter has no exercise section. | - |
| `ch06/sift_feature_matching.ipynb` (related, complete example) | Feature matches: the input of the $`F`$ estimate. | 1 |
| `ch06/exercises/camera_extrinsics.ipynb` (related) | Homogeneous least squares with the SVD: the same solver as for $`F`$. | 2 |
| Own script (Judgment) | Eight-point $`F`$ and linear triangulation on the SIFT matches of `ch06/sift_images/`. | 3 |

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| Why does the epipolar constraint help matching? | It reduces the search from two dimensions to one line. |
| How many degrees of freedom has $`F`$? | Seven. It has a free scale and rank 2. |
| How does depth depend on disparity? | $`z = bf/d`$. Depth is inversely proportional to disparity. |
| What can SFM not recover from images alone? | The absolute scale of the scene. |
| Why a sliding window in bundle adjustment? | A global optimization after each image is too expensive. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Siegwart, Nourbakhsh, Scaramuzza (2011), "Introduction to Autonomous Mobile Robots" | Stereo vision and SFM with algorithms and implementations. |
| Forsyth and Ponce (2011), "Computer Vision: A Modern Approach" | Comprehensive textbook treatment. |
| Fusiello et al. (2000) | Epipolar geometry and rectification. |
| Loop and Zhang (1999) | Rectification for multi-view reconstruction. |
