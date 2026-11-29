# ch06-camera-calibration

Notebooks: `pora_solutions/ch06/exercises/camera_extrinsics.ipynb` (Exercise 1) and `camera_intrinsics.ipynb` (Exercise 2).
All six blocks are in `pora_solutions/ch06/exercises/camera_calibration.py`. The two notebooks have no block.
Chapter files: `third_party/_digests/pora/camera-models.md` and `third_party/_web/pora/camera-models.md`.
All equation numbers below are from chapter 6 of the book, "Camera Models and Calibration".

## The idea

A camera turns a 3D point into a pixel. The full rule is one line: $`p^h = K [R \; t] P_W^h`$ (Equation 6.17).

```math
\textcolor{#168874}{p^h} = \textcolor{#7d6cc4}{K} \textcolor{#3078db}{[R \; t]} \textcolor{#168874}{P_W^h}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p^h} &\quad \textcolor{#168874}{\textbf{pixel point}\text{: }(u, v, 1)\text{ times the depth of the point}}
\\ \textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{camera matrix}\text{: focal lengths, skew and image center}}
\\ \textcolor{#3078db}{[R \; t]} &\quad \textcolor{#3078db}{\textbf{pose}\text{: rotation and position of the board frame}}
\\ \textcolor{#168874}{P_W^h} &\quad \textcolor{#168874}{\textbf{world point}\text{: a board corner, with a 1 appended}}
\end{aligned}
```

$`K`$ describes the camera itself: focal length and image center. $`R`$ and $`t`$ say where the camera is.
A chessboard is a ruler that the camera can see. We know each corner position on the board to the millimeter.
For a flat board the rule shrinks to a 3 x 3 table $`H`$, the homography (Equation 6.26).
One image gives one $`H`$. Three or more $`H`$ give $`K`$. One $`H`$ and $`K`$ give $`R`$ and $`t`$.
Each of these three steps is one SVD: "find the unit vector that a matrix makes as small as possible".

```mermaid
flowchart LR
    A[Block 0: board corners X, Y in meters] --> C[Block 2: homography H]
    B[Block 1: pixel corners u, v] --> C
    C -->|9 images, 9 H| D[Block 3: camera matrix K]
    C -->|1 image, 1 H| E[Block 4: R and t]
    D --> E
    E --> F[Block 5: project board corners to pixels]
    D --> F
    F --> G[Blue dots sit on the red crosses]
```

| Term | Meaning in this note |
|---|---|
| corner | An inner corner of the chessboard: a point where four squares meet. The board has 9 x 7 = 63 corners. |
| world point | A corner in the board frame, $`(X_W, Y_W, 0)`$, in meters. One square is 0.0205 m. |
| pixel point | The same corner in the image, $`(u, v)`$. $`u`$ grows to the right. $`v`$ grows down. |
| homography $`H`$ | The 3 x 3 matrix that sends $`[X_W, Y_W, 1]`$ to a pixel point. The code also calls it `M`. |
| camera matrix $`K`$ | The 3 x 3 matrix of the five intrinsic parameters $`\alpha, \beta, \gamma, u_0, v_0`$ (Equation 6.11). |
| pose | $`R`$ and $`t`$: the rotation and the position of the board frame, seen from the camera (Equation 6.15). |
| RMS | Root mean square of the pixel distance between a measured corner and a projected corner. |

## Blocks

### Block 0: `generate_chessboard_3D_world_coordinates` (Exercise 1.1, item 1)

| Item | Content |
|---|---|
| What the exercise asks | Return `X_world`, `Y_world`, `Z_world`, each of shape `(63,)`. Order: left-to-right, top-to-bottom. |
| Approach | Put the world frame on the board. Build the 9 column positions and the 7 row positions. Combine them with `np.meshgrid`. Flatten row by row. Set `Z_world` to zero. |
| Key formula | $`Z_W = 0`$ for each corner, and $`\tilde{P}_W^h = [X_W \; Y_W \; 1]^\top`$ (Equation 6.27). |
| Chapter section | Section 6.5.2, "A Flexible Camera Calibration Method". |

The origin is the bottom-left corner. $`X`$ points to the right. $`Y`$ points up.
Thus the top row has the largest $`Y`$, and the row positions are reversed with `[::-1]`.
The check below the block wants exactly this: `X_world[0] <= X_world[-1]` and `Y_world[0] >= Y_world[-1]`.

| Common mistake | Effect |
|---|---|
| `np.meshgrid(y, x)` or a column-major flatten. | $`X`$ changes slowly and $`Y`$ changes fast. Point `i` is then not corner `i` of block 1. The homography is wrong. |
| The code counts squares (10 x 8) and not corners (9 x 7). | 80 world points against 63 pixel points. The shapes do not match. |
| The code forgets `SQUARE_SIZE`. | $`H`$ and $`K`$ stay correct. But $`t`$ is in squares, not in meters. |
| The row positions are not reversed. | The sanity check of the file raises `ValueError`. |

### Block 1: `generate_chessboard_2D_pixel_coordinates` (Exercise 1.1, item 2)

| Item | Content |
|---|---|
| What the exercise asks | Find the 63 corners in one image. Return `u_meas` and `v_meas` in the order of block 0. |
| Approach | Call `cv2.findChessboardCorners(img, (9, 7))`. Reshape the result to a `(7, 9, 2)` grid. Mirror the columns if $`u`$ falls in a row. Mirror the rows if $`v`$ falls from row to row. Flatten. |
| Key formula | No formula. The rule is: pixel point `i` and world point `i` are the same corner (the correspondences $`p_i \leftrightarrow P_{W,i}`$). |
| Chapter section | Section 6.5.1, first sentence: the method "requires a set of known correspondences". Section 6.8, Problem 1, item 1 names the detector. |

The notebook text names no detector. Problem 1 in Section 6.8 of the book names it.
The words are: "the function findChessboardCorners from the open-source computer vision package cv2".
Thus the library call is the method that the exercise asks for. The calibration math is in blocks 2 to 5.
OpenCV returns the corners row by row. But it can start at the top-left corner or at the bottom-right corner.
In 14 of the 23 images the OpenCV list is fully reversed. In the 9 notebook images it is not.
A solution without the two mirror steps thus passes the notebooks and fails on the other images.

The upstream file has two different statements about the order.
The docstring says "left-to-right, top-to-bottom". The hint says "left-to-right, bottom-to-top".
The solution follows the docstring, because the sanity check of block 0 wants the top row first.

| Common mistake | Effect |
|---|---|
| The code takes the OpenCV order as it is. | Correct for the 9 notebook images. For 14 other images the board frame is turned by 180 degrees. |
| Pixel rows bottom-to-top with world rows top-to-bottom. | $`K`$ stays correct to 0.25 %. The pose is a mirror view: the board $`Z`$ axis points away from the camera. |
| The pattern size is `(7, 9)` or `(10, 8)`. | OpenCV finds no board, or the grid has a wrong shape. |
| The code keeps the OpenCV shape `(63, 1, 2)` and type `float32`. | The later functions want two `(63,)` arrays. |

### Block 2: `compute_homography` (Exercise 1.2, item 1)

| Item | Content |
|---|---|
| What the exercise asks | Compute the 3 x 3 homography from `u`, `v`, `X`, `Y`. The hints name `np.linalg.svd` and `reshape(3, 3)`. |
| Approach | Write two linear equations for each corner. Stack them to a `(126, 9)` matrix $`A`$. Take the last row of `Vt` from the SVD of $`A`$. Reshape it to 3 x 3. |
| Key formula | Equations 6.20, 6.22 and 6.23, with $`[X_W, Y_W, 1]`$ in place of the 4-vector $`P_W^h`$. See below. |
| Chapter section | Section 6.5.1, "Direct Linear Method", Step 1, and Example 6.5.1. Section 6.5.2 says: estimate $`H`$ "using the same procedure". |

Write $`H`$ by rows $`h_1, h_2, h_3`$ and $`P_i = [X_i, Y_i, 1]`$.
$`H`$ must send corner $`i`$ to its measured pixel: $`u_i = (h_1 \cdot P_i) / (h_3 \cdot P_i)`$, and the same for $`v_i`$ with $`h_2`$.
Multiply by the denominator, and the condition becomes linear in $`H`$. Equation 6.20 gives for each corner:

```math
\textcolor{#168874}{u_i} \textcolor{#7d6cc4}{(h_3 \cdot P_i)} - \textcolor{#7d6cc4}{(h_1 \cdot P_i)} = 0, \qquad v_i (h_3 \cdot P_i) - (h_2 \cdot P_i) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u_i} &\quad \textcolor{#168874}{\textbf{pixel point}\text{: measured }u\text{ of corner }i}
\\ \textcolor{#7d6cc4}{(h_3 \cdot P_i)} &\quad \textcolor{#7d6cc4}{\textbf{depth}\text{: of corner }i\text{, times the scale of }H}
\\ \textcolor{#7d6cc4}{(h_1 \cdot P_i)} &\quad \textcolor{#7d6cc4}{\textbf{projection}\text{: predicted }u\text{ times that depth}}
\end{aligned}
```

The 63 corners give 126 such equations in the nine entries of $`H`$.
Stacked, in the layout of Equation 6.22 with $`h = [h_1 \; h_2 \; h_3]^\top`$:

```math
\textcolor{#168874}{A} \textcolor{#7d6cc4}{h} = 0, \qquad A = \begin{bmatrix} -P_i^\top & 0_{1 \times 3} & u_i P_i^\top \\ 0_{1 \times 3} & -P_i^\top & v_i P_i^\top \\ \vdots & \vdots & \vdots \end{bmatrix}, \qquad \min_h \textcolor{#bd601c}{\|A h\|^2} \;\; \text{subject to} \;\; \textcolor{#7d6cc4}{\|h\|^2 = 1}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{A} &\quad \textcolor{#168874}{\textbf{data matrix}\text{: two rows for each corner}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{homography}\text{: the nine entries of }H\text{, row by row}}
\\ \textcolor{#bd601c}{\|A h\|^2} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: squared error of all 126 equations}}
\\ \textcolor{#7d6cc4}{\|h\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{unit length}\text{: excludes the useless answer }h = 0}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/01_linear_maps.py`](../../interactive_math/foundations/01_linear_maps.py).

Real corners have noise, so no $`h`$ gives exactly zero. The constraint $`\lVert h\rVert = 1`$ excludes the useless answer $`h = 0`$.
Example 6.5.1 shows that the best $`h`$ is the eigenvector of $`A^\top A`$ with the smallest eigenvalue.
The SVD $`A = U \Sigma V^\top`$ gives it directly: the column of $`V`$ with the smallest singular value.
`np.linalg.svd` returns $`V^\top`$ with the singular values in falling order. Thus the answer is `Vt[-1]`.
The code puts all $`u`$ rows first and all $`v`$ rows second. The row order of $`A`$ does not change $`h`$.

| Common mistake | Effect |
|---|---|
| `Vt[:, -1]` (last column of `Vt`) in place of `Vt[-1]` (last row). | `np.linalg.svd` returns $`V^\top`$, not $`V`$. The result is a wrong matrix with no error message. |
| `reshape(3, 3).T` or `order="F"`. | $`h`$ holds the rows of $`H`$. A column-wise reshape gives $`H^\top`$. |
| A sign error in one block of $`A`$. | The equations are not Equation 6.20. The projected corners leave the board. |
| The code expects $`H_{33} = 1`$ or $`H_{33} \gt0`$. | The SVD fixes only $`\vert h\vert= 1`$. Here 7 of 9 results have $`H_{33} \lt0`$. Block 4 must handle this. |

### Block 3: `compute_intrinsics` (Exercise 2.1)

| Item | Content |
|---|---|
| What the exercise asks | Compute $`K`$ from a list of homographies. The given code builds the matrix `V` already. |
| Approach | Take the last row of `Vt` from the SVD of `V`. That row is $`b`$. Compute the five parameters from $`b`$ with the closed-form formulas. Fill $`K`$. |
| Key formula | Equations 6.29, 6.33 and 6.34. See below. |
| Chapter section | Section 6.5.2, "A Flexible Camera Calibration Method". |

Why the method works: $`H = K[r_1 \; r_2 \; t]`$ up to scale, so $`K^{-1}\tilde{c}_1`$ and $`K^{-1}\tilde{c}_2`$ are the board axes $`r_1`$ and $`r_2`$.

```math
\textcolor{#7d6cc4}{H} = \textcolor{#7d6cc4}{K}[\textcolor{#3078db}{r_1 \; r_2} \; \textcolor{#3078db}{t}]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{homography}\text{: one for each image, up to scale}}
\\ \textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{camera matrix}\text{: the same for all images}}
\\ \textcolor{#3078db}{r_1 \; r_2} &\quad \textcolor{#3078db}{\textbf{board axes}\text{: first two columns of }R}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: board origin, seen from the camera}}
\end{aligned}
```

The two axes are perpendicular and equally long. This gives two equations for each image (Equation 6.28).
The equations are linear in $`B = K^{-\top}K^{-1}`$, a symmetric matrix with six different entries (Equation 6.29):

```math
\textcolor{#7d6cc4}{b} = \begin{bmatrix} B_{11} & B_{12} & B_{22} & B_{13} & B_{23} & B_{33} \end{bmatrix}^\top, \qquad \min_b \textcolor{#bd601c}{\|\textcolor{#168874}{V} b\|^2} \;\; \text{subject to} \;\; \textcolor{#7d6cc4}{\|b\|^2 = 1}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{parameter vector}\text{: the six different entries of }B}
\\ \textcolor{#bd601c}{\|V b\|^2} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: squared error of the equations of all images}}
\\ \textcolor{#168874}{V} &\quad \textcolor{#168874}{\textbf{data matrix}\text{: two rows for each image}}
\\ \textcolor{#7d6cc4}{\|b\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{unit length}\text{: excludes the useless answer }b = 0}
\end{aligned}
```

All images share one camera, so all rows of `V` share one $`b`$. Then Equation 6.34 gives the parameters:

```math
\begin{aligned}
\textcolor{#7d6cc4}{v_0} &= \frac{B_{12}B_{13} - B_{11}B_{23}}{B_{11}B_{22} - B_{12}^2}, &
\textcolor{#7d6cc4}{\lambda} &= B_{33} - \frac{B_{13}^2 + v_0 (B_{12}B_{13} - B_{11}B_{23})}{B_{11}},
\\ \textcolor{#7d6cc4}{\alpha} &= \sqrt{\frac{\lambda}{B_{11}}}, &
\textcolor{#7d6cc4}{\beta} &= \sqrt{\frac{\lambda B_{11}}{B_{11}B_{22} - B_{12}^2}},
\\ \textcolor{#7d6cc4}{\gamma} &= \frac{-B_{12}\alpha^2\beta}{\lambda}, &
\textcolor{#7d6cc4}{u_0} &= \frac{\gamma v_0}{\beta} - \frac{B_{13}\alpha^2}{\lambda}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{v_0} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: its }v\text{ coordinate, in pixels}}
\\ \textcolor{#7d6cc4}{\lambda} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: the unknown factor of }b}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: along }u\text{, in pixels}}
\\ \textcolor{#7d6cc4}{\beta} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: along }v\text{, in pixels}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{skew}\text{: zero when the pixel axes are perpendicular}}
\\ \textcolor{#7d6cc4}{u_0} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: its }u\text{ coordinate, in pixels}}
\end{aligned}
```

$`\lambda`$ is the free scale of $`b`$: the SVD gives $`b`$ only up to a factor.
A negative factor is no problem. Then $`\lambda`$ and $`B_{11}`$ are both negative, and each ratio stays the same.
The method needs $`N \geq 3`$ images, because $`K`$ has a skewness $`\gamma`$ (text after Equation 6.32).

| Common mistake | Effect |
|---|---|
| The entries of $`b`$ are read in the order $`B_{11}, B_{12}, B_{13}, B_{22}, B_{23}, B_{33}`$. | Equation 6.29 has $`B_{22}`$ before $`B_{13}`$. A wrong order gives a wrong $`K`$, often a `nan` from the square root. |
| The code computes $`\alpha`$ before $`v_0`$ and $`\lambda`$. | Each formula needs the results above it. Keep the order of Equation 6.34. |
| The code normalizes $`b`$ to $`B_{33} = 1`$ and sets $`\lambda = 1`$. | $`B`$ equals $`K^{-\top}K^{-1}`$ only up to scale. $`\lambda`$ carries that scale. |
| The code builds `V` again with another row order. | Not necessary. The given `V` has the rows of Equation 6.31 for each image. |

### Block 4: `compute_extrinsics` (Exercise 1.2, item 2)

| Item | Content |
|---|---|
| What the exercise asks | Compute $`R`$ `(3, 3)` and $`t`$ `(3, 1)` from $`K`$ and one homography. The hints name `inv`, `norm`, `cross`, `column_stack`. |
| Approach | Compute $`K^{-1}H`$. Fix the sign. Normalize the first two columns to $`r_1`$ and $`r_2`$. Compute $`r_3 = r_1 \times r_2`$. Scale the third column to $`t`$. Replace $`Q = [r_1 \; r_2 \; r_3]`$ by the nearest rotation $`U V^\top`$. |
| Key formula | Equations 6.35 and 6.36. See below. |
| Chapter section | Section 6.5.2, the last part: "given any new homography, $`H`$, we can compute the extrinsic parameters". |

Equation 6.35 turns one homography and the $`K`$ of block 3 into the pose of the board.

```math
\textcolor{#3078db}{r_1} = \frac{\textcolor{#7d6cc4}{K^{-1}}\tilde{c}_1}{\textcolor{#7d6cc4}{\|K^{-1}\tilde{c}_1\|}}, \quad r_2 = \frac{K^{-1}\tilde{c}_2}{\|K^{-1}\tilde{c}_2\|}, \quad r_3 = \textcolor{#3078db}{r_1 \times r_2}, \quad \textcolor{#3078db}{t} = \frac{K^{-1}\tilde{c}_3}{\|K^{-1}\tilde{c}_1\|}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{r_1} &\quad \textcolor{#3078db}{\textbf{board axis}\text{: the board }X\text{ axis, seen from the camera}}
\\ \textcolor{#7d6cc4}{K^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{inverse camera matrix}\text{: removes }K\text{ from the homography}}
\\ \textcolor{#7d6cc4}{\|K^{-1}\tilde{c}_1\|} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: size of the unknown factor of }H}
\\ \textcolor{#3078db}{r_1 \times r_2} &\quad \textcolor{#3078db}{\textbf{cross product}\text{: the board }Z\text{ axis}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: board origin, seen from the camera}}
\end{aligned}
```

Equation 6.36 then replaces $`Q = [r_1 \; r_2 \; r_3]`$ by the nearest true rotation.

```math
\min_R \textcolor{#bd601c}{\|R - Q\|^2} \;\; \text{subject to} \;\; \textcolor{#7d6cc4}{R^\top R = I}, \qquad \textcolor{#3078db}{Q} = U \Sigma V^\top \; \Rightarrow \; \textcolor{#3078db}{R = U V^\top}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|R - Q\|^2} &\quad \textcolor{#bd601c}{\textbf{distance}\text{: how far }R\text{ lies from }Q}
\\ \textcolor{#7d6cc4}{R^\top R = I} &\quad \textcolor{#7d6cc4}{\textbf{constraint}\text{: orthonormal columns, like every rotation}}
\\ \textcolor{#3078db}{Q} &\quad \textcolor{#3078db}{\textbf{raw matrix}\text{: columns }r_1, r_2, r_3\text{ from Equation 6.35}}
\\ \textcolor{#3078db}{R = U V^\top} &\quad \textcolor{#3078db}{\textbf{nearest rotation}\text{: }Q\text{ with all singular values set to 1}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/01_linear_maps.py`](../../interactive_math/foundations/01_linear_maps.py).

$`\tilde{c}_1, \tilde{c}_2, \tilde{c}_3`$ are the columns of $`H`$. The division removes the unknown scale of $`H`$, because $`r_1`$ has length 1.
With noise, $`r_1`$ and $`r_2`$ are not exactly perpendicular. Here the angle differs from 90 degrees by 0.1 to 2.4 degrees.
The SVD step sets the three singular values of $`Q`$ to 1. That gives the nearest true rotation.

One step is not in the chapter: the sign fix.
The SVD of block 2 returns $`h`$ or $`-h`$ by chance. Both describe the same homography.
With $`-H`$ the formulas give $`-r_1`$, $`-r_2`$ and $`-t`$. Then $`t_z \lt0`$: the board is behind the camera.
A real board is in front of the camera. Thus the block negates $`K^{-1}H`$ when its entry `[2, 2]` is negative.
That entry is $`s \, t_z`$ with the unknown scale $`s`$, because the last row of $`K`$ is $`[0, 0, 1]`$.

| Common mistake | Effect |
|---|---|
| No sign fix. | 7 of the 9 notebook images get $`t_z \lt0`$. The notebook figure does not change, so you do not see the mistake. A point 2 cm above the board moves by up to 36 pixels. |
| $`t`$ is divided by its own norm, or by $`\vert K^{-1}\tilde{c}_3\vert`$. | $`t`$ becomes a unit vector. The distance to the board is lost. Equation 6.35 divides by $`\vert K^{-1}\tilde{c}_1\vert`$. |
| `R = U @ S @ Vt` or `R = Q`. | $`R`$ is not orthonormal. `R.T @ R` is not the identity. |
| `r3 = np.cross(r2, r1)`. | $`r_3`$ points to the other side. $`\det R = -1`$: a mirror, not a rotation. |
| $`t`$ has shape `(3,)`. | The docstring wants `(3, 1)`. |

### Block 5: `transform_world_to_pixel` (Exercise 1.2, item 3)

| Item | Content |
|---|---|
| What the exercise asks | Send one world point `P` `(3,)` to a homogeneous pixel point `p` `(3,)`. |
| Approach | Move the point into the camera frame: $`P_C = R P_W + t`$. Multiply by $`K`$. Return the 3-vector without a division. |
| Key formula | $`P_C = t + R P_W`$ (Equation 6.15) and $`p^h = K [R \; t] P_W^h`$ (Equation 6.17). |
| Chapter section | Section 6.4.2 "World Frame to Camera Frame" and Section 6.4.3 "Complete Projection Pipeline". |

The result is $`p^h = (Z_C u, Z_C v, Z_C)`$ (Section 6.4.1, text before Equation 6.10). $`Z_C`$ is the depth of the point.
The notebook divides by the third entry: `u = p[0] / p[2]`, `v = p[1] / p[2]`.

| Common mistake | Effect |
|---|---|
| The function divides by `p[2]` and returns `(u, v, 1)`. | The notebook figure is the same. But the docstring wants the homogeneous point, and the depth is lost. |
| `R @ P + t` with `t` of shape `(3, 1)`. | NumPy broadcasts to a `(3, 3)` array. The solution reshapes `t` to `(3,)` first. |
| The inverse transform `R.T @ (P - t)`. | The docstring note says: $`R`$, $`t`$ give the world frame with respect to the camera frame. Use them directly. |

## Verification

Check scripts are in `pora_solutions/_notes/_review/ch06-camera-calibration/`. Run them from the repository root.
`verify.py` has 40 checks. `extra_checks.py` has 14 checks. `recheck_pnp.py` has 17 checks. All 71 checks pass.
`recheck_pnp.py` is a second, independent script from a later session. It uses no code of the other two scripts.
The table shows the checks that decide. "Synthetic" means: pixels computed from a known $`K`$, $`R`$, $`t`$ without noise.

| Check | Expected | Got | Pass |
|---|---|---|---|
| "Done when" C1: projected corners sit on the measured corners, 9 notebook images | Blue dots on red crosses | RMS 0.77 to 4.22 px, mean 2.18 px. One square is 19 to 40 px wide. Worst case: 0.12 of a square. | Yes |
| "Done when" C2: the notebook prints an intrinsic matrix | A valid $`K`$ | $`\alpha`$ 471.88, $`\beta`$ 435.61, $`\gamma`$ 8.08, $`u_0`$ 289.25, $`v_0`$ 219.34 | Yes |
| $`K`$ of `camera_intrinsics.ipynb` against the pre-computed $`K`$ in `camera_extrinsics.ipynb` | Equal (the authors' own result) | Max difference 4.6e-9 | Yes |
| Both notebooks run with `run-one` | `"ok": true`, 6 of 6 blocks filled | `"ok": true`, 6 of 6 | Yes |
| Block 0: shape, range, order | 63 different points, $`X`$ 0 to 0.164 m, $`Y`$ 0 to 0.123 m, $`Z`$ = 0, top row first | Same | Yes |
| Block 1: board found, all 23 images | 23 | 23 | Yes |
| Block 1: $`u`$ grows in each row, $`v`$ grows in each column, all 23 images | True | True (9 lists as OpenCV gave them, 14 reversed) | Yes |
| Block 2, synthetic: $`H = K[r_1 \; r_2 \; t]`$ up to scale, 6 poses | Entry error < 1e-7 | 2.2e-10 | Yes |
| Block 2: reprojection RMS of $`H`$ alone, 9 notebook images | < 1 px | Mean 0.60 px, max 0.87 px | Yes |
| Block 2 against `cv2.findHomography`, all 23 images | RMS at most 0.05 px worse | At most 0.010 px worse | Yes |
| Block 2: SVD answer against the smallest eigenvector of $`A^\top A`$ (`np.linalg.eigh`, Example 6.5.1) | Difference < 1e-6 | 2.1e-7 | Yes |
| Block 3, synthetic: $`K`$ from 6 exact homographies | Error < 1e-5 | 5.3e-10 | Yes |
| Block 3, synthetic: each $`H`$ scaled and negated | Same $`K`$ | Error 4.1e-10 | Yes |
| Block 3: Equation 6.34 against $`K`$ from a Cholesky factor of $`B`$ | Difference < 1e-6 | 3.4e-13 | Yes |
| Block 3: focal lengths against `cv2.calibrateCamera` without distortion | Within 15 % (linear method, no refinement) | 6.2 % (9 images), 4.0 % (23 images) | Yes |
| Block 3: pixel aspect ratio $`\alpha / \beta`$ against `cv2.calibrateCamera` | Within 1 % | 1.0833 against 1.0810 | Yes |
| Block 4, synthetic: $`R`$ and $`t`$ recovered, 6 poses | Error < 1e-7 | 1.5e-13 and 9.2e-14 m | Yes |
| Block 4: same $`R`$, $`t`$ for $`H`$ and for $`-3H`$ | True | True | Yes |
| Block 4: $`R^\top R = I`$, $`\det R = +1`$, 9 notebook images | < 1e-12, +1 | 1.1e-15, 1.000 | Yes |
| Block 4: $`R`$ against `scipy.linalg.polar(Q)` and `orthogonal_procrustes(I, Q)` | Difference < 1e-12 | 0.0 | Yes |
| Block 4: 18 000 rotations near $`R`$ | None is closer to $`Q`$ | 0 are closer | Yes |
| Block 4: board in front of the camera, plausible distance | $`t_z \gt0`$, 0.2 to 1.5 m | $`t_z`$ 0.257 to 0.464 m | Yes |
| Block 4 against the best pose for the same $`K`$ (`scipy.optimize.least_squares`) | < 5 degrees, < 0.01 m | Max 3.03 degrees, max 0.0052 m | Yes |
| Block 4 against `cv2.solvePnP` for the same $`K`$ (skew removed from the pixels), `recheck_pnp.py` | < 5 degrees, < 0.01 m | Max 3.03 degrees, max 0.0052 m | Yes |
| Blocks 2, 4, 5, synthetic: 200 random poses, $`K`$ with skew, $`H`$ and $`-H`$, `recheck_pnp.py` | $`R`$, $`t`$, pixel and depth error < 1e-6 | 3.4e-13, 4.1e-13 m, 2.5e-10 | Yes |
| Block 3, synthetic: $`K`$ from the minimum of 3 exact homographies, `recheck_pnp.py` | Error < 1e-4 | 7.1e-10 | Yes |
| Block 4, synthetic with pixel noise: error is proportional to the noise | Ratio 0.10 for 10 times less noise | 0.094 (rotation), 0.098 (translation) | Yes |
| Block 5 against `cv2.projectPoints` (zero-skew $`K`$) | < 1e-6 px | 3.4e-13 px | Yes |
| Block 5 against the hand formula $`u = \alpha X_C/Z_C + \gamma Y_C/Z_C + u_0`$ | < 1e-9 px | 1.1e-13 px | Yes |
| Only block text changed | The rest equals the upstream file. Both notebooks equal upstream. | True | Yes |

Facts that the checks found, and that you must know to read the numbers:

- The limits "15 %", "5 degrees" and "0.25 of a square" are loose. Read the "Got" column, not only "Pass".
- $`H`$ alone fits to 0.6 px. After the split into $`K`$, $`R`$, $`t`$ the RMS is 2.2 px. This is a property of the method, not a bug.
  $`H`$ has 8 free numbers and a pose has 6. The best pose for the same $`K`$ still leaves 0.5 to 2.3 px.
  With no noise the split is exact (synthetic checks). With the $`H`$ of OpenCV the pose error is the same (ratio 1.02 to 1.08).
- The linear $`K`$ differs from `cv2.calibrateCamera` by 4 to 6 % in the focal length.
  The chapter method has no nonlinear refinement and no lens distortion. OpenCV finds a radial distortion $`k_1 = 0.16`$ in these images.
- One expected value in `extra_checks.py` was wrong at first and is on record in the script.
  First guess: a flipped pixel row order gives exactly the same $`K`$. Result: 1.16 px difference (0.25 %).
  Exact algebra ($`H T`$ with the flip matrix $`T`$) gives the same $`K`$. The estimated $`H`$ changes a little with the world frame.
- "Done when" C2 in `third_party/TEACHING.md` says "from the 23 chessboard images".
  The notebook uses 9 of the 23 images (`IMG_TO_USE`). `verify.py` also computes $`K`$ from all 23: $`\alpha`$ 460.6, $`\beta`$ 426.7, $`\gamma`$ 5.6, $`u_0`$ 297.6, $`v_0`$ 245.3.
- The markdown of `camera_intrinsics.ipynb` says to do the exercises of `camera_intrinsics.ipynb` first. It means `camera_extrinsics.ipynb`.

## What to look at in the output

| Output | Where | What shows success |
|---|---|---|
| The printed $`K`$ | `pora_solutions/_executed/ch06/exercises/camera_intrinsics.ipynb`, last code cell | The matrix equals the pre-computed `K` in the first cell of `camera_extrinsics.ipynb`, digit for digit. |
| The slider figure | `camera_extrinsics.ipynb` in a browser session | For each of the 9 images, each blue dot sits on a red cross. The distance is a few pixels at most. |
| The same figures as files | `_review/ch06-camera-calibration/notebook_fig_0.png` to `notebook_fig_8.png` | The same. The green circle marks point 0. It must be the top-left corner of the board. |
| All 9 figures on one page | `_review/ch06-camera-calibration/reprojection_9_images.png` | The same, for a fast look. |

The headless run saves no figure in the executed copy of `camera_extrinsics.ipynb`.
The figure is inside an `ipywidgets` slider, and the runner uses the `Agg` backend.
`notebook_plots.py` executes the notebook's own setup cell and `plot_image_and_points` cell, unchanged, and saves the 9 figures.
Two images have the largest tilt: board-17 at 48 degrees and board-23 at 61 degrees.
They are the hardest test of the pose.

## Run time

| Run | Time |
|---|---|
| `run-one ch06/exercises/camera_extrinsics.ipynb` | 5 to 7 s in the cells, 7 to 11 s total (two runs) |
| `run-one ch06/exercises/camera_intrinsics.ipynb` | 4 to 5 s in the cells, 8 s total (two runs) |
| Corner detection, 9 images | 0.25 s |
| All linear algebra (9 homographies, $`K`$, 9 poses) | 0.01 s |
| `verify.py` | About 10 s |
| `extra_checks.py` | About 3 s |
| `recheck_pnp.py` | About 3 s |

No training. Both notebooks are far below the 40 minute limit.

## Link to the SO-101 pipeline

`third_party/TEACHING.md` (Block C) uses these two exercises for the USB cameras of the arm.
`compute_intrinsics` gives the focal length and the image center of a camera.
The digest then sets the MJCF `fovy` of the simulated camera from $`\beta`$.
`compute_extrinsics` gives the pose of a chessboard for the fixed overhead camera ("Where the camera is").
The wrist camera needs hand-eye calibration, which the book does not have; TEACHING.md names `cv2.calibrateHandEye` for it.
