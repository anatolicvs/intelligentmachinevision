# Camera Models and Calibration

Source: <https://porabook.com/book/camera-models/>. Book part: perception, chapter 6. Notebook folder: `third_party/pora-exercises/ch06/`.

## Core Idea

A camera maps a 3D point to a pixel. Quantitative vision needs this map as numbers.
The chapter derives the map from the pinhole camera model and then estimates its parameters.
Keep one mental model: $`p^h = K [R \; t] P_W^h`$.
The camera matrix $`K`$ holds five intrinsic parameters. $`[R \; t]`$ holds six extrinsic parameters.
Each calibration method writes linear constraints on these parameters and solves them with one SVD.
A nonlinear reprojection fit (bundle adjustment) refines the result when no target is available.

## Chapter Map

```mermaid
flowchart TD
    A[6.1 Image sensors and image formation] --> B[6.2.1 Pinhole camera model]
    B --> C[6.2.2 Thin lens model]
    B --> D[6.2.3 Radial distortion]
    B --> E[6.4.1 Camera frame to pixel: camera matrix K]
    E --> F[6.4.2 World frame to camera frame: R, t]
    F --> G[6.4.3 Projection matrix M = K R t]
    G --> H[6.5.1 Direct linear calibration]
    H --> I[6.5.2 Flexible calibration with a planar target]
    I --> J[6.5.3 Auto-calibration: F, E, triangulation, bundle adjustment]
    D --> I
    A --> K[6.3 RGB-D cameras]
    I --> L[6.6 RGB-D calibration]
    K --> L
    J --> M[Chapter 7: stereo vision and structure from motion]
```

| Section | What it establishes |
|---|---|
| 6.1 Digital Cameras and Image Formation | CCD and CMOS sensors. An aperture makes a sharp image. |
| 6.2.1 Pinhole Camera Model | The projection $`x = fX/Z`$, $`y = fY/Z`$. |
| 6.2.2 Thin Lens Model | The thin lens equation. A lens focused at infinity equals a pinhole. |
| 6.2.3 Radial Distortion | A one-parameter model for barrel and pincushion distortion. |
| 6.3 RGB-D Cameras | Structured light, time-of-flight, stereo infrared. Range limits and material limits. |
| 6.4.1 Camera Frame to Image Coordinates | Pixel coordinates, homogeneous coordinates, the camera matrix $`K`$. |
| 6.4.2 World Frame to Camera Frame | $`P_C = t + R P_W`$. |
| 6.4.3 Complete Projection Pipeline | $`p^h = K[R \; t]P_W^h`$ with 11 degrees of freedom. |
| 6.5.1 Direct Linear Method | $`M`$ from $`n \geq 6`$ 3D-to-2D correspondences, then $`K`$, $`R`$, $`t`$ from $`M`$. |
| 6.5.2 A Flexible Camera Calibration Method | $`K`$ from $`N \geq 3`$ images of a planar target. Extrinsic parameters from one homography. |
| 6.5.3 Camera Auto-Calibration | $`K`$, $`R`$, $`t`$ from views of a static scene, with no target. |
| 6.6 RGB-D Camera Calibration | Four more calibration tasks for a depth sensor. |

## Key Results

### Pinhole projection

The pinhole model maps a point in the camera frame to a point on the image plane.

```math
\textcolor{#168874}{x} = \textcolor{#7d6cc4}{f}\frac{\textcolor{#3078db}{X}}{\textcolor{#3078db}{Z}}, \qquad y = f\frac{Y}{Z}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{image coordinate}\text{: where the ray meets the image plane}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: distance from pinhole to image plane}}
\\ \textcolor{#3078db}{X} &\quad \textcolor{#3078db}{\textbf{point coordinate}\text{: offset along }x\text{ from the optical axis}}
\\ \textcolor{#3078db}{Z} &\quad \textcolor{#3078db}{\textbf{depth}\text{: far points land near the image center}}
\end{aligned}
```

$`P = (X, Y, Z)`$ is a point in the camera frame. $`(x, y)`$ is its image-plane point. $`f`$ is the focal length.
Use it as the nominal model of each camera.

### Thin lens equation

The thin lens equation links the object distance, the image distance and the focal length.

```math
\frac{1}{\textcolor{#7d6cc4}{z}} + \frac{1}{\textcolor{#3078db}{Z}} = \frac{1}{\textcolor{#7d6cc4}{f}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{z} &\quad \textcolor{#7d6cc4}{\textbf{image distance}\text{: lens to the plane of sharp focus}}
\\ \textcolor{#3078db}{Z} &\quad \textcolor{#3078db}{\textbf{object distance}\text{: lens to the point}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: parallel rays focus at this distance}}
\end{aligned}
```

$`Z`$ is the object distance. $`z`$ is the distance from the lens to the image plane.
Use it to reason about focus and depth of field. For $`Z \to \infty`$ the model equals the pinhole model.

### Radial distortion

Real lenses bend straight lines near the image border. This model moves each ideal pixel toward or away from the image center.

```math
\textcolor{#168874}{\begin{bmatrix} u_d \\ v_d \end{bmatrix}} = (1 + \textcolor{#7d6cc4}{k} r^2) \textcolor{#168874}{\begin{bmatrix} u - u_{cd} \\ v - v_{cd} \end{bmatrix}} + \textcolor{#7d6cc4}{\begin{bmatrix} u_{cd} \\ v_{cd} \end{bmatrix}}, \qquad r^2 = (u - u_{cd})^2 + (v - v_{cd})^2
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{(u_d, v_d)} &\quad \textcolor{#168874}{\textbf{distorted pixel}\text{: where the real lens puts the point}}
\\ \textcolor{#7d6cc4}{k} &\quad \textcolor{#7d6cc4}{\textbf{distortion factor}\text{: below 0 barrel, above 0 pincushion}}
\\ \textcolor{#168874}{(u - u_{cd}, v - v_{cd})} &\quad \textcolor{#168874}{\textbf{ideal offset}\text{: ideal pixel minus the image center}}
\\ \textcolor{#7d6cc4}{(u_{cd}, v_{cd})} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: the center of the distortion}}
\end{aligned}
```

$`(u, v)`$ are ideal pixel coordinates. $`(u_d, v_d)`$ are distorted pixel coordinates.
$`k`$ is the radial distortion factor. $`(u_{cd}, v_{cd})`$ is the image center.
Use it to correct barrel or pincushion distortion. Calibration gives $`k`$ for each camera.

### Pixel coordinates

This map converts a point in the camera frame into pixel coordinates.

```math
\textcolor{#168874}{u} = \textcolor{#7d6cc4}{\alpha} \frac{\textcolor{#3078db}{X_C}}{\textcolor{#3078db}{Z_C}} + \textcolor{#7d6cc4}{u_0}, \qquad v = \beta \frac{Y_C}{Z_C} + v_0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u} &\quad \textcolor{#168874}{\textbf{pixel coordinate}\text{: where the point lands, in pixels}}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{focal length in pixels}\text{: a larger value zooms in}}
\\ \textcolor{#3078db}{X_C} &\quad \textcolor{#3078db}{\textbf{point coordinate}\text{: offset along }x\text{ from the optical axis}}
\\ \textcolor{#3078db}{Z_C} &\quad \textcolor{#3078db}{\textbf{depth}\text{: far points land near the image center}}
\\ \textcolor{#7d6cc4}{u_0} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: pixel }u\text{ of the optical axis}}
\end{aligned}
```

$`\alpha = k_x f`$ and $`\beta = k_y f`$. $`k_x`$ and $`k_y`$ are pixels per unit distance.
$`(u_0, v_0)`$ is the image center in pixels.
Use it when you compute a pixel by hand. The map is not linear in $`P_C`$.

### Homogeneous coordinates

Homogeneous coordinates add one coordinate to a point, and the inverse map divides by it.

```math
(x_1, x_2) \to (\alpha x_1, \alpha x_2, \textcolor{#7d6cc4}{\alpha}), \qquad (y_1, y_2, \textcolor{#7d6cc4}{y_3}) \to \left(\frac{y_1}{y_3}, \frac{y_2}{y_3}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: the new last coordinate, never 0}}
\\ \textcolor{#7d6cc4}{y_3} &\quad \textcolor{#7d6cc4}{\textbf{last coordinate}\text{: divide the others by it}}
\end{aligned}
```

The scale $`\alpha \neq 0`$ is free. The 3D case adds one more coordinate in the same way.
Use them to make the projection a linear map.

### Camera matrix (intrinsic parameters)

In homogeneous coordinates, one matrix product maps a camera-frame point to its pixel.

```math
\begin{bmatrix} \textcolor{#7d6cc4}{K} & 0_{3 \times 1} \end{bmatrix} \textcolor{#3078db}{P_C^h} = \textcolor{#168874}{p^h}, \qquad K := \begin{bmatrix} \alpha & \textcolor{#7d6cc4}{\gamma} & u_0 \\ 0 & \beta & v_0 \\ 0 & 0 & 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{camera matrix}\text{: the five intrinsic parameters}}
\\ \textcolor{#3078db}{P_C^h} &\quad \textcolor{#3078db}{\textbf{camera-frame point}\text{: homogeneous, last entry 1}}
\\ \textcolor{#168874}{p^h} &\quad \textcolor{#168874}{\textbf{homogeneous pixel}\text{: equals }(Z_C u, Z_C v, Z_C)}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{skew}\text{: 0 when the pixel axes are perpendicular}}
\end{aligned}
```

$`P_C^h = (X_C, Y_C, Z_C, 1)`$. $`p^h = (Z_C u, Z_C v, Z_C)`$. $`\gamma`$ is the skewness parameter.
Use $`K`$ for each conversion between a camera-frame ray and a pixel.

### Extrinsic parameters

The extrinsic parameters $`R`$ and $`t`$ give the pose of the world frame in the camera frame.

```math
\textcolor{#3078db}{P_C} = \textcolor{#7d6cc4}{t} + \textcolor{#7d6cc4}{R} \textcolor{#3078db}{P_W}, \qquad \begin{bmatrix} P_C \\ 1 \end{bmatrix} = \begin{bmatrix} R & t \\ 0_{1 \times 3} & 1 \end{bmatrix} \begin{bmatrix} P_W \\ 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P_C} &\quad \textcolor{#3078db}{\textbf{camera-frame point}\text{: coordinates along the camera axes}}
\\ \textcolor{#7d6cc4}{t} &\quad \textcolor{#7d6cc4}{\textbf{translation}\text{: camera origin to world origin, camera axes}}
\\ \textcolor{#7d6cc4}{R} &\quad \textcolor{#7d6cc4}{\textbf{rotation}\text{: turns world coordinates into camera coordinates}}
\\ \textcolor{#3078db}{P_W} &\quad \textcolor{#3078db}{\textbf{world-frame point}\text{: coordinates along the world axes}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/02_rotations_transforms.py`](../../../interactive_math/foundations/02_rotations_transforms.py).

$`t`$ is the vector from the camera origin $`O_C`$ to the world origin $`O_W`$, in camera coordinates.
$`R`$ rotates world coordinates into camera coordinates.
Use it to move a point between the world frame and the camera frame.

### Complete projection

The two maps together send a world point directly to its pixel.

```math
\textcolor{#168874}{p^h} = \textcolor{#7d6cc4}{K} \textcolor{#7d6cc4}{\begin{bmatrix} R & t \end{bmatrix}} \textcolor{#3078db}{P_W^h}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p^h} &\quad \textcolor{#168874}{\textbf{homogeneous pixel}\text{: divide by the last entry for }(u, v)}
\\ \textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{camera matrix}\text{: 5 intrinsic parameters, fixed per camera}}
\\ \textcolor{#7d6cc4}{[R \; t]} &\quad \textcolor{#7d6cc4}{\textbf{extrinsic parameters}\text{: world-to-camera rotation and translation}}
\\ \textcolor{#3078db}{P_W^h} &\quad \textcolor{#3078db}{\textbf{world point}\text{: homogeneous, last entry 1}}
\end{aligned}
```

$`M = K[R \; t]`$ is the projection matrix. It has 11 degrees of freedom: 5 in $`K`$, 3 in $`R`$, 3 in $`t`$.
Use it to project a known 3D point into an image.

### Direct linear calibration

Input: $`n \geq 6`$ correspondences $`p_i \leftrightarrow P_{W,i}`$. Write $`M`$ by rows $`m_1, m_2, m_3`$.
Each correspondence then gives two equations that are linear in these rows.

```math
\textcolor{#168874}{u_i} (\textcolor{#7d6cc4}{m_3} \cdot \textcolor{#3078db}{P_{W,i}^h}) - (\textcolor{#7d6cc4}{m_1} \cdot P_{W,i}^h) = 0, \qquad v_i (m_3 \cdot P_{W,i}^h) - (m_2 \cdot P_{W,i}^h) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u_i} &\quad \textcolor{#168874}{\textbf{measured pixel}\text{: coordinate }u\text{ of correspondence }i}
\\ \textcolor{#7d6cc4}{m_3} &\quad \textcolor{#7d6cc4}{\textbf{third row of }M\text{: times the point gives its depth}}
\\ \textcolor{#3078db}{P_{W,i}^h} &\quad \textcolor{#3078db}{\textbf{target point}\text{: known 3D point }i\text{, homogeneous}}
\\ \textcolor{#7d6cc4}{m_1} &\quad \textcolor{#7d6cc4}{\textbf{first row of }M\text{: times the point gives depth times }u_i}
\end{aligned}
```

Stack the equations of all $`n`$ correspondences into one homogeneous linear system.

```math
\textcolor{#168874}{\tilde{P}} \textcolor{#7d6cc4}{m} = 0, \qquad \tilde{P} = \begin{bmatrix} -(P_{W,1}^h)^\top & 0_{1 \times 4} & u_1 (P_{W,1}^h)^\top \\ 0_{1 \times 4} & -(P_{W,1}^h)^\top & v_1 (P_{W,1}^h)^\top \\ \vdots & \vdots & \vdots \end{bmatrix} \in \textcolor{#7d6cc4}{\mathbb{R}^{2n \times 12}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\tilde{P}} &\quad \textcolor{#168874}{\textbf{data matrix}\text{: two rows for each correspondence}}
\\ \textcolor{#7d6cc4}{m} &\quad \textcolor{#7d6cc4}{\textbf{unknown vector}\text{: the 12 entries of }M\text{, row by row}}
\\ \textcolor{#7d6cc4}{\mathbb{R}^{2n \times 12}} &\quad \textcolor{#7d6cc4}{\textbf{size}\text{: }2n\text{ equations, 12 unknowns}}
\end{aligned}
```

With noisy pixels, the stacked system has no exact nonzero solution. Find the unit vector $`m`$ with the smallest residual.

```math
\min_m \textcolor{#bd601c}{\|\tilde{P} m\|^2} \quad \text{subject to} \quad \textcolor{#7d6cc4}{\|m\|^2 = 1}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|\tilde{P} m\|^2} &\quad \textcolor{#bd601c}{\textbf{squared residual}\text{: how far the equations miss zero}}
\\ \textcolor{#7d6cc4}{\|m\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{scale fix}\text{: excludes the trivial answer }m = 0}
\end{aligned}
```

1. Stack two rows of $`\tilde{P}`$ for each correspondence.
2. Compute the SVD $`\tilde{P} = U \Sigma V^\top`$.
3. Take $`m`$ as the column of $`V`$ with the smallest singular value.
4. Reshape $`m`$ into $`M = [c_1 \; c_2 \; c_3 \; c_4]`$.
5. Compute the RQ factorization $`[c_1 \; c_2 \; c_3] = K R`$. $`K`$ is upper triangular. $`R`$ is orthogonal.
6. Compute $`t = K^{-1} c_4`$.

Use it when you have a 3D target with known, non-planar points.

### Constrained least squares (Example 6.5.1)

A Lagrange multiplier turns this constrained problem into an eigenvalue problem.

```math
\min_x \textcolor{#bd601c}{\|Ax\|^2} \;\; \text{s.t.} \;\; \textcolor{#7d6cc4}{\|x\|^2 = 1} \quad \Longrightarrow \quad A^\top A x = \textcolor{#bd601c}{\lambda} x
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|Ax\|^2} &\quad \textcolor{#bd601c}{\textbf{squared residual}\text{: the cost to make small}}
\\ \textcolor{#7d6cc4}{\|x\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{scale fix}\text{: excludes the trivial answer }x = 0}
\\ \textcolor{#bd601c}{\lambda} &\quad \textcolor{#bd601c}{\textbf{eigenvalue}\text{: the cost at }x\text{; pick the smallest}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/01_linear_maps.py`](../../../interactive_math/foundations/01_linear_maps.py).

The optimum is the eigenvector of $`A^\top A`$ with the smallest eigenvalue.
Use it for each homogeneous linear system in chapters 6 and 7.

### Flexible calibration with a planar target

Put the world origin on the plane, thus $`Z_W = 0`$.
The projection then reduces to a 3 by 3 homography $`H`$ from the plane to the image.

```math
\textcolor{#168874}{p^h} = \textcolor{#7d6cc4}{H} \textcolor{#3078db}{\tilde{P}_W^h}, \qquad H = K \textcolor{#7d6cc4}{\begin{bmatrix} r_1 & r_2 & t \end{bmatrix}} = \begin{bmatrix} \tilde{c}_1 & \tilde{c}_2 & \tilde{c}_3 \end{bmatrix}, \qquad \tilde{P}_W^h = \begin{bmatrix} X_W & Y_W & 1 \end{bmatrix}^\top
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p^h} &\quad \textcolor{#168874}{\textbf{homogeneous pixel}\text{: image of the target point}}
\\ \textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{homography}\text{: maps the target plane to the image}}
\\ \textcolor{#3078db}{\tilde{P}_W^h} &\quad \textcolor{#3078db}{\textbf{plane point}\text{: target point without the zero }Z_W}
\\ \textcolor{#7d6cc4}{[r_1 \; r_2 \; t]} &\quad \textcolor{#7d6cc4}{\textbf{extrinsic columns}\text{: }r_3\text{ drops out, since }Z_W = 0}
\end{aligned}
```

$`r_1`$ and $`r_2`$ are orthonormal. This gives two constraints for each image:

```math
\textcolor{#7d6cc4}{\tilde{c}_1^\top B \tilde{c}_2 = 0}, \qquad \textcolor{#7d6cc4}{\tilde{c}_1^\top B \tilde{c}_1 = \tilde{c}_2^\top B \tilde{c}_2}, \qquad \textcolor{#7d6cc4}{B = K^{-\top} K^{-1}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tilde{c}_1^\top B \tilde{c}_2 = 0} &\quad \textcolor{#7d6cc4}{\textbf{right angle}\text{: }r_1\text{ is perpendicular to }r_2}
\\ \textcolor{#7d6cc4}{\tilde{c}_1^\top B \tilde{c}_1 = \tilde{c}_2^\top B \tilde{c}_2} &\quad \textcolor{#7d6cc4}{\textbf{equal length}\text{: }r_1\text{ and }r_2\text{ both have length 1}}
\\ \textcolor{#7d6cc4}{B = K^{-\top} K^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{unknown}\text{: depends on }K\text{ only, same in every image}}
\end{aligned}
```

$`B`$ is symmetric, so six numbers describe it. Each constraint then becomes linear in these numbers.

```math
\textcolor{#7d6cc4}{b} = \begin{bmatrix} B_{11} & B_{12} & B_{22} & B_{13} & B_{23} & B_{33} \end{bmatrix}^\top, \qquad \tilde{c}_i^\top B \tilde{c}_j = \textcolor{#7d6cc4}{v_{ij}}^\top b
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{unknown vector}\text{: the six distinct entries of }B}
\\ \textcolor{#7d6cc4}{v_{ij}} &\quad \textcolor{#7d6cc4}{\textbf{coefficient vector}\text{: products of entries of }\tilde{c}_i\text{ and }\tilde{c}_j}
\end{aligned}
```

Here $`\tilde{c}_{ik}`$ is entry $`k`$ of $`\tilde{c}_i`$. Each entry of $`v_{ij}`$ multiplies one entry of $`b`$.

```math
v_{ij} = \begin{bmatrix} \textcolor{#7d6cc4}{\tilde{c}_{i1}\tilde{c}_{j1}}, & \textcolor{#7d6cc4}{\tilde{c}_{i1}\tilde{c}_{j2} + \tilde{c}_{i2}\tilde{c}_{j1}}, & \tilde{c}_{i2}\tilde{c}_{j2}, & \tilde{c}_{i3}\tilde{c}_{j1} + \tilde{c}_{i1}\tilde{c}_{j3}, & \tilde{c}_{i3}\tilde{c}_{j2} + \tilde{c}_{i2}\tilde{c}_{j3}, & \tilde{c}_{i3}\tilde{c}_{j3} \end{bmatrix}^\top
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tilde{c}_{i1}\tilde{c}_{j1}} &\quad \textcolor{#7d6cc4}{\textbf{first entry}\text{: the factor of }B_{11}}
\\ \textcolor{#7d6cc4}{\tilde{c}_{i1}\tilde{c}_{j2} + \tilde{c}_{i2}\tilde{c}_{j1}} &\quad \textcolor{#7d6cc4}{\textbf{second entry}\text{: two terms, because }B_{12} = B_{21}}
\end{aligned}
```

The two constraints of one image give two rows. The rows of all $`N`$ images form one matrix $`V`$.

```math
\begin{bmatrix} \textcolor{#7d6cc4}{v_{12}^\top} \\ \textcolor{#7d6cc4}{(v_{11} - v_{22})^\top} \end{bmatrix} b = 0 \;\; \text{per image}, \qquad V b = 0, \; V \in \textcolor{#7d6cc4}{\mathbb{R}^{2N \times 6}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{v_{12}^\top} &\quad \textcolor{#7d6cc4}{\textbf{first row}\text{: the right-angle constraint}}
\\ \textcolor{#7d6cc4}{(v_{11} - v_{22})^\top} &\quad \textcolor{#7d6cc4}{\textbf{second row}\text{: the equal-length constraint}}
\\ \textcolor{#7d6cc4}{\mathbb{R}^{2N \times 6}} &\quad \textcolor{#7d6cc4}{\textbf{size}\text{: two rows per image, six unknowns}}
\end{aligned}
```

Solve the stacked system with the SVD, as in the direct linear method.

```math
\min_b \textcolor{#bd601c}{\|V b\|^2} \quad \text{subject to} \quad \textcolor{#7d6cc4}{\|b\|^2 = 1}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|V b\|^2} &\quad \textcolor{#bd601c}{\textbf{squared residual}\text{: how far the constraints miss zero}}
\\ \textcolor{#7d6cc4}{\|b\|^2 = 1} &\quad \textcolor{#7d6cc4}{\textbf{scale fix}\text{: excludes the trivial answer }b = 0}
\end{aligned}
```

Intrinsic parameters from $`B`$:

```math
\begin{aligned}
\textcolor{#7d6cc4}{v_0} &= \frac{B_{12}B_{13} - B_{11}B_{23}}{B_{11}B_{22} - B_{12}^2}, &
\lambda &= B_{33} - \frac{B_{13}^2 + v_0 (B_{12}B_{13} - B_{11}B_{23})}{B_{11}},
\\ \textcolor{#7d6cc4}{\alpha} &= \sqrt{\frac{\lambda}{B_{11}}}, &
\textcolor{#7d6cc4}{\beta} &= \sqrt{\frac{\lambda B_{11}}{B_{11}B_{22} - B_{12}^2}},
\\ \textcolor{#7d6cc4}{\gamma} &= \frac{-B_{12}\alpha^2\beta}{\lambda}, &
\textcolor{#7d6cc4}{u_0} &= \frac{\gamma v_0}{\beta} - \frac{B_{13}\alpha^2}{\lambda}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{v_0} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: its }v\text{ coordinate, computed first}}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{focal length in pixels}\text{: along }u}
\\ \textcolor{#7d6cc4}{\beta} &\quad \textcolor{#7d6cc4}{\textbf{focal length in pixels}\text{: along }v}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{skew}\text{: 0 when the pixel axes are perpendicular}}
\\ \textcolor{#7d6cc4}{u_0} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: its }u\text{ coordinate, computed last}}
\end{aligned}
```

$`\lambda`$ is a scale. $`B`$ has six degrees of freedom and $`K`$ has five parameters.

Extrinsic parameters from one new homography and a known $`K`$:

```math
r_1 = \frac{\textcolor{#7d6cc4}{K^{-1}\tilde{c}_1}}{\|K^{-1}\tilde{c}_1\|}, \quad r_2 = \frac{K^{-1}\tilde{c}_2}{\|K^{-1}\tilde{c}_2\|}, \quad r_3 = \textcolor{#7d6cc4}{r_1 \times r_2}, \quad t = \frac{K^{-1}\tilde{c}_3}{\textcolor{#7d6cc4}{\|K^{-1}\tilde{c}_1\|}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{K^{-1}\tilde{c}_1} &\quad \textcolor{#7d6cc4}{\textbf{first column without }K\text{: }r_1\text{ times the unknown scale of }H}
\\ \textcolor{#7d6cc4}{r_1 \times r_2} &\quad \textcolor{#7d6cc4}{\textbf{cross product}\text{: third axis, perpendicular to both}}
\\ \textcolor{#7d6cc4}{\|K^{-1}\tilde{c}_1\|} &\quad \textcolor{#7d6cc4}{\textbf{same divisor}\text{: removes the scale of }H\text{ from }t}
\end{aligned}
```

Noise makes $`r_1, r_2, r_3`$ only roughly orthonormal. The closest orthogonal matrix repairs $`Q`$.

```math
\min_R \textcolor{#bd601c}{\|R - Q\|^2} \;\; \text{s.t.} \;\; \textcolor{#7d6cc4}{R^\top R = I}, \qquad Q = \begin{bmatrix} r_1 & r_2 & r_3 \end{bmatrix} = U \Sigma V^\top \; \Rightarrow \; R = \textcolor{#7d6cc4}{U V^\top}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\|R - Q\|^2} &\quad \textcolor{#bd601c}{\textbf{squared error}\text{: gap between }R\text{ and the estimate }Q}
\\ \textcolor{#7d6cc4}{R^\top R = I} &\quad \textcolor{#7d6cc4}{\textbf{orthonormality}\text{: unit columns at right angles}}
\\ \textcolor{#7d6cc4}{U V^\top} &\quad \textcolor{#7d6cc4}{\textbf{closest orthogonal matrix}\text{: }\Sigma\text{ replaced by }I}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/01_linear_maps.py`](../../../interactive_math/foundations/01_linear_maps.py).

1. Take $`N \geq 3`$ images of the planar target from different perspectives.
2. Estimate one homography $`H`$ for each image with the direct linear procedure.
3. Stack two rows of $`V`$ for each image.
4. Solve for $`b`$ with the SVD.
5. Compute $`K`$ from $`b`$.
6. Compute $`r_1`$, $`r_2`$, $`r_3`$ and $`t`$ for each image.
7. Project $`Q`$ onto a valid rotation with $`R = UV^\top`$.

Use it for each standard chessboard calibration. With the skewness $`\gamma`$ in $`K`$, $`N \geq 3`$ is necessary.

### Camera auto-calibration

Matched pixels of two views give the fundamental matrix $`F`$. With $`K`$, $`F`$ gives the essential matrix $`E`$, which holds the relative pose $`R`$, $`t`$.

```math
\textcolor{#168874}{p}^\top \textcolor{#7d6cc4}{F} \textcolor{#168874}{p'} = 0, \qquad E = \textcolor{#7d6cc4}{[t]_\times R}, \qquad E = K^\top F K, \qquad E = U \Sigma V^\top, \; \Sigma = \textcolor{#7d6cc4}{\operatorname{diag}(1, 1, 0)}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p} &\quad \textcolor{#168874}{\textbf{matched pixel}\text{: homogeneous, in the first image}}
\\ \textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{fundamental matrix}\text{: ties matching pixels of two images}}
\\ \textcolor{#168874}{p'} &\quad \textcolor{#168874}{\textbf{matched pixel}\text{: the same point in the second image}}
\\ \textcolor{#7d6cc4}{[t]_\times R} &\quad \textcolor{#7d6cc4}{\textbf{relative pose}\text{: }[t]_\times\text{ applies the cross product with }t}
\\ \textcolor{#7d6cc4}{\operatorname{diag}(1, 1, 0)} &\quad \textcolor{#7d6cc4}{\textbf{singular values}\text{: two equal, the third zero}}
\end{aligned}
```

The SVD of $`E`$ gives two rotations and two signs of the translation: four candidate poses.

```math
R_1 = U \textcolor{#7d6cc4}{W} V^\top, \quad R_2 = U W^\top V^\top, \quad t_1 = \textcolor{#7d6cc4}{U[:, 2]}, \quad t_2 = -U[:, 2], \qquad W = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{W} &\quad \textcolor{#7d6cc4}{\textbf{quarter turn}\text{: 90 degrees about the third axis}}
\\ \textcolor{#7d6cc4}{U[:, 2]} &\quad \textcolor{#7d6cc4}{\textbf{translation direction}\text{: last column of }U\text{, up to scale}}
\end{aligned}
```

Triangulation finds each 3D point from its two pixels. Bundle adjustment then minimizes the squared reprojection error over all parameters.

```math
\begin{bmatrix} u P_3^\top - P_1^\top \\ v P_3^\top - P_2^\top \\ u' P_3'^\top - P_1'^\top \\ v' P_3'^\top - P_2'^\top \end{bmatrix} \textcolor{#3078db}{\begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix}} = 0, \qquad \sum_{i=1}^{N} \sum_{j=1}^{M} \textcolor{#bd601c}{\left\| \textcolor{#168874}{p_{ij}} - \textcolor{#7d6cc4}{P_i(K, R_i, t_i)} \textcolor{#3078db}{X_j} \right\|^2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{(X, Y, Z, 1)} &\quad \textcolor{#3078db}{\textbf{unknown 3D point}\text{: least squares gives it from two views}}
\\ \textcolor{#bd601c}{\left\| p_{ij} - P_i(K, R_i, t_i) X_j \right\|^2} &\quad \textcolor{#bd601c}{\textbf{reprojection error}\text{: squared gap, observed minus predicted pixel}}
\\ \textcolor{#168874}{p_{ij}} &\quad \textcolor{#168874}{\textbf{observed pixel}\text{: point }j\text{ in image }i}
\\ \textcolor{#7d6cc4}{P_i(K, R_i, t_i)} &\quad \textcolor{#7d6cc4}{\textbf{projection of image }i\text{: shared }K\text{, own pose}}
\\ \textcolor{#3078db}{X_j} &\quad \textcolor{#3078db}{\textbf{3D point }j\text{: refined together with the cameras}}
\end{aligned}
```

$`F`$ is the fundamental matrix. $`E`$ is the essential matrix. $`P_1, P_2, P_3`$ are the rows of the projection matrix $`P = K[R \; t]`$.
$`p_{ij}`$ is the observation of 3D point $`X_j`$ in image $`i`$. $`N`$ is the image count. $`M`$ is the point count.

1. Detect and match key points across the views, for example with SIFT.
2. Build one row of $`W`$ for each match. Solve $`Wf = 0`$ with the SVD. The result is $`F`$.
3. Compute $`E = K^\top F K`$ with the current estimate of $`K`$. Decompose $`E`$ into candidate $`R`$ and $`t`$.
4. Triangulate the 3D points. Keep the $`R`$, $`t`$ that put most points in front of both cameras.
5. Minimize the reprojection sum over $`K`$, $`R_i`$, $`t_i`$, for example with Levenberg-Marquardt.
6. Repeat steps 3 to 5 until convergence.

Use it when no calibration target is available and the scene is static.

### RGB-D calibration tasks (Section 6.6)

| Task |
|---|
| Calibrate the intrinsic parameters of the depth sensor. |
| Determine the extrinsic transformation between the RGB sensor and the depth sensor. |
| Correct systematic depth measurement errors. |
| Account for the different fields of view and resolutions of the two sensors. |

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Pinhole camera model | No lens effects. One small aperture. | Real lenses show barrel or pincushion distortion. The model then gives wrong pixels. |
| Thin lens model | The image plane sits at the focus distance $`z`$. | A point is sharp only inside the depth of field. |
| Radial distortion model | One factor $`k`$. The distortion center is the image center. | Judgment: a wide-angle wrist lens needs more terms. OpenCV fits them. |
| Direct linear calibration | $`n \geq 6`$ exact, known 3D points. | Exactly 6 points give a fragile solution. Use more points and least squares. |
| Flexible calibration | All target points lie on one plane, $`Z_W = 0`$. $`N \geq 3`$ views. | $`r_1, r_2, r_3`$ are not orthonormal after noise. The SVD projection repairs $`R`$. |
| Auto-calibration | Static scene. Constant $`K`$ in all views. Good correspondences. | The procedure needs an initial $`K`$ and iterates. A bad start can stop at a wrong estimate (Judgment). |
| Essential matrix decomposition | The correct $`R`$, $`t`$ gives positive depths. | Several candidates exist. Only the positive-depth test selects one. |
| Structured light RGB-D | Low ambient infrared light. | Bright ambient light breaks it. Accurate range is 0.5 to 4 m. |
| Time-of-flight RGB-D | One reflection path. | Multipath interference. Resolution is lower than structured light. |
| Consumer RGB-D in general | Range 0.5 to 5 m. Diffuse, opaque surfaces. | Error grows quadratically with distance. Transparent and reflective surfaces give no depth. Dark surfaces give holes. |
| Factory RGB-D calibration | It is accurate enough. | High-precision tasks need a custom calibration with a target visible in RGB and infrared. |
| Several RGB-D cameras | The projectors do not overlap. | The infrared projectors interfere. Sunlight also interferes. |

## Use in Our Project

The chapter has no hand-eye calibration method. The hand-eye rows below are judgment, built on Section 6.5.2.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Camera matrix $`K`$ | MuJoCo cameras define `fovy`, not $`K`$. `imitation_learning/so101_gym/assets/scene_so100.xml` uses `fovy="78"`. | Judgment: compute $`\beta = (h/2)/\tan(\text{fovy}/2)`$, $`\alpha = \beta`$, $`u_0 = w/2`$, $`v_0 = h/2`$, $`\gamma = 0`$. |
| Camera matrix $`K`$, real camera | `mujoco_playground/robots/so101/real/constant.py`: 320 x 240 at 30 FPS. The policy image is 64 x 64. | Calibrate at 320 x 240. Judgment: scale $`\alpha`$, $`\beta`$, $`u_0`$, $`v_0`$ by the resize factor, after the crop offset. |
| Flexible calibration, intrinsic parameters | Both USB cameras, before any recording. | Take 20 chessboard images per camera. Run your `compute_intrinsics` from `ch06`. Compare with `cv2.calibrateCamera`. |
| Match the simulated camera to the real camera | `cam_fovy` randomization, scale 0.9 to 1.1, in `pick_cube/so101/task.py`. | Convert the calibrated $`\beta`$ to a vertical field of view. Set the MJCF `fovy` to it. Check that it sits inside the band. |
| Radial distortion | The MuJoCo renderer has no lens distortion. | Undistort the real wrist image before the resize. Judgment: this closes one camera appearance gap at no training cost. |
| Extrinsic parameters from one homography | Overhead camera, fixed above the table (eye-to-hand). | Judgment: put the chessboard at a measured pose in the robot base frame. Compute $`R`$, $`t`$ with `compute_extrinsics`. Chain the two transforms. |
| Extrinsic parameters, wrist camera (eye-in-hand) | `cam_pos` randomization of 5 mm and `cam_quat` randomization of 4 degrees for the wrist camera. | Judgment: record board poses at 15 arm poses. Solve with `cv2.calibrateHandEye`. Set the MJCF camera pose to the result. |
| Calibration accuracy target | Same randomization terms. | Judgment: the hand-eye residual must be below 5 mm and 4 degrees. If not, widen the randomization. |
| Projection $`p^h = K[R \; t]P_W^h`$ | Success check on the real arm. `rewards["success"]` uses `distance_threshold = 0.05` in simulation. | Judgment: project the target position into the overhead image. Draw it in Rerun. Compare with the detected cube pixel. |
| Auto-calibration | `examples-monorepo` `pysfm` (`pysfm-vid-recon-demo`, camera model `SIMPLE_RADIAL`). | Use it as a cross-check of $`K`$ from a video of the table. Its one radial parameter matches the $`k`$ model here. |
| Auto-calibration, rig | `examples-monorepo` `monoprior` (`calibrate_synced_videos.py`). | Use it as a first overhead-to-wrist estimate. The repo has no ChArUco or hand-eye solver. Use OpenCV for the final value. |
| Auto-calibration output | `VLSplat` needs `images/` and a COLMAP `sparse/0/` model. | Run `pysfm` on a table video. Give its COLMAP model to `VLSplat`. |
| RGB-D range limit | The purchase list has a later RealSense. | Mount it above the table, not on the wrist. The wrist-to-cube distance is below the 0.5 m range that the chapter states. |
| Direct linear calibration with a 3D target | Not used directly. | A planar chessboard is easier. Use the method to understand `cv2.solvePnP` style problems. |
| CCD and CMOS sensor physics | Not used directly. | Useful when you select a camera: exposure time and rolling shutter matter on a moving wrist (Judgment). |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch06/exercises/camera_extrinsics.ipynb` with `camera_calibration.py` | Chessboard world coordinates, corner detection, `compute_homography`, `compute_extrinsics`, `transform_world_to_pixel`. | 1 |
| `ch06/exercises/camera_intrinsics.ipynb` with `camera_calibration.py` | `compute_intrinsics`: $`K`$ from a list of homographies (Section 6.5.2). | 2 |
| `ch06/sift_feature_matching.ipynb` (complete example) | SIFT detection and matching: step 1 of auto-calibration. | 3 |
| `ch06/exercises/chessboard/board-01.png` to `board-23.png` | The 23 calibration images for both exercises. | Data |

The `YOUR CODE` blocks are in `camera_calibration.py`. The extrinsics notebook uses `ipywidgets` and needs a browser session.

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| How many degrees of freedom has the projection matrix? | 11: 5 intrinsic, 3 rotation, 3 translation. |
| Why the constraint $`\lVert m \rVert^2 = 1`$? | It excludes the trivial solution $`m = 0`$. |
| How many correspondences does direct linear calibration need? | At least 6. Use more for robustness. |
| Why do planar-target images give constraints on $`K`$? | $`r_1`$ and $`r_2`$ are orthonormal. This gives two equations in $`B = K^{-\top}K^{-1}`$ per image. |
| How does auto-calibration select the correct $`R`$, $`t`$? | Most triangulated points must have positive depth in both cameras. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Torralba, Isola, Freeman (2024), "Foundations of Computer Vision" | Image systems and camera models in depth. |
| OpenCV library documentation | Practical calibration algorithms and code. |
| Tsai (1987) | Original camera calibration work. |
| Lowe (1999) | SIFT features. |
| Triggs et al. (2000) | Bundle adjustment. |
| Zhang, flexible calibration (the chapter cites it in Section 6.5.2) | The planar-target method. |
