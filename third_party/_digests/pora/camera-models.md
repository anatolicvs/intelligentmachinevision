# Camera Models and Calibration

Source: <https://porabook.com/book/camera-models/>. Book part: perception, chapter 6. Notebook folder: `third_party/pora-exercises/ch06/`.

## Core Idea

A camera maps a 3D point to a pixel. Quantitative vision needs this map as numbers.
The chapter derives the map from the pinhole camera model and then estimates its parameters.
Keep one mental model: $p^h = K [R \; t] P_W^h$.
The camera matrix $K$ holds five intrinsic parameters. $[R \; t]$ holds six extrinsic parameters.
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
| 6.2.1 Pinhole Camera Model | The projection $x = fX/Z$, $y = fY/Z$. |
| 6.2.2 Thin Lens Model | The thin lens equation. A lens focused at infinity equals a pinhole. |
| 6.2.3 Radial Distortion | A one-parameter model for barrel and pincushion distortion. |
| 6.3 RGB-D Cameras | Structured light, time-of-flight, stereo infrared. Range limits and material limits. |
| 6.4.1 Camera Frame to Image Coordinates | Pixel coordinates, homogeneous coordinates, the camera matrix $K$. |
| 6.4.2 World Frame to Camera Frame | $P_C = t + R P_W$. |
| 6.4.3 Complete Projection Pipeline | $p^h = K[R \; t]P_W^h$ with 11 degrees of freedom. |
| 6.5.1 Direct Linear Method | $M$ from $n \geq 6$ 3D-to-2D correspondences, then $K$, $R$, $t$ from $M$. |
| 6.5.2 A Flexible Camera Calibration Method | $K$ from $N \geq 3$ images of a planar target. Extrinsic parameters from one homography. |
| 6.5.3 Camera Auto-Calibration | $K$, $R$, $t$ from views of a static scene, with no target. |
| 6.6 RGB-D Camera Calibration | Four more calibration tasks for a depth sensor. |

## Key Results

### Pinhole projection

$$x = f\frac{X}{Z}, \qquad y = f\frac{Y}{Z}$$

$P = (X, Y, Z)$ is a point in the camera frame. $(x, y)$ is its image-plane point. $f$ is the focal length.
Use it as the nominal model of each camera.

### Thin lens equation

$$\frac{1}{z} + \frac{1}{Z} = \frac{1}{f}$$

$Z$ is the object distance. $z$ is the distance from the lens to the image plane.
Use it to reason about focus and depth of field. For $Z \to \infty$ the model equals the pinhole model.

### Radial distortion

$$\begin{bmatrix} u_d \\ v_d \end{bmatrix} = (1 + k r^2) \begin{bmatrix} u - u_{cd} \\ v - v_{cd} \end{bmatrix} + \begin{bmatrix} u_{cd} \\ v_{cd} \end{bmatrix}, \qquad r^2 = (u - u_{cd})^2 + (v - v_{cd})^2$$

$(u, v)$ are ideal pixel coordinates. $(u_d, v_d)$ are distorted pixel coordinates.
$k$ is the radial distortion factor. $(u_{cd}, v_{cd})$ is the image center.
Use it to correct barrel or pincushion distortion. Calibration gives $k$ for each camera.

### Pixel coordinates

$$u = \alpha \frac{X_C}{Z_C} + u_0, \qquad v = \beta \frac{Y_C}{Z_C} + v_0$$

$\alpha = k_x f$ and $\beta = k_y f$. $k_x$ and $k_y$ are pixels per unit distance.
$(u_0, v_0)$ is the image center in pixels.
Use it when you compute a pixel by hand. The map is not linear in $P_C$.

### Homogeneous coordinates

$$(x_1, x_2) \to (\alpha x_1, \alpha x_2, \alpha), \qquad (y_1, y_2, y_3) \to \left(\frac{y_1}{y_3}, \frac{y_2}{y_3}\right)$$

The scale $\alpha \neq 0$ is free. The 3D case adds one more coordinate in the same way.
Use them to make the projection a linear map.

### Camera matrix (intrinsic parameters)

$$\begin{bmatrix} K & 0_{3 \times 1} \end{bmatrix} P_C^h = p^h, \qquad K := \begin{bmatrix} \alpha & \gamma & u_0 \\ 0 & \beta & v_0 \\ 0 & 0 & 1 \end{bmatrix}$$

$P_C^h = (X_C, Y_C, Z_C, 1)$. $p^h = (Z_C u, Z_C v, Z_C)$. $\gamma$ is the skewness parameter.
Use $K$ for each conversion between a camera-frame ray and a pixel.

### Extrinsic parameters

$$P_C = t + R P_W, \qquad \begin{bmatrix} P_C \\ 1 \end{bmatrix} = \begin{bmatrix} R & t \\ 0_{1 \times 3} & 1 \end{bmatrix} \begin{bmatrix} P_W \\ 1 \end{bmatrix}$$

$t$ is the vector from the camera origin $O_C$ to the world origin $O_W$, in camera coordinates.
$R$ rotates world coordinates into camera coordinates.
Use it to move a point between the world frame and the camera frame.

### Complete projection

$$p^h = K \begin{bmatrix} R & t \end{bmatrix} P_W^h$$

$M = K[R \; t]$ is the projection matrix. It has 11 degrees of freedom: 5 in $K$, 3 in $R$, 3 in $t$.
Use it to project a known 3D point into an image.

### Direct linear calibration

Input: $n \geq 6$ correspondences $p_i \leftrightarrow P_{W,i}$. Write $M$ by rows $m_1, m_2, m_3$.

$$u_i (m_3 \cdot P_{W,i}^h) - (m_1 \cdot P_{W,i}^h) = 0, \qquad v_i (m_3 \cdot P_{W,i}^h) - (m_2 \cdot P_{W,i}^h) = 0$$

$$\tilde{P} m = 0, \qquad \tilde{P} = \begin{bmatrix} -(P_{W,1}^h)^\top & 0_{1 \times 4} & u_1 (P_{W,1}^h)^\top \\ 0_{1 \times 4} & -(P_{W,1}^h)^\top & v_1 (P_{W,1}^h)^\top \\ \vdots & \vdots & \vdots \end{bmatrix} \in \mathbb{R}^{2n \times 12}$$

$$\min_m \|\tilde{P} m\|^2 \quad \text{subject to} \quad \|m\|^2 = 1$$

1. Stack two rows of $\tilde{P}$ for each correspondence.
2. Compute the SVD $\tilde{P} = U \Sigma V^\top$.
3. Take $m$ as the column of $V$ with the smallest singular value.
4. Reshape $m$ into $M = [c_1 \; c_2 \; c_3 \; c_4]$.
5. Compute the RQ factorization $[c_1 \; c_2 \; c_3] = K R$. $K$ is upper triangular. $R$ is orthogonal.
6. Compute $t = K^{-1} c_4$.

Use it when you have a 3D target with known, non-planar points.

### Constrained least squares (Example 6.5.1)

$$\min_x \|Ax\|^2 \;\; \text{s.t.} \;\; \|x\|^2 = 1 \quad \Longrightarrow \quad A^\top A x = \lambda x$$

The optimum is the eigenvector of $A^\top A$ with the smallest eigenvalue.
Use it for each homogeneous linear system in chapters 6 and 7.

### Flexible calibration with a planar target

Put the world origin on the plane, thus $Z_W = 0$.

$$p^h = H \tilde{P}_W^h, \qquad H = K \begin{bmatrix} r_1 & r_2 & t \end{bmatrix} = \begin{bmatrix} \tilde{c}_1 & \tilde{c}_2 & \tilde{c}_3 \end{bmatrix}, \qquad \tilde{P}_W^h = \begin{bmatrix} X_W & Y_W & 1 \end{bmatrix}^\top$$

$r_1$ and $r_2$ are orthonormal. This gives two constraints for each image:

$$\tilde{c}_1^\top B \tilde{c}_2 = 0, \qquad \tilde{c}_1^\top B \tilde{c}_1 = \tilde{c}_2^\top B \tilde{c}_2, \qquad B = K^{-\top} K^{-1}$$

$$b = \begin{bmatrix} B_{11} & B_{12} & B_{22} & B_{13} & B_{23} & B_{33} \end{bmatrix}^\top, \qquad \tilde{c}_i^\top B \tilde{c}_j = v_{ij}^\top b$$

$$v_{ij} = \begin{bmatrix} \tilde{c}_{i1}\tilde{c}_{j1}, & \tilde{c}_{i1}\tilde{c}_{j2} + \tilde{c}_{i2}\tilde{c}_{j1}, & \tilde{c}_{i2}\tilde{c}_{j2}, & \tilde{c}_{i3}\tilde{c}_{j1} + \tilde{c}_{i1}\tilde{c}_{j3}, & \tilde{c}_{i3}\tilde{c}_{j2} + \tilde{c}_{i2}\tilde{c}_{j3}, & \tilde{c}_{i3}\tilde{c}_{j3} \end{bmatrix}^\top$$

$$\begin{bmatrix} v_{12}^\top \\ (v_{11} - v_{22})^\top \end{bmatrix} b = 0 \;\; \text{per image}, \qquad V b = 0, \; V \in \mathbb{R}^{2N \times 6}$$

$$\min_b \|V b\|^2 \quad \text{subject to} \quad \|b\|^2 = 1$$

Intrinsic parameters from $B$:

$$\begin{aligned}
v_0 &= \frac{B_{12}B_{13} - B_{11}B_{23}}{B_{11}B_{22} - B_{12}^2}, &
\lambda &= B_{33} - \frac{B_{13}^2 + v_0 (B_{12}B_{13} - B_{11}B_{23})}{B_{11}}, \\
\alpha &= \sqrt{\frac{\lambda}{B_{11}}}, &
\beta &= \sqrt{\frac{\lambda B_{11}}{B_{11}B_{22} - B_{12}^2}}, \\
\gamma &= \frac{-B_{12}\alpha^2\beta}{\lambda}, &
u_0 &= \frac{\gamma v_0}{\beta} - \frac{B_{13}\alpha^2}{\lambda}
\end{aligned}$$

$\lambda$ is a scale. $B$ has six degrees of freedom and $K$ has five parameters.

Extrinsic parameters from one new homography and a known $K$:

$$r_1 = \frac{K^{-1}\tilde{c}_1}{\|K^{-1}\tilde{c}_1\|}, \quad r_2 = \frac{K^{-1}\tilde{c}_2}{\|K^{-1}\tilde{c}_2\|}, \quad r_3 = r_1 \times r_2, \quad t = \frac{K^{-1}\tilde{c}_3}{\|K^{-1}\tilde{c}_1\|}$$

$$\min_R \|R - Q\|^2 \;\; \text{s.t.} \;\; R^\top R = I, \qquad Q = \begin{bmatrix} r_1 & r_2 & r_3 \end{bmatrix} = U \Sigma V^\top \; \Rightarrow \; R = U V^\top$$

1. Take $N \geq 3$ images of the planar target from different perspectives.
2. Estimate one homography $H$ for each image with the direct linear procedure.
3. Stack two rows of $V$ for each image.
4. Solve for $b$ with the SVD.
5. Compute $K$ from $b$.
6. Compute $r_1$, $r_2$, $r_3$ and $t$ for each image.
7. Project $Q$ onto a valid rotation with $R = UV^\top$.

Use it for each standard chessboard calibration. With the skewness $\gamma$ in $K$, $N \geq 3$ is necessary.

### Camera auto-calibration

$$p^\top F p' = 0, \qquad E = [t]_\times R, \qquad E = K^\top F K, \qquad E = U \Sigma V^\top, \; \Sigma = \operatorname{diag}(1, 1, 0)$$

$$R_1 = U W V^\top, \quad R_2 = U W^\top V^\top, \quad t_1 = U[:, 2], \quad t_2 = -U[:, 2], \qquad W = \begin{bmatrix} 0 & -1 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}$$

$$\begin{bmatrix} u P_3^\top - P_1^\top \\ v P_3^\top - P_2^\top \\ u' P_3'^\top - P_1'^\top \\ v' P_3'^\top - P_2'^\top \end{bmatrix} \begin{bmatrix} X \\ Y \\ Z \\ 1 \end{bmatrix} = 0, \qquad \sum_{i=1}^{N} \sum_{j=1}^{M} \left\| p_{ij} - P_i(K, R_i, t_i) X_j \right\|^2$$

$F$ is the fundamental matrix. $E$ is the essential matrix. $P_1, P_2, P_3$ are the rows of the projection matrix $P = K[R \; t]$.
$p_{ij}$ is the observation of 3D point $X_j$ in image $i$. $N$ is the image count. $M$ is the point count.

1. Detect and match key points across the views, for example with SIFT.
2. Build one row of $W$ for each match. Solve $Wf = 0$ with the SVD. The result is $F$.
3. Compute $E = K^\top F K$ with the current estimate of $K$. Decompose $E$ into candidate $R$ and $t$.
4. Triangulate the 3D points. Keep the $R$, $t$ that put most points in front of both cameras.
5. Minimize the reprojection sum over $K$, $R_i$, $t_i$, for example with Levenberg-Marquardt.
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
| Thin lens model | The image plane sits at the focus distance $z$. | A point is sharp only inside the depth of field. |
| Radial distortion model | One factor $k$. The distortion center is the image center. | Judgment: a wide-angle wrist lens needs more terms. OpenCV fits them. |
| Direct linear calibration | $n \geq 6$ exact, known 3D points. | Exactly 6 points give a fragile solution. Use more points and least squares. |
| Flexible calibration | All target points lie on one plane, $Z_W = 0$. $N \geq 3$ views. | $r_1, r_2, r_3$ are not orthonormal after noise. The SVD projection repairs $R$. |
| Auto-calibration | Static scene. Constant $K$ in all views. Good correspondences. | The procedure needs an initial $K$ and iterates. A bad start can stop at a wrong estimate (Judgment). |
| Essential matrix decomposition | The correct $R$, $t$ gives positive depths. | Several candidates exist. Only the positive-depth test selects one. |
| Structured light RGB-D | Low ambient infrared light. | Bright ambient light breaks it. Accurate range is 0.5 to 4 m. |
| Time-of-flight RGB-D | One reflection path. | Multipath interference. Resolution is lower than structured light. |
| Consumer RGB-D in general | Range 0.5 to 5 m. Diffuse, opaque surfaces. | Error grows quadratically with distance. Transparent and reflective surfaces give no depth. Dark surfaces give holes. |
| Factory RGB-D calibration | It is accurate enough. | High-precision tasks need a custom calibration with a target visible in RGB and infrared. |
| Several RGB-D cameras | The projectors do not overlap. | The infrared projectors interfere. Sunlight also interferes. |

## Use in Our Project

The chapter has no hand-eye calibration method. The hand-eye rows below are judgment, built on Section 6.5.2.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Camera matrix $K$ | MuJoCo cameras define `fovy`, not $K$. `imitation_learning/so101_gym/assets/scene_so100.xml` uses `fovy="78"`. | Judgment: compute $\beta = (h/2)/\tan(\text{fovy}/2)$, $\alpha = \beta$, $u_0 = w/2$, $v_0 = h/2$, $\gamma = 0$. |
| Camera matrix $K$, real camera | `mujoco_playground/robots/so101/real/constant.py`: 320 x 240 at 30 FPS. The policy image is 64 x 64. | Calibrate at 320 x 240. Judgment: scale $\alpha$, $\beta$, $u_0$, $v_0$ by the resize factor, after the crop offset. |
| Flexible calibration, intrinsic parameters | Both USB cameras, before any recording. | Take 20 chessboard images per camera. Run your `compute_intrinsics` from `ch06`. Compare with `cv2.calibrateCamera`. |
| Match the simulated camera to the real camera | `cam_fovy` randomization, scale 0.9 to 1.1, in `pick_cube/so101/task.py`. | Convert the calibrated $\beta$ to a vertical field of view. Set the MJCF `fovy` to it. Check that it sits inside the band. |
| Radial distortion | The MuJoCo renderer has no lens distortion. | Undistort the real wrist image before the resize. Judgment: this closes one camera appearance gap at no training cost. |
| Extrinsic parameters from one homography | Overhead camera, fixed above the table (eye-to-hand). | Judgment: put the chessboard at a measured pose in the robot base frame. Compute $R$, $t$ with `compute_extrinsics`. Chain the two transforms. |
| Extrinsic parameters, wrist camera (eye-in-hand) | `cam_pos` randomization of 5 mm and `cam_quat` randomization of 4 degrees for the wrist camera. | Judgment: record board poses at 15 arm poses. Solve with `cv2.calibrateHandEye`. Set the MJCF camera pose to the result. |
| Calibration accuracy target | Same randomization terms. | Judgment: the hand-eye residual must be below 5 mm and 4 degrees. If not, widen the randomization. |
| Projection $p^h = K[R \; t]P_W^h$ | Success check on the real arm. `rewards["success"]` uses `distance_threshold = 0.05` in simulation. | Judgment: project the target position into the overhead image. Draw it in Rerun. Compare with the detected cube pixel. |
| Auto-calibration | `examples-monorepo` `pysfm` (`pysfm-vid-recon-demo`, camera model `SIMPLE_RADIAL`). | Use it as a cross-check of $K$ from a video of the table. Its one radial parameter matches the $k$ model here. |
| Auto-calibration, rig | `examples-monorepo` `monoprior` (`calibrate_synced_videos.py`). | Use it as a first overhead-to-wrist estimate. The repo has no ChArUco or hand-eye solver. Use OpenCV for the final value. |
| Auto-calibration output | `VLSplat` needs `images/` and a COLMAP `sparse/0/` model. | Run `pysfm` on a table video. Give its COLMAP model to `VLSplat`. |
| RGB-D range limit | The purchase list has a later RealSense. | Mount it above the table, not on the wrist. The wrist-to-cube distance is below the 0.5 m range that the chapter states. |
| Direct linear calibration with a 3D target | Not used directly. | A planar chessboard is easier. Use the method to understand `cv2.solvePnP` style problems. |
| CCD and CMOS sensor physics | Not used directly. | Useful when you select a camera: exposure time and rolling shutter matter on a moving wrist (Judgment). |

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch06/exercises/camera_extrinsics.ipynb` with `camera_calibration.py` | Chessboard world coordinates, corner detection, `compute_homography`, `compute_extrinsics`, `transform_world_to_pixel`. | 1 |
| `ch06/exercises/camera_intrinsics.ipynb` with `camera_calibration.py` | `compute_intrinsics`: $K$ from a list of homographies (Section 6.5.2). | 2 |
| `ch06/sift_feature_matching.ipynb` (complete example) | SIFT detection and matching: step 1 of auto-calibration. | 3 |
| `ch06/exercises/chessboard/board-01.png` to `board-23.png` | The 23 calibration images for both exercises. | Data |

The `YOUR CODE` blocks are in `camera_calibration.py`. The extrinsics notebook uses `ipywidgets` and needs a browser session.

Self-check questions:

| Question | Answer from the chapter |
|---|---|
| How many degrees of freedom has the projection matrix? | 11: 5 intrinsic, 3 rotation, 3 translation. |
| Why the constraint $\lVert m \rVert^2 = 1$? | It excludes the trivial solution $m = 0$. |
| How many correspondences does direct linear calibration need? | At least 6. Use more for robustness. |
| Why do planar-target images give constraints on $K$? | $r_1$ and $r_2$ are orthonormal. This gives two equations in $B = K^{-\top}K^{-1}$ per image. |
| How does auto-calibration select the correct $R$, $t$? | Most triangulated points must have positive depth in both cameras. |

## Further Reading

| Reference | Why the chapter recommends it |
|---|---|
| Torralba, Isola, Freeman (2024), "Foundations of Computer Vision" | Image systems and camera models in depth. |
| OpenCV library documentation | Practical calibration algorithms and code. |
| Tsai (1987) | Original camera calibration work. |
| Lowe (1999) | SIFT features. |
| Triggs et al. (2000) | Bundle adjustment. |
| Zhang, flexible calibration (the chapter cites it in Section 6.5.2) | The planar-target method. |
