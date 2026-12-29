# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # The camera: the matrix K in the first code cell of third_party/pora-exercises/ch06/exercises/camera_extrinsics.ipynb
    K = np.array([[471.87661974, 8.08064642, 289.24694223], [0.0, 435.6080468, 219.34418427], [0.0, 0.0, 1.0]])
    DOUBLE = K * [[2, 2, 1], [2, 2, 1], [1, 1, 1]]  # section 1: a camera with twice the focal lengths and skew
    TRUE = np.array([K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2]])  # alpha, beta, gamma, u0, v0
    # The board of camera_calibration.py beside it: 9 x 7 inner corners, squares of 0.0205 m, the top row first
    X, Y = (g.flatten() for g in np.meshgrid(0.0205 * np.arange(9), 0.0205 * np.arange(7)[::-1]))
    BOARD = np.stack([X, Y, np.ones(63)])  # one column [X, Y, 1] for each corner
    NOISE = np.random.default_rng(0).normal(size=(60, 23, 2, 63))  # 60 calibrations, 23 pictures, (u, v), 63 corners


@app.function
def board_pose(k, tilt, distance=0.35):
    """Pose of the board in picture k: its middle on the camera axis, leaned by `tilt` degrees, nine directions in turn."""
    a, b = np.radians(120 * k + 40 * (k // 3)), np.radians(tilt)
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    lean = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    R = turn @ lean @ turn.T @ np.diag([1, -1, -1])  # the board Y axis points up, the pixel rows count down
    return R, np.array([0, 0, distance]) - R @ [X.mean(), Y.mean(), 0]


# The next three functions come from the solved exercise third_party/pora-exercises/ch06/exercises/camera_calibration.py. They take many pictures at once.
@app.function
def transform_world_to_pixel(K, R, t):
    p = K @ (R @ np.stack([X, Y, 0 * X]) + t[:, None])
    return p[:2] / p[2]


@app.function
def compute_homography(uv):
    u, v = uv[..., 0, :, None], uv[..., 1, :, None]
    P = np.broadcast_to(BOARD.T, uv.shape[:-2] + (63, 3))
    O = np.zeros_like(P)
    A = np.concatenate([np.concatenate([-P, O, u * P], -1), np.concatenate([O, -P, v * P], -1)], -2)  # two rows a corner
    return np.linalg.svd(A, full_matrices=False)[2][..., -1, :].reshape(uv.shape[:-2] + (3, 3))


@app.function
def compute_intrinsics(H):
    def v(i, j):
        a, b = H[..., i], H[..., j]
        return np.stack([a[..., 0] * b[..., 0], a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0], a[..., 1] * b[..., 1],
                         a[..., 2] * b[..., 0] + a[..., 0] * b[..., 2], a[..., 2] * b[..., 1] + a[..., 1] * b[..., 2],
                         a[..., 2] * b[..., 2]], -1)

    V = np.concatenate([v(0, 1), v(0, 0) - v(1, 1)], -2)  # two rows a picture
    B11, B12, B22, B13, B23, B33 = np.moveaxis(np.linalg.svd(V, full_matrices=False)[2][..., -1, :], -1, 0)
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12**2)
    lam = B33 - (B13**2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha, beta = np.sqrt(lam / B11), np.sqrt(lam * B11 / (B11 * B22 - B12**2))
    gamma = -B12 * alpha**2 * beta / lam
    return np.stack([alpha, beta, gamma, gamma * v0 / beta - B13 * alpha**2 / lam, v0], -1)


@app.function
def centered_homography(uv):
    """The same step with the pixel origin in the middle of the 640 x 480 pictures of the exercise, then moved back."""
    return np.array([[1, 0, 320], [0, 1, 240], [0, 0, 1]]) @ compute_homography(uv - [[320], [240]])


@app.function
def homographies(n, tilt, sigma, solve=compute_homography):
    """Homographies of n pictures in each of the 60 calibrations. Each corner gets normal noise of sigma pixels."""
    exact = np.stack([transform_world_to_pixel(K, *board_pose(k, tilt)) for k in range(n)])
    return solve(exact + sigma * NOISE[:, :n])


@app.function
def spread_and_shift(found, true):
    """RMS distance of the results from their middle, and distance of the middle from the true value."""
    middle = found.mean(0)
    return np.sqrt(np.mean(np.sum((found - middle) ** 2, -1))), np.linalg.norm(middle - true)


@app.function
def test_exact_corners_give_the_camera():
    R, t = board_pose(4, 30)
    H, M = compute_homography(transform_world_to_pixel(K, R, t)), K @ np.column_stack([R[:, :2], t])  # M: equation 6.27
    assert np.allclose(H / H[2, 2], M / M[2, 2], atol=1e-6)
    for solve in (compute_homography, centered_homography):
        assert np.allclose(compute_intrinsics(homographies(3, 30, 0.0, solve)[0]), TRUE, atol=1e-4)  # three pictures suffice


@app.function
def test_a_flat_board_cannot_tell_two_cameras_apart():
    gap = [np.abs(transform_world_to_pixel(K, *board_pose(0, a)) - transform_world_to_pixel(DOUBLE, *board_pose(0, a, 0.7))).max()
           for a in (0, 30)]
    assert gap[0] < 1e-9 and gap[1] > 5
    alpha, beta = compute_intrinsics(homographies(9, 5, 0.5))[:, :2].T
    assert np.std(alpha / beta) / np.mean(alpha / beta) < 0.02 * np.std(alpha) / np.mean(alpha)  # section 2: the ratio is right


@app.function
def test_the_shift_grows_with_the_square_of_the_noise():
    centre = lambda sigma, solve=compute_homography: compute_intrinsics(homographies(9, 30, sigma, solve))[:, 3:]
    shift = [np.linalg.norm((centre(s) + centre(-s)).mean(0) / 2 - TRUE[3:]) for s in (0.5, 1.0)]  # +noise and -noise cancel
    assert 3.8 < shift[1] / shift[0] < 4.2
    (spread, off), (spread_c, off_c) = (spread_and_shift(centre(2.0, f), TRUE[3:]) for f in (compute_homography, centered_homography))
    assert off > 8 * off_c and abs(spread - spread_c) < 0.2  # section 4: the pixel origin makes the shift


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    def number(latex, note, **parameter):
        return mo.ui.anywidget(TangleLatex(latex=latex, parameters={"v": parameter}, notes={"v": note}, theme="light"))

    def cloud(found, true, x=(265, 325, "image center u₀"), y=(256, 202, "image center v₀")):
        x, y = ({"domain": axis[:2], "label": axis[2] + " [pixels]", "grid": True, "ticks": 5} for axis in (x, y))
        return ObservablePlot("""
            Plot.plot({
                width, height, marginLeft: 60, marginBottom: 52, style: { fontSize: "15px" }, x: { ...x, labelOffset: 44 }, y,
                marks: [Plot.dot(found, { fill: "#246bce", fillOpacity: 0.55, r: 5, clip: true }),
                    Plot.link([[...truth, ...middle]], { x1: "0", y1: "1", x2: "2", y2: "3", stroke: "#b45b1b", strokeWidth: 5 }),
                    Plot.dot([truth], { symbol: "plus", stroke: "#111111", strokeWidth: 3.5, r: 10 })],
            })
            """, variables={"found": found.tolist(), "truth": true.tolist(), "middle": found.mean(0).tolist(), "x": x, "y": y},
            width=560, height=500)

    return ObservablePlot, cloud, mo, number


@app.cell(hide_code=True)
def _(mo, number):
    lean = number(r"u = \frac{\alpha X_C + \gamma Y_C}{Z_C} + u_0, \qquad \text{tilt} = \note{v}{\tangle{v}}^\circ", "of the board",
                  value=0, min_value=0, max_value=60, step=1, digits=0, color="#246bce")
    mo.vstack([mo.md(rf"""
    # Camera calibration from a chessboard

    A robot sees a cup in pixel column 400. In which direction is the cup?
    The camera matrix $K$ answers this. Camera calibration measures $K$ from pictures of a known object.
    Here the object is a chessboard with 9 by 7 inner corners and squares of 20.5 mm.
    The board is flat. So one 3 by 3 matrix, the homography $H$, sends each board point $(X, Y)$ to its pixel $(u, v)$:

    $$Z_C \begin{{bmatrix}} u \\ v \\ 1 \end{{bmatrix}} = H \begin{{bmatrix}} X \\ Y \\ 1 \end{{bmatrix}},
    \qquad H = K \, [\, r_1 \;\; r_2 \;\; t \,],
    \qquad K = \begin{{bmatrix}} \alpha & \gamma & u_0 \\ 0 & \beta & v_0 \\ 0 & 0 & 1 \end{{bmatrix}}$$

    $\alpha$ and $\beta$ are the focal lengths in pixels, $(u_0, v_0)$ is the image center, and $\gamma$ is the skew.
    $r_1$ and $r_2$ are the two board axes seen from the camera. $t$ is the board position, and $Z_C$ is the depth of the point.
    Each picture gives one $H$. Several $H$ together give $K$. The formulas are equations 6.26 and 6.27 of [Principles of Robot Autonomy](https://porabook.com/book/camera-models/).
    The code comes from the solved exercise [`camera_calibration.py`](https://github.com/StanfordASL/pora-exercises/blob/main/ch06/exercises/camera_calibration.py).
    This chapter knows the true camera: the $K$ of the exercise, with $\alpha$ = {K[0, 0]:.1f} and $\beta$ = {K[1, 1]:.1f}.
    It projects the corners, adds noise and calibrates again. So you see each error.

    ## 1. Why must the board tilt?

    Two cameras look at the board. The second one has twice the focal lengths and skew, and it stands twice as far away.
    Can one picture tell them apart? Decide for a board that faces the camera, then for a tilted one. Drag the tilt.
    """), lean])
    return (lean,)


@app.cell(hide_code=True)
def _(ObservablePlot, lean, mo):
    _tilt = lean.values["v"]
    _near = transform_world_to_pixel(K, *board_pose(0, _tilt))
    _far = transform_world_to_pixel(DOUBLE, *board_pose(0, _tilt, 0.7))
    _plot = ObservablePlot("""
        Plot.plot({
            width, height, aspectRatio: 1, marginLeft: 60, marginBottom: 52, style: { fontSize: "15px" },
            x: { domain: [160, 420], ticks: 5, label: "pixel column u", labelOffset: 44 }, y: { domain: [325, 115], ticks: 5, label: "pixel row v" },
            marks: [Plot.dot(far, { stroke: "#b45b1b", strokeWidth: 2.5, r: 8 }), Plot.dot(near, { fill: "#147a68", r: 4.5 })],
        })
        """, variables={"near": _near.T.tolist(), "far": _far.T.tolist()}, width=620, height=510)
    mo.vstack([_plot, mo.md(rf"""
    Green dots: the camera at 0.35 m. Orange rings: the camera with doubled focal lengths at 0.70 m.
    Largest distance between a dot and its ring: **{np.linalg.norm(_near - _far, axis=0).max():.1f} pixels**.
    """), mo.accordion({"Answer": mo.md(r"""
    A board that faces the camera gives the same picture in both cameras. All its corners have one depth $Z_C$.
    Double $\alpha$, $\gamma$ and $Z_C$, and the fraction in the formula stays the same.
    On a tilted board the corners have different depths. The second camera adds 0.35 m to each of them.
    That doubles only the depth of the middle row, so the other rows move in the picture.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo, number):
    tilt = number(r"\tilde c_1^\top B \, \tilde c_2 = 0, \qquad \tilde c_1^\top B \, \tilde c_1 = \tilde c_2^\top B \, \tilde c_2, "
                  r"\qquad \text{tilt} = \note{v}{\tangle{v}}^\circ", "of each board",
                  value=5, min_value=5, max_value=60, step=1, digits=0, color="#246bce")
    percent = lambda a: 100 * a.std() / a.mean()
    spreads = {a: percent(compute_intrinsics(homographies(9, a, 0.5))[:, 0]) for a in (10, 15, 20, 30, 60)}
    mo.vstack([mo.md(rf"""
    ## 2. How much tilt is enough?

    The board axes $r_1$ and $r_2$ are perpendicular and have the same length.
    With $B = K^{{-\top}} K^{{-1}}$ and the first two columns $\tilde c_1, \tilde c_2$ of $H$, this gives two equations a picture (6.28).
    They are linear in the six different entries of $B$. Three pictures or more give $B$, and equation 6.34 turns $B$ into $K$.

    Each corner now has normal noise with $\sigma$ = 0.5 pixels. One calibration uses nine pictures, each tilted in another direction.
    The plot repeats the calibration {len(NOISE)} times with new noise.
    At which tilt does the spread of $\alpha$ fall below 1 % of $\alpha$? Decide, then drag.
    """), tilt])
    return percent, spreads, tilt


@app.cell(hide_code=True)
def _(cloud, mo, percent, spreads, tilt):
    _found = compute_intrinsics(homographies(9, tilt.values["v"], 0.5))[:, :2]
    mo.vstack([cloud(_found, TRUE[:2], (425, 575, "focal length α"), (395, 535, "focal length β")), mo.md(rf"""
    Blue: one dot for each calibration. Plus: the true camera. Orange: the way from the true camera to the middle of the dots.
    The spread (standard deviation) of $\alpha$ is **{percent(_found[:, 0]):.1f} %** of its mean.
    """), mo.accordion({"Answer": mo.md(rf"""
    Between 15° and 20°. The spread is {spreads[10]:.1f} % at 10°, {spreads[15]:.1f} % at 15° and {spreads[20]:.1f} % at 20°.
    More tilt gives less and less: {spreads[30]:.1f} % at 30° and {spreads[60]:.1f} % at 60°.
    At a small tilt the dots lie on a line. These are the cameras of section 1: longer focal lengths, larger distance.
    The ratio $\alpha / \beta$ is right at 5° too. Only the common size is open.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo, number):
    noise = number(r"\min_h \lVert A h \rVert^2 \;\; \text{with} \;\; \lVert h \rVert = 1, \qquad \sigma = \note{v}{\tangle{v}} \text{ pixels}",
                   "noise of a corner", value=0.5, min_value=0.0, max_value=2.5, step=0.1, digits=1, color="#b45b1b")
    low, high = (spread_and_shift(compute_intrinsics(homographies(9, 30, s))[:, 3:], TRUE[3:]) for s in (0.5, 2.0))
    mo.vstack([mo.md(r"""
    ## 3. Four times the noise: four times the error?

    Each corner gives two equations that are linear in the nine entries $h$ of $H$ (6.20):

    $$u \, (h_3 \cdot P) - h_1 \cdot P = 0, \qquad v \, (h_3 \cdot P) - h_2 \cdot P = 0, \qquad P = [X \;\; Y \;\; 1]^\top$$

    $h_1, h_2, h_3$ are the rows of $H$. The matrix $A$ stacks the equations of the 63 corners.
    The singular value decomposition (SVD) finds the $h$ of length 1 with the smallest $\lVert A h \rVert$ (6.23).
    The board tilts by 30° in nine pictures. The plot shows the image center $(u_0, v_0)$.
    The noise grows from 0.5 to 2 pixels. What happens to the cloud and to its middle? Decide, then drag $\sigma$.
    """), noise])
    return high, low, noise


@app.cell(hide_code=True)
def _(cloud, high, low, mo, noise):
    _found = compute_intrinsics(homographies(9, 30, noise.values["v"]))[:, 3:]
    _spread, _shift = spread_and_shift(_found, TRUE[3:])
    mo.vstack([cloud(_found, TRUE[3:]), mo.md(rf"""
    Spread: the dots lie **{_spread:.1f} pixels** (RMS) from their middle.
    Shift: the middle lies **{_shift:.1f} pixels** from the true center, the orange line.
    """), mo.accordion({"Answer": mo.md(rf"""
    The spread grows about four times, from {low[0]:.1f} to {high[0]:.1f} pixels.
    The shift grows much faster, from {low[1]:.1f} to {high[1]:.1f} pixels. Twice the noise gives four times the shift.
    So at small noise the spread is the larger error, and at large noise the shift is.
    """)})])
    return


@app.cell(hide_code=True)
def _(mo, number):
    pictures = number(r"V b = 0, \qquad V \in \mathbb{R}^{2N \times 6}, \qquad N = \note{v}{\tangle{v}}", "pictures",
                      value=3, min_value=3, max_value=23, step=1, digits=0, color="#147a68")
    many = homographies(23, 30, 2.0)  # solved once; a drag takes the first N pictures of each calibration
    few, full, fixed = (spread_and_shift(compute_intrinsics(H)[:, 3:], TRUE[3:]) for H in (
        many[:, :3], many, homographies(23, 30, 2.0, centered_homography)))
    mo.vstack([mo.md(r"""
    ## 4. Do more pictures remove the error?

    All pictures share one camera, so their equations go into one matrix $V$ with two rows a picture (6.32).
    $b$ holds the six entries of $B$. The exercise has 23 pictures of its board, and its notebook uses nine.
    The noise stays at 2 pixels and the tilt at 30°. Which part of the error falls with more pictures? Decide, then drag $N$.
    """), pictures])
    return few, fixed, full, many, pictures


@app.cell(hide_code=True)
def _(cloud, few, fixed, full, many, mo, pictures):
    _found = compute_intrinsics(many[:, :int(pictures.values["v"])])[:, 3:]
    _spread, _shift = spread_and_shift(_found, TRUE[3:])
    mo.vstack([cloud(_found, TRUE[3:]), mo.md(rf"""
    Spread: **{_spread:.1f} pixels**. Shift: **{_shift:.1f} pixels**.
    """), mo.accordion({"Answer": mo.md(rf"""
    Only the spread. It falls from {few[0]:.1f} pixels with 3 pictures to {full[0]:.1f} pixels with 23.
    The shift stays: {few[1]:.1f} pixels with 3 pictures and {full[1]:.1f} pixels with 23.

    The shift comes from the pixel origin in the corner of the picture. Count the pixels from the middle of the picture instead.
    Then each equation of section 3 keeps its error, but the rule $\lVert h \rVert = 1$ picks another $h$.
    With 23 pictures the shift is then {fixed[1]:.1f} pixels, and the spread is {fixed[0]:.1f} pixels.
    The function `centered_homography` of this chapter does this step. The code of the exercise does not have it.
    """)})])
    return


if __name__ == "__main__":
    app.run()
