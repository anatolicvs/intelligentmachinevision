# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.23.3", "wigglystuff==0.6.2", "numpy"]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")

with app.setup:
    import numpy as np

    # the car of third_party/pora-exercises/ch15/exercises/kalman_sensor_fusion.ipynb, cells 2, 5 and 8: state [p, v, a], the input is the jerk
    T, Q = 0.01, np.diag([0.0, 0.01, 0.0])  # time step in s, process noise
    A = np.array([[1.0, T, 0.5 * T**2], [0.0, 1.0, T], [0.0, 0.0, 1.0]])
    B = np.array([[T**3 / 6.0], [0.5 * T**2], [T]])
    u = np.hstack([np.ones(100), -np.ones(150), np.ones(50), np.zeros(100), -np.ones(75), np.ones(100), -0.25 * np.ones(100), np.zeros(100)])[None]
    x0, mean0, cov0 = np.array([10.0, 5.0, 0.1]), np.zeros(3), np.diag([100.0, 10.0, 1.0])  # start of the car, start of the filter
    # cell 14: the rows of C and R are IMU, lidar, GNSS; the GNSS reads 10 m too much
    std_imu, std_lidar, std_gnss, gnss_bias = 0.25, 5.0, 5.0, 10.0
    C = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    R = np.diag([std_imu**2, std_lidar**2, std_gnss**2])
    # cell 16: the bias is state 4 of the car, the filter starts it at 0 with the variance 10
    x0_aug, mean0_aug, cov0_aug = np.append(x0, gnss_bias), np.zeros(4), np.diag([100.0, 10.0, 1.0, 10.0])
    # position RMSE in m over the 10 runs of the notebook; test_the_page_repeats_the_numbers_of_the_notebook computes them again
    rmse_runs = {"imu_lidar": 0.935, "biased_gnss": 4.834, "bias_state": 0.774}


@app.function
def kalman_filter_update(A, B, C, Q, R, mean, cov, u, z):
    # from cell 6 of the notebook: predict with the motion model, then correct with all sensors at once (book, section 15.2.1)
    mean_pred = A @ mean + B @ u
    cov_pred = A @ cov @ A.T + Q
    innovation = z - C @ mean_pred          # what the sensors report minus what the filter expects
    S = C @ cov_pred @ C.T + R              # covariance of the innovation
    K = np.linalg.solve(S, C @ cov_pred).T  # Kalman gain: cov_pred Cᵀ S⁻¹
    return mean_pred + K @ innovation, (np.eye(mean.size) - K @ C) @ cov_pred


@app.function
def measure(x0, u, A, B, C, Q, R, seed, bias=0.0):
    # from cell 3, simulate: the true car and its readings; a reading shows the state before the step
    rng, x, z = np.random.default_rng(seed), [x0], []
    for i in range(u.shape[1]):
        eps = rng.multivariate_normal(np.zeros(len(Q)), Q)
        z.append(C @ x[i] + bias + rng.multivariate_normal(np.zeros(len(R)), R))
        x.append(A @ x[i] + B @ u[:, i] + eps)
    return np.array(x), np.array(z)


@app.function
def estimate(u, A, B, C, Q, R, mean0, cov0, z):
    # from cell 3, simulate: one filter step for each reading
    mean, cov = [mean0], [cov0]
    for i in range(u.shape[1]):
        step = kalman_filter_update(A, B, C, Q, R, mean[i], cov[i], u[:, i], z[i])
        mean.append(step[0]), cov.append(step[1])
    return np.array(mean), np.array(cov)


@app.function
def position_rmse(x0, A, B, C, Q, R, mean0, cov0, bias=0.0, num_sims=10):
    # from cell 3, simulate, and rmse of utils.py beside the notebook: the mean over the runs with the seeds 0 to 9
    total = 0.0
    for seed in range(num_sims):
        x, z = measure(x0, u, A, B, C, Q, R, seed, bias)
        total += np.sqrt(np.mean(np.square(estimate(u, A, B, C, Q, R, mean0, cov0, z)[0][:, 0] - x[:, 0])))
    return total / num_sims


@app.function
def observable(A, C):
    # from utils.py beside the notebook: the rows C, CA, CA², ... must span the whole state
    O = np.vstack([C @ np.linalg.matrix_power(A, i) for i in range(len(A))])
    return bool(np.linalg.matrix_rank(O) == len(A))


@app.function
def augment(A, B, C, Q, lidar=0.0):
    # from cell 16: the bias keeps its value and has no noise, the GNSS row reads it; lidar = 1 lets the lidar row read it too
    A_aug, Q_aug = np.eye(4), np.zeros((4, 4))
    A_aug[:3, :3], Q_aug[:3, :3] = A, Q
    return A_aug, np.vstack((B, [[0.0]])), np.hstack((C, [[0.0], [lidar], [1.0]])), Q_aug


@app.function
def plain_error(x, noise, b, s=std_gnss):
    # cell 14 with the two controls of the page: GNSS bias b and GNSS noise s; position estimate minus true position
    R_s = np.diag([std_imu**2, std_lidar**2, s**2])
    z = x[:-1] @ C.T + noise * [1.0, 1.0, s / std_gnss] + [0.0, 0.0, b]
    return estimate(u, A, B, C, Q, R_s, mean0, cov0, z)[0][:, 0] - x[:, 0]


@app.function
def bias_filter(x, z, lidar):
    # cell 16 with the control of the page: lidar = 1 puts the bias x[0, 3] into the lidar reading and into the filter's C'
    A_aug, B_aug, C_aug, Q_aug = augment(A, B, C, Q, lidar)
    mean, cov = estimate(u, A_aug, B_aug, C_aug, Q_aug, R, mean0_aug, cov0_aug, z + [0.0, lidar * x[0, 3], 0.0])
    return mean, cov, observable(A_aug, C_aug)


@app.function
def test_the_page_repeats_the_numbers_of_the_notebook():
    bias, aug = np.array([0.0, 0.0, gnss_bias]), augment(A, B, C, Q)
    # the solved notebook prints these position RMSE values: cell 12 (IMU + lidar) 0.935, cell 14 (+ GNSS with bias) 4.834
    assert round(position_rmse(x0, A, B, C[:2], Q, R[:2, :2], mean0, cov0), 3) == rmse_runs["imu_lidar"]
    assert round(position_rmse(x0, A, B, C, Q, R, mean0, cov0, bias), 3) == rmse_runs["biased_gnss"]
    # cell 16 prints 0.917. It passes the bias in x0_aug and in the argument `bias`: its GNSS reads p + 20 m
    assert round(position_rmse(x0_aug, *aug, R, mean0_aug, cov0_aug, bias), 3) == 0.917
    assert round(position_rmse(x0_aug, *aug, R, mean0_aug, cov0_aug), 3) == rmse_runs["bias_state"]  # the bias once


@app.function
def test_the_plain_filter_keeps_the_share_of_example_15_2_1():
    x, z = measure(x0, u, A, B, C, Q, R, 9)
    noise = z - x[:-1] @ C.T
    for s in (1.0, 5.0, 15.0):  # the bias alone moves the estimate by b σ_lidar² / (σ_lidar² + σ_gnss²)
        moved = plain_error(x, noise, gnss_bias, s) - plain_error(x, noise, 0.0, s)
        assert abs(moved[-1] - gnss_bias * std_lidar**2 / (std_lidar**2 + s**2)) < 1e-4
    assert abs(plain_error(x, noise, gnss_bias)[200:].mean() - 0.5 * gnss_bias) < 0.2  # the run in the plot, after the first 2 s


@app.function
def test_the_bias_state_needs_a_lidar_without_the_bias():
    x, z = measure(x0_aug, u, *augment(A, B, C, Q), R, 9)
    mean, cov, seen = bias_filter(x, z, 0.0)
    assert seen and abs(mean[-1, 3] - gnss_bias) < 4 * np.sqrt(cov[-1, 3, 3]) < 1.1
    # the bias a second time on the GNSS row, as cell 16 of the notebook passes it: the filter finds 20 m
    twice = estimate(u, *augment(A, B, C, Q), R, mean0_aug, cov0_aug, z + [0.0, 0.0, gnss_bias])[0]
    assert abs(twice[-1, 3] - 2 * gnss_bias) < 1.1
    # a shared bias: p + b = 20 m at the start; the filter splits it by its start variances, 10 / (100 + 10) for b
    mean, cov, seen = bias_filter(x, z, 1.0)
    assert not seen and abs(mean[-1, 3] - 20 * 10 / 110) < 0.1 and abs(cov[-1, 3, 3] - (10 - 10**2 / 110)) < 0.01
    assert not observable(augment(A, B, C, Q)[0], augment(A, B, C, Q)[2][[0, 2]])  # no lidar at all: the same loss


@app.cell(hide_code=True)
def _():
    import marimo as mo
    from wigglystuff import ObservablePlot, TangleLatex

    t = T * np.arange(u.shape[1] + 1)
    x, z = measure(x0, u, A, B, C, Q, R, 9)  # seed 9 is the run that the notebook plots
    noise = z - x[:-1] @ C.T
    x_aug, z_aug = measure(x0_aug, u, *augment(A, B, C, Q), R, 9)
    error_plot = """
        Plot.plot({ width, height, marginTop: 30, marginLeft: 60, marginBottom: 45, style: { fontSize: "15px" },
            x: { label: "time in s" }, y: { domain: [-11, 16], grid: true, label: "position estimate minus true position in m" },
            marks: [
                Plot.ruleY([0], { stroke: "#444444", strokeWidth: 2 }),
                Plot.ruleY([bias], { stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.ruleY(formula, { stroke: "#666666", strokeWidth: 2.5, strokeDasharray: "6,5" }),
                Plot.line(error, { stroke: "#246bce", strokeWidth: 3 }),
            ] })
        """
    return ObservablePlot, TangleLatex, error_plot, mo, noise, t, x, x_aug, z_aug


@app.cell(hide_code=True)
def _(TangleLatex, mo):
    offset = mo.ui.anywidget(TangleLatex(
        latex=r"z_{\text{gnss}} = p + \note{b}{\tangle{b}} + \delta_{\text{gnss}}", notes={"b": "bias in m"},
        parameters={"b": {"value": 0.0, "min_value": 0.0, "max_value": 15.0, "step": 1.0, "digits": 0, "color": "#b45b1b"}}, theme="light"))
    mo.vstack([mo.md(rf"""
    # Sensor fusion with a biased sensor

    A car drives along a line. An IMU reads its acceleration. A lidar and a GNSS receiver each read its position.
    A Kalman filter ([chapter 6](06_kalman_1d.py)) fuses the three readings into one estimate.
    Its model of a sensor is the true value plus noise with mean zero. A bias, a constant error of a sensor, breaks this model.
    Source: [Principles of Robot Autonomy, chapter 15](https://porabook.com/book/sensor-fusion/), section 15.2.1 and Problem 2.

    ## 1. The plain filter and a biased GNSS

    The scene is [`third_party/pora-exercises/ch15/exercises/kalman_sensor_fusion.ipynb`](https://github.com/StanfordASL/pora-exercises/blob/main/ch15/exercises/kalman_sensor_fusion.ipynb).
    The state is $x = [p, v, a]$: position, velocity, acceleration. The car starts at {x0[0]:.0f} m with {x0[1]:.0f} m/s.
    The filter starts with all three at zero. Every {T} s the sensors report $z = Cx + \delta$, for {T * u.shape[1]} s.
    The noise $\delta$ has a standard deviation of {std_imu} m/s² for the IMU. For lidar and GNSS it is {std_lidar:.0f} m each.
    The GNSS adds a bias $b$ to its reading. The filter has no model of it:
    """), offset, mo.md(r"With a bias, lidar and GNSS disagree by $b$ on average. Take $b = 10$ m. "
                        r"Does the position estimate settle on the truth, 5 m beside it or 10 m beside it? Decide, then drag $b$.")])
    return (offset,)


@app.cell(hide_code=True)
def _(ObservablePlot, error_plot, mo, noise, offset, t, x):
    _b = offset.values["b"]
    _error = plain_error(x, noise, _b)
    _plot = ObservablePlot(error_plot, variables={"error": np.c_[t, _error].tolist(), "bias": _b, "formula": []}, width=620, height=320)
    mo.vstack([_plot, mo.md(f"Blue: position estimate minus true position. Orange: the bias, $b$ = {_b:.0f} m. "
                            f"After the first 2 s the blue line has the mean {_error[200:].mean():+.2f} m.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo, noise, x):
    _moved = (plain_error(x, noise, gnss_bias) - plain_error(x, noise, 0.0))[-1]
    sigma = mo.ui.anywidget(TangleLatex(
        latex=r"\hat p - p = b\,\frac{\sigma_{\text{lidar}}^2}{\sigma_{\text{lidar}}^2 + \sigma_{\text{gnss}}^2}, "
              r"\qquad \sigma_{\text{gnss}} = \note{s}{\tangle{s}}",
        parameters={"s": {"value": std_gnss, "min_value": 1.0, "max_value": 15.0, "step": 0.5, "digits": 1, "color": "#b45b1b"}},
        notes={"s": "noise of the GNSS in m"}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    5 m beside it: half the bias. Lidar and GNSS have the same variance, so both get the same weight.
    Two such readings fuse to their mean (book, Example 15.2.1). Without noise, the lidar says $p$ and the GNSS says $p + b$.
    In this run the bias alone moves the last estimate by {_moved:.2f} m.
    The notebook takes the root mean square error (RMSE) of the position over 10 runs.
    IMU and lidar give {rmse_runs["imu_lidar"]} m (cell 12). The biased GNSS as third sensor gives {rmse_runs["biased_gnss"]} m (cell 14).
    """)}), mo.md(r"""
    ## 2. A more precise receiver with the same bias

    Two readings $z_1$ and $z_2$ of one quantity fuse to a weighted mean.
    Each reading gets the variance of the other reading as its weight (book, Example 15.2.1):

    $$\mu = \frac{z_1\,\sigma_2^2 + z_2\,\sigma_1^2}{\sigma_1^2 + \sigma_2^2}$$

    Leave out the noise: $z_1 = p$ for the lidar and $z_2 = p + b$ for the GNSS. This part of the bias stays in the estimate $\hat p$:
    """), sigma, mo.md(r"The bias stays at 10 m. A better receiver has less noise: 1 m in place of 5 m. "
                       r"Does the error of the position fall? Decide, then drag $\sigma_{\text{gnss}}$.")])
    return (sigma,)


@app.cell(hide_code=True)
def _(ObservablePlot, error_plot, mo, noise, sigma, t, x):
    _s = sigma.values["s"]
    _error, _share = plain_error(x, noise, gnss_bias, _s), gnss_bias * std_lidar**2 / (std_lidar**2 + _s**2)
    _plot = ObservablePlot(error_plot, variables={"error": np.c_[t, _error].tolist(), "bias": gnss_bias, "formula": [_share]}, width=620, height=320)
    mo.vstack([_plot, mo.md(f"The formula gives {_share:.2f} m (dashed). After the first 2 s the blue line has the mean {_error[200:].mean():+.2f} m. "
                            f"Orange: the bias of {gnss_bias:.0f} m.")])
    return


@app.cell(hide_code=True)
def _(TangleLatex, mo, noise, x):
    _moved = {s: (plain_error(x, noise, gnss_bias, s) - plain_error(x, noise, 0.0, s))[-1] for s in (1.0, 15.0)}
    shared = mo.ui.anywidget(TangleLatex(
        latex=r"C' = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 1 & 0 & 0 & \tangle{c} \\ 1 & 0 & 0 & 1 \end{bmatrix}"
              r"\begin{matrix} \text{IMU} \\ \text{lidar} \\ \text{GNSS} \end{matrix}",
        parameters={"c": {"value": 0.0, "min_value": 0.0, "max_value": 1.0, "step": 1.0, "digits": 0, "color": "#6f5cbd"}}, theme="light"))
    mo.vstack([mo.accordion({"Answer": mo.md(f"""
    No, it rises. With $\\sigma_{{\\text{{gnss}}}} = 1$ m the bias alone moves the last estimate by {_moved[1.0]:.2f} m.
    A small variance tells the filter to trust the GNSS, and the GNSS is wrong by {gnss_bias:.0f} m.
    With $\\sigma_{{\\text{{gnss}}}} = 15$ m the bias moves it by {_moved[15.0]:.2f} m: the GNSS has only {100 * std_lidar**2 / (std_lidar**2 + 15**2):.0f} % of the weight.
    The variance in $R$ describes the noise only. For each value of it, a part of the bias stays in the estimate.
    """)}), mo.md(rf"""
    ## 3. The bias as one more state

    The book makes the bias a state that the filter estimates: $x' = [p, v, a, b]$ (section 15.2.1, "Augmenting the state").
    The bias keeps its value from step to step. So $A$ gets one more 1 on its diagonal, and $B$ and $Q$ get zeros.
    $C$ gets one more column. It says which sensor reads $b$:
    """), shared, mo.md(rf"""
    The filter starts the bias at 0 m with a variance of {cov0_aug[3, 3]:.0f} m². The true bias is {gnss_bias:.0f} m.
    With the 0 in the lidar row, only the GNSS has the bias, as in the notebook. The plot shows the bias estimate.
    Now the lidar gets the same bias: the 0 becomes 1. Does the filter still find the {gnss_bias:.0f} m? Decide, then drag the 0.
    """)])
    return (shared,)


@app.cell(hide_code=True)
def _(ObservablePlot, mo, shared, t, x_aug, z_aug):
    _mean, _cov, _seen = bias_filter(x_aug, z_aug, shared.values["c"])
    _sd = np.sqrt(_cov[:, 3, 3])
    _plot = ObservablePlot("""
        Plot.plot({ width, height, marginTop: 30, marginLeft: 60, marginBottom: 45, style: { fontSize: "15px" },
            x: { label: "time in s" }, y: { domain: [-7, 14], grid: true, label: "bias of the GNSS in m" },
            marks: [
                Plot.areaY(band, { x: "0", y1: "1", y2: "2", fill: "#246bce", fillOpacity: 0.2 }),
                Plot.ruleY([bias], { stroke: "#b45b1b", strokeWidth: 3 }),
                Plot.line(estimate, { stroke: "#246bce", strokeWidth: 3 }),
            ] })
        """, variables={"band": np.c_[t, _mean[:, 3] - 2 * _sd, _mean[:, 3] + 2 * _sd].tolist(), "bias": gnss_bias,
                        "estimate": np.c_[t, _mean[:, 3]].tolist()}, width=620, height=320)
    mo.vstack([_plot, mo.md(f"The bias estimate (blue) ends at {_mean[-1, 3]:.2f} m, with a variance of {_cov[-1, 3, 3]:.2f} m². "
                            f"The band shows two standard deviations of the filter. Orange: the true bias. "
                            f"The position estimate ends {_mean[-1, 0] - x_aug[-1, 0]:+.2f} m from the truth. `observable` returns `{_seen}`.")])
    return


@app.cell(hide_code=True)
def _(mo, x_aug, z_aug):
    _var = {c: bias_filter(x_aug, z_aug, c)[1][-1, 3, 3] for c in (0.0, 1.0)}
    mo.accordion({"Answer": mo.md(f"""
    No. Both position sensors now read $p + b$. Take 1 m from $b$ and add it to $p$: no reading changes.
    The rank test `observable` beside the notebook returns `False` for this $C'$. The data fixes only the sum.
    The filter splits the sum by its start variances: {cov0[0, 0]:.0f} m² for $p$, {cov0_aug[3, 3]:.0f} m² for $b$.
    Its variance of the bias stays at {_var[1.0]:.2f} m². The filter itself reports that it did not learn the bias.
    With a lidar free of the bias, GNSS reading minus lidar reading is $b$ plus noise. The variance falls to {_var[0.0]:.2f} m².
    So the bias state works here because the lidar reads the position without that bias. With no lidar, `observable` returns `False` too.
    Bias state and unbiased lidar give a position RMSE of {rmse_runs["bias_state"]} m over 10 runs. IMU and lidar alone gave {rmse_runs["imu_lidar"]} m.
    Cell 16 of the notebook passes the bias twice: in the start state and in the argument `bias`.
    Its GNSS reads 20 m too much, and its filter finds 20 m. This page passes the bias once.
    """)})
    return


if __name__ == "__main__":
    app.run()
