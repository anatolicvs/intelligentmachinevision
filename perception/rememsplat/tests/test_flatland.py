import numpy as np

from perception.rememsplat import flatland as F


def test_a_perfect_layer_gives_the_wall_for_every_slope():
    m, wall = F.Map(400), F.wall_colour(0, 4.0)
    x = F.window(0, 4.0)
    m.height.append(np.zeros(400)), m.colour.append(wall(x)), m.added.append(400)
    for slope in (-0.5, 0.0, 0.5):
        np.testing.assert_allclose(m.render(x, slope)[0], wall(x))


def test_the_nearest_layer_wins_and_moves_the_picture():
    m, wall = F.Map(400), F.wall_colour(0, 4.0)
    x = F.window(0, 4.0)
    for e in (0.0, 0.1):
        m.height.append(np.full(400, e)), m.colour.append(wall(x))
    inner = x[(x > 0.5) & (x < 3.5)]
    shown, _, layer = m.render(inner, 0.5)
    assert (layer == 1).all()
    np.testing.assert_allclose(shown, wall(inner + 0.05), atol=0.35 * F.CELL / 0.04 + 1e-9)  # 0.1 m * slope 0.5


def test_memory_saves_splats_and_repair_saves_the_first_chunk():
    runs = {v: [F.run(v, s, chunks=6) for s in range(3)] for v in ("chunks", "spatial", "refined")}
    mean = {v: (np.mean([r["splats"] for r in x]), np.mean([r["psnr_first_chunk"] for r in x], 0)) for v, x in runs.items()}
    assert mean["chunks"][0] > mean["spatial"][0] > mean["refined"][0]
    drop = {v: m[1][0] - m[1][-1] for v, m in mean.items()}
    assert drop["chunks"] > drop["spatial"] > 0 > drop["refined"]
