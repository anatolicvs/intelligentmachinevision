"""The released weights on a GPU: token counts, causality, the world frame, the effect of each switch.

These tests need the environment of install_env.sh, the weights and a GPU. Without them, pytest skips the file.
"""

import importlib.util

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from perception.recosplat.pose_gap import texture  # noqa: E402
from perception.rememsplat import upstream as U  # noqa: E402

if (not (U.WEIGHTS / "rememsplat_generator.tar").is_file() or not (U.SRC / "splatfactory").is_dir()
        or importlib.util.find_spec("gsplat") is None):
    pytest.skip("run perception/rememsplat/install_env.sh first", allow_module_level=True)

F, Z = 0.9 * 252, 2.0  # focal length in pixels, distance of the wall in metres
K = np.array([[F, 0, 126], [0, F, 126], [0, 0, 1]])
VIEWS, STEP = 48, 6  # the camera moves 6 pixels of the wall for each view


@pytest.fixture(scope="module")
def wall():
    """A camera that moves sideways in front of a textured wall: pictures, poses and depth are exact."""
    big = np.stack([texture(672, seed=s) for s in range(3)], -1)
    rgb = np.stack([big[200:452, STEP * i:STEP * i + 252] for i in range(VIEWS)])
    T = np.tile(np.eye(4), (VIEWS, 1, 1))
    T[:, 0, 3] = 1.0 + np.arange(VIEWS) * STEP / F * Z  # the world origin is not the first camera
    return (rgb * 255).round().astype(np.uint8), T, np.full((VIEWS, 252, 252), Z, np.float32)


@pytest.fixture(scope="module")
def generator():
    return U.load_model(False)


def stream(model, wall, views, variant="generator", **kw):
    rgb, T, depth = wall
    U.set_variant(model, variant)
    return U.run_stream(model, U.prepare(model, rgb[views], K, T[views], depth[views]), **kw)


def psnr(model, m, wall, views):
    rgb, T, _ = wall
    img = U.render(model, m, torch.tensor(T[views]), torch.tensor(K / np.array([[252], [252], [1.0]])), 252)
    gt = torch.tensor(rgb[views] / 255.0).permute(0, 3, 1, 2).to(img)
    return float(-10 * torch.log10((img - gt).square().mean()))


def test_first_chunk_and_world_frame(generator, wall):
    r = stream(generator, wall, np.arange(24))
    assert r.chunk_tokens == [7776] and r.map_sizes == [7776 * 32] and r.chunk_retrieved == [0]
    g = r.maps[0]
    solid = g.opacities[0] > 0.1
    assert abs(float(g.means[0, solid, 2].median()) - Z) < 0.1 * Z  # metres of the world, not units of the model
    assert psnr(generator, g, wall, np.arange(0, 24, 5)) > 32


def test_a_later_chunk_does_not_change_the_first_map(generator, wall):
    one, two = stream(generator, wall, np.arange(24)), stream(generator, wall, np.arange(48))
    assert two.chunk_views == [24, 24]
    assert one.scale != two.scale  # the unit of length is a median over all views of the stream, also the later ones
    shift = (one.maps[0].means - two.maps[0].means).abs().median()
    assert float(shift) < 0.01  # metres: only the unit differs


def test_the_same_views_again_add_few_tokens(generator, wall):
    views = np.r_[np.arange(24), np.arange(24)]
    with_memory, without = stream(generator, wall, views), stream(generator, wall, views, "chunks")
    assert without.chunk_tokens == [7776, 7776] and without.chunk_retrieved == [0, 0]
    assert with_memory.chunk_tokens[1] < 0.01 * 7776
    assert with_memory.chunk_retrieved[1] == 2048


def test_a_variant_of_the_refiner_needs_the_refiner(generator):
    with pytest.raises(ValueError):
        U.set_variant(generator, "full")


def test_the_refiner_improves_the_map(generator, wall):
    before = stream(generator, wall, np.arange(48))
    score = psnr(generator, before.maps[-1], wall, np.arange(0, 48, 5))
    model = U.load_model(True)
    after = stream(model, wall, np.arange(48), "full")
    assert psnr(model, after.maps[-1], wall, np.arange(0, 48, 5)) > score
    assert after.maps[-1].data_.shape[-1] == 59 and before.maps[-1].data_.shape[-1] == 23  # degree 3 against degree 1
