"""memory.py against the functions of the released code, on a CPU and without weights.

Needs the environment of install_env.sh (torch, gsplat, scikit-learn). In another environment pytest skips the file.
"""

import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from perception.rememsplat import memory as M  # noqa: E402
from perception.rememsplat import upstream as U  # noqa: E402

if not (U.SRC / "splatfactory").is_dir() or importlib.util.find_spec("gsplat") is None:
    pytest.skip("run perception/rememsplat/install_env.sh first", allow_module_level=True)


@pytest.fixture(scope="module")
def E():
    return U.evaluator()


@pytest.fixture(scope="module")
def conf(E):
    """The released options, joined with the defaults of the class."""
    from omegaconf import OmegaConf
    from splatfactory.models.networks.zipsplat_streaming import ZipSplatStreaming
    from splatfactory.utils import experiments

    _, c = experiments.compose_config("rememsplat_noref")
    return OmegaConf.merge(ZipSplatStreaming.base_default_conf, OmegaConf.create(ZipSplatStreaming.default_conf), c.model)


def test_constants_are_the_released_ones(conf):
    sel = conf.streaming.novel_region.learned_selection
    assert (sel.guide_error_low, sel.guide_error_high) == (M.ERROR_LOW, M.ERROR_HIGH)
    assert (sel.prior_scale, conf.streaming.novel_region.patch_threshold) == (M.PRIOR_SCALE, M.PRIOR_CENTRE)
    assert (sel.adaptive_queries.ratio, sel.adaptive_queries.min_tokens) == (M.RATIO, M.MIN_TOKENS)
    assert sel.prune_threshold == M.CUT and sel.opacity_gate and sel.condition == "continuous"
    assert conf.streaming.retrieved_memory.max_tokens == M.MAX_RETRIEVED
    assert conf.gaussians_per_token == U.GAUSSIANS_PER_TOKEN


def test_selection_score(conf):
    from splatfactory.models.networks.zipsplat_streaming import ZipSplatStreaming

    rng = np.random.default_rng(0)
    alpha, error, learned = rng.random((2, 50)), rng.random((2, 50)) * 0.2, rng.normal(size=(1, 100))
    features = torch.zeros(1, 2, 50, 5)
    features[0, ..., 1], features[0, ..., 4] = torch.tensor(1 - alpha), torch.tensor(error)
    me = SimpleNamespace(conf=conf, streaming_selector=lambda x: torch.tensor(learned).reshape(1, 2, 50, 1))
    got = ZipSplatStreaming._selection_scores(me, torch.zeros(1, 2, 50, 4), features)
    want = M.selection_score(M.need(alpha, error).reshape(-1), learned[0])
    np.testing.assert_allclose(got[0].numpy(), want, atol=1e-5)


def test_weighted_kmeans(E):
    from splatfactory.geometry.utils.clustering import hard_kmeans_chunked

    rng = np.random.default_rng(1)
    x, w = rng.normal(size=(300, 8)), rng.random(300)
    start = np.linspace(0, 299, 12).round().astype(int)
    centre, assign = M.weighted_kmeans(x, w, start)
    c, _, a = hard_kmeans_chunked(torch.tensor(x)[None], 12, init_mode="uniform", point_weights=torch.tensor(w)[None])
    assert (a[0].numpy() == assign).all()
    np.testing.assert_allclose(c[0].numpy(), centre, atol=1e-6)


def test_retrieval_counts_views_like_the_released_code(E, conf):
    """The released function returns features. Its observer hook gives the chosen indices."""
    from splatfactory.models.networks.zipsplat_streaming import ZipSplatStreaming

    rng = np.random.default_rng(2)
    n, g = 3000, 32
    centre = rng.uniform(-4, 4, (n, 3))
    T = np.stack([np.eye(4)] * 5)
    T[:, 0, 3] = np.arange(5) * 0.5
    K = np.array([[120.0, 0, 126], [0, 120, 126], [0, 0, 1]])
    data = torch.zeros(1, n * g, 23)
    data[..., :3] = torch.tensor(np.repeat(centre, g, 0))
    data[..., 3:6], data[..., 6], data[..., 10] = 0.01, 1.0, 0.5
    cam = torch.tensor([252, 252, 120.0, 120, 126, 126]).expand(1, 5, 6)
    chunk = {"pose": E.Pose.from_4x4mat(torch.tensor(T, dtype=torch.float32)[None]), "camera": E.Camera(cam),
             "image": torch.zeros(1, 5, 3, 252, 252)}
    seen = {}
    me = SimpleNamespace(conf=conf, _retrieval_observer=lambda i, t: seen.update(index=i[0].numpy()),
                         streaming_memory_norm=lambda x: x, streaming_memory_encoder=lambda x: x)
    me._transform_gaussians = lambda *a, **k: ZipSplatStreaming._transform_gaussians(me, *a, **k)
    me._rotate_sh = ZipSplatStreaming._rotate_sh
    ZipSplatStreaming._retrieve_memory(me, torch.zeros(1, n, 4), E.Gaussians(data), chunk, torch.eye(4)[None])
    count = M.views_that_see(centre, T, K, 252)
    mine = M.retrieve(count, np.random.default_rng(0))
    assert len(seen["index"]) == len(mine)
    # both sets hold the same number of tokens of each view count; only the random choice inside a tie differs
    assert np.sort(count[seen["index"]]).tolist() == np.sort(count[mine]).tolist()


def test_decoder_budget_of_the_first_chunk(conf):
    assert U.CHUNK * (U.SIDE // 14) ** 2 == 7776  # one token for each patch, the number Q of the paper
