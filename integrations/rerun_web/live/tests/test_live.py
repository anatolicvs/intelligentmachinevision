"""Tests of the live VLA service without a GPU (ours): wire clients, queue, metrics, page, pre-registered wordings.

Runs in the backend environment, from the repository root:

  $IMV_DATA/rerun_web/live_venv/bin/python -m pytest integrations/rerun_web/live/tests -q

Fake policy, simulator and text encoder stand in for the GPU parts; the Rerun recording goes to an .rrd file.
"""

from __future__ import annotations

import json
import pathlib
import socket
import threading
import time

import numpy as np
import pytest

from integrations.rerun_web.live import backend, live_log, protocol, run_eval
from vla.nemotron_vla import pins, wire

HERE = pathlib.Path(__file__).resolve().parents[1]
DIM = 8


# ---- Fakes ---------------------------------------------------------------------------------------------------

def fake_meta(steps: int = 6) -> tuple[dict, dict]:
    geometry = {"geoms": [{"index": 0, "name": "base/box", "kind": "box", "body": "base", "pos": [0, 0, 0],
                           "quat_wxyz": [1, 0, 0, 0], "size": [0.05, 0.05, 0.05], "rgba": [1, 0, 0, 1]}],
                "bodies": ["base"], "body_ids": [1], "cameras": [{"name": "side", "fovy_deg": 45.0}]}
    meta = {"geometry": geometry, "joint_names": ["j1", "j2"], "control_dt": 0.02, "goals": pins.SO101_GOALS,
            "success_radius": pins.SO101_SUCCESS_RADIUS, "image_size": 8, "steps": steps}
    return meta, {}


class FakeSim:
    """Moves the cube in a straight line toward the side of the sign of the first action number."""

    def __init__(self, steps: int = 6):
        self.meta, self.static_arrays = fake_meta(steps)
        self.k, self.cube = 0, np.array([0.25, 0.0, 0.02])
        self.goal, self.seed = None, None

    def state(self) -> dict:
        return {"step": self.k, "done": self.k >= self.meta["steps"], "sim_s": 0.001, "obs": np.zeros(24, np.float32),
                "body_pos": np.zeros((1, 3), np.float32), "body_quat_wxyz": np.array([[1, 0, 0, 0]], np.float32),
                "cam_pos": np.zeros((1, 3), np.float32), "cam_mat": np.eye(3, dtype=np.float32)[None],
                "qpos": np.zeros(2, np.float32), "cube": self.cube.astype(np.float32),
                "images": {"side": np.zeros((8, 8, 3), np.uint8)}, "jpeg": {"side": b"\xff\xd8\xff\xd9"}}

    def reset(self, goal, seed):
        self.goal, self.seed, self.k = goal, seed, 0
        self.cube = np.array([0.25, 0.0, 0.02])
        return self.state()

    def step(self, action):
        self.k += 1
        target = np.array(pins.SO101_GOALS["left" if action[0] > 0 else "right"])
        self.cube = self.cube + (target - self.cube) / max(1, self.meta["steps"] - self.k + 1)
        return self.state()

    def outcome(self):
        dist = {g: round(float(np.linalg.norm(self.cube - np.asarray(p))), 4) for g, p in pins.SO101_GOALS.items()}
        return {"goal": self.goal, "cube": self.cube.round(4).tolist(), "dist": dist, "nearest": min(dist, key=dist.get),
                "success": dist[self.goal] < pins.SO101_SUCCESS_RADIUS, "seed": self.seed, "steps": self.k,
                "success_radius": pins.SO101_SUCCESS_RADIUS}


class FakePolicy(protocol.PolicyBackend):
    """Goes left when the first number of the text vector is positive."""

    name = "fake"

    def __init__(self):
        texts = [pins.SO101_INSTRUCTIONS["left"], pins.SO101_INSTRUCTIONS["right"]]
        emb = np.zeros((2, DIM), np.float32)
        emb[0, 0], emb[1, 0] = 1.0, -1.0
        self._info = {"name": "fake", "texts": texts, "text_emb": emb, "text_center": np.full(DIM, 0.5, np.float32)}
        self.vec = None

    def info(self):
        return self._info

    def reset(self, instruction, seed, text_vector):
        self.vec = (self._info["text_emb"][self._info["texts"].index(instruction)] if text_vector is None
                    else np.asarray(text_vector))

    def act(self, images, obs):
        return np.array([1.0 if self.vec[0] > 0 else -1.0, 0.0], np.float32), 0.001


class FakeEncoder(protocol.TextEncoder):
    """Raw vectors: 'left' in the text gives +1.5 on axis 0 (centered: +1.0), else -0.5 (centered: -1.0)."""

    def embed(self, texts):
        out = np.full((len(texts), DIM), 0.5, np.float32)
        for i, t in enumerate(texts):
            out[i, 0] = 1.5 if "left" in t else -0.5
        return out


def manager(tmp_path, slots=1, max_queue=4, steps=6, gpus=None):
    sims = [FakeSim(steps) for _ in range(slots)]
    gpus = gpus or ["0"] * slots
    s = [backend.Slot(i, FakePolicy(), sims[i], FakeEncoder(), gpus[i]) for i in range(slots)]
    static = live_log.SceneStatic(sims[0].meta, sims[0].static_arrays)
    m = backend.Metrics()
    return backend.SessionManager(s, static, m, grpc_url=None, run_dir=tmp_path, max_queue=max_queue,
                                  flush_every=2)


def wait_done(mgr, sid, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = mgr.get(sid)
        if s.status in ("done", "error", "timeout"):
            return s
        time.sleep(0.05)
    raise TimeoutError(sid)


# ---- Pure helpers ---------------------------------------------------------------------------------------------

def test_center_matches_train_arithmetic():
    v = np.array([1.0, 2.0, 3.0], np.float32)
    c = np.array([0.5, 0.5, 0.5], np.float64)
    assert protocol.center(v, None).tolist() == [1.0, 2.0, 3.0]
    out = protocol.center(v, c)
    assert out.dtype == np.float32 and out.tolist() == [0.5, 1.5, 2.5]


def test_verdict():
    o = {"dist": {"left": 0.01, "right": 0.17}, "nearest": "left", "success_radius": 0.05}
    assert protocol.verdict(o, "left") == "success"
    assert protocol.verdict(o, "right") == "wrong side"
    assert protocol.verdict(dict(o, dist={"left": 0.08, "right": 0.17}), "left") == "missed"
    assert protocol.verdict(o, None) == "no goal"


def test_eval_seeds_follow_the_lesson_plan():
    assert run_eval.eval_seeds("left", 3) == [10000, 10002, 10004]
    assert run_eval.eval_seeds("right", 2) == [10001, 10003]


def test_wilson_interval():
    assert run_eval.wilson(20, 40) == [0.352, 0.648]
    assert run_eval.wilson(0, 20)[0] == 0.0 and run_eval.wilson(20, 20)[1] == 1.0


# ---- Pre-registered wordings ----------------------------------------------------------------------------------

def test_paraphrases_file():
    p = json.loads((HERE / "paraphrases.json").read_text())
    wordings = [t.format(side=s) for t in p["templates"] for s in ("left", "right")]
    assert len(p["templates"]) == 10 and len(wordings) == 20 and len(set(wordings)) == 20
    assert all("{side}" in t for t in p["templates"])
    known = set(pins.SO101_INSTRUCTIONS.values()) | set(pins.SO101_PARAPHRASES.values())
    assert not known & set(wordings)
    assert len(p["adversarial"]) == 12 and all(a["side"] in ("left", "right") for a in p["adversarial"])
    assert p["checkpoint"] == "so101_state_centered" and p["seeds_per_wording"] == 4


# ---- Wire clients against a fake server ------------------------------------------------------------------------

def serve_once(handler):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]

    def loop():
        conn, _ = srv.accept()
        while True:
            try:
                meta, arrays = wire.recv(conn)
            except (ConnectionError, OSError):
                break
            if meta.get("op") == "bye":
                break
            wire.send(conn, *handler(meta, arrays))
        conn.close()
        srv.close()
    threading.Thread(target=loop, daemon=True).start()
    return port


def test_nemotron_backend_client_sends_the_vector():
    seen = {}

    def handler(meta, arrays):
        if meta["op"] == "hello":
            return {"name": "x", "texts": ["a"], "text_center": True}, {"text_center": np.ones(DIM, np.float32),
                                                                         "text_emb": np.zeros((1, DIM), np.float32)}
        if meta["op"] == "reset":
            seen["reset"] = (meta, {k: v.copy() for k, v in arrays.items()})
            return {}, None
        if meta["op"] == "act":
            seen["act"] = sorted(arrays)
            return {"compute_s": 0.01}, {"action": np.arange(6, dtype=np.float32)}
        return {"error": "?"}, None

    b = protocol.NemotronVLABackend(serve_once(handler), timeout=10)
    info = b.info()
    assert info["text_center"].shape == (DIM,) and info["text_emb"].shape == (1, DIM)
    b.reset("new words", 7, np.full(DIM, 2.0, np.float32))
    meta, arrays = seen["reset"]
    assert meta["seed"] == 7 and arrays["text_vec"].tolist() == [2.0] * DIM
    a, dt = b.act({"side": np.zeros((4, 4, 3), np.uint8)}, np.zeros(24, np.float32))
    assert a.tolist() == list(range(6)) and dt == 0.01 and seen["act"] == ["images_side", "obs"]
    b.close()


def test_sim_client_split():
    arrays = {k: np.zeros(3, np.float32) for k in protocol.STATE_ARRAYS}
    arrays["images_side"] = np.zeros((2, 2, 3), np.uint8)
    arrays["jpeg_side"] = np.frombuffer(b"\xff\xd8", np.uint8)
    s = protocol.SimClient.split({"step": 3, "done": True, "sim_s": 0.5}, arrays)
    assert s["step"] == 3 and s["done"] and s["jpeg"]["side"] == b"\xff\xd8" and s["images"]["side"].shape == (2, 2, 3)


# ---- Session manager, logging, metrics --------------------------------------------------------------------------

def test_session_runs_and_logs(tmp_path):
    mgr = manager(tmp_path)
    s = mgr.submit("put the cube on the left please", "left", 10000)
    s = wait_done(mgr, s.id)
    assert s.status == "done", s.error
    assert s.verdict == "success" and s.outcome["nearest"] == "left"
    assert s.text["side"] > 0 and s.embed_s is not None and len(s.action_s) == 6
    s2 = wait_done(mgr, mgr.submit("go right", "left", 10002).id)
    assert s2.verdict == "wrong side"
    rrd = tmp_path / "rrd" / f"{s.recording_id}.rrd"
    assert rrd.is_file() and rrd.stat().st_size > 1000
    lines = (tmp_path / "sessions.jsonl").read_text().splitlines()
    assert len(lines) == 2 and len(json.loads(lines[0])["action_s"]) == 6
    text = mgr.metrics.text().decode()
    for name in ("vla_live_request_seconds_bucket", "vla_live_embed_seconds_count", "vla_live_action_seconds_sum",
                 "vla_live_queue_depth", "vla_live_episodes_total{result=\"success\"}"):
        assert name in text
    mgr.stop()


def test_stored_vector_needs_a_known_instruction(tmp_path):
    mgr = manager(tmp_path)
    with pytest.raises(backend.BadRequest):
        mgr.submit("unknown words", "left", 1, vector_source="stored")
    s = wait_done(mgr, mgr.submit(pins.SO101_INSTRUCTIONS["right"], "right", 10001, vector_source="stored").id)
    assert s.verdict == "success" and s.embed_s is None
    for bad in ("", "x" * 301):
        with pytest.raises(backend.BadRequest):
            mgr.submit(bad, "left", 1)
    with pytest.raises(backend.BadRequest):
        mgr.submit("ok", "up", 1)
    mgr.stop()


def test_queue_limit(tmp_path):
    mgr = manager(tmp_path, slots=1, max_queue=2, steps=200)
    accepted, refused = 0, 0
    for i in range(6):
        try:
            mgr.submit("left", "left", i)
            accepted += 1
        except backend.QueueFull:
            refused += 1
    assert refused >= 3 and accepted <= 3
    assert 'vla_live_rejected_total{reason="queue_full"}' in mgr.metrics.text().decode()
    mgr.stop()


def test_http_api(tmp_path):
    from fastapi.testclient import TestClient
    mgr = manager(tmp_path)
    site = tmp_path / "site"
    site.mkdir()
    (site / "index.html").write_text("<!doctype html><title>x</title>")
    app = backend.create_app(mgr, site=site, episodes=None, grpc_port=9876, config={"slots": 1})
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200 and "wasm-unsafe-eval" in r.headers["content-security-policy"]
    assert "http://127.0.0.1:9876" in r.headers["content-security-policy"]
    r = c.post("/api/episodes", json={"instruction": "lift it to the left", "goal": "left"})
    assert r.status_code == 202 and r.json()["seed"] == pins.SO101_EVAL_SEED
    sid = r.json()["id"]
    wait_done(mgr, sid)
    s = c.get(f"/api/episodes/{sid}").json()
    assert s["status"] == "done" and "action_s" not in s and s["action_ms"]["n"] == 6
    assert c.get(f"/api/episodes/{sid}", params={"raw": True}).json()["action_s"]
    body, pieces, k = c.get(f"/api/episodes/{sid}/rrd").content, 0, 0   # length-prefixed .rrd pieces
    while k < len(body):
        n = int.from_bytes(body[k:k + 4], "little")
        assert body[k + 4:k + 8] == b"RRF2"
        k, pieces = k + 4 + n, pieces + 1
    assert k == len(body) and pieces >= 1
    assert c.post("/api/episodes", json={"instruction": "x", "goal": "up"}).status_code == 422
    assert c.get("/api/episodes/nope").status_code == 404
    m = c.get("/metrics")
    assert m.status_code == 200 and "vla_live_episode_seconds" in m.text
    mgr.stop()


# ---- Page --------------------------------------------------------------------------------------------------------

def test_page_uses_text_nodes_for_user_data():
    html = (HERE / "site" / "index.html").read_text()
    assert '"./viewer/re_viewer": "./viewer/re_viewer.js"' in html
    assert "innerHTML" not in html
    assert "rerun+http://${location.hostname}:${config.grpc_port}/proxy" in html


def test_build_live_site(tmp_path):
    import os

    from integrations.rerun_web.live import build_live_site
    cache = pathlib.Path(os.environ.get("IMV_DATA", pathlib.Path.home() / "imv_data")) / "rerun_web" / "npm"
    if not (cache / "web-viewer-0.37.1").is_dir():
        pytest.skip("no npm cache of the viewer")
    out = build_live_site.build(tmp_path / "site", cache)
    assert (out / "index.html").is_file() and (out / "viewer" / "re_viewer_bg.wasm").stat().st_size > 1_000_000


def test_live_blueprint_follows():
    bp = live_log.live_blueprint(["side", "wrist_cam"])
    assert bp.time_panel is not None


def test_rrd_reframer_cuts_whole_messages(tmp_path):
    import struct
    mgr = manager(tmp_path)
    s = wait_done(mgr, mgr.submit("left", "left", 10000).id)
    data = (tmp_path / "rrd" / f"{s.recording_id}.rrd").read_bytes()
    mgr.stop()
    assert data[:4] == b"RRF2"
    framer = live_log.RrdReframer()
    pieces, rng = [], np.random.default_rng(0)
    pos = 0
    while pos < len(data):                       # the file arrives in pieces of random size
        n = int(rng.integers(1, 5000))
        piece = framer.feed(data[pos:pos + n])
        pos += n
        if piece:
            pieces.append(piece)
    assert framer.ended and len(pieces) > 1
    body = b""
    for p in pieces:
        assert p[:12] == data[:12]               # every piece is a complete stream on its own
        k, n, rest = 0, 0, p[12:]
        while k < len(rest):
            kind, n = struct.unpack_from("<QQ", rest, k)
            assert kind in (1, 2, 3)
            k += 16 + n
        assert k == len(rest)
        body += rest
    assert data[12:12 + len(body)] == body       # nothing lost, nothing reordered, up to the End message
    assert struct.unpack_from("<Q", data, 12 + len(body))[0] == 0


# ---- Embedding analysis ------------------------------------------------------------------------------------------

def test_side_analysis_units(tmp_path):
    """Stored training vectors sit at +1 and -1 on the axis; a common offset only adds to the orthogonal part."""
    from safetensors.numpy import save_file

    from integrations.rerun_web.live import parity_embed
    rng = np.random.default_rng(0)
    texts = list(parity_embed.PAIR) + ["new wording"]
    raw = rng.normal(size=(3, DIM)) * 3 + 100.0
    center = raw[:2].mean(0)
    ckpt = tmp_path / "so101_state_centered"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(json.dumps({"texts": texts}))
    save_file({"text_emb": (raw - center).astype(np.float32), "text_center": center.astype(np.float32),
               "model.text_proj.0.weight": rng.normal(size=(4, DIM)).astype(np.float32),
               "model.text_proj.0.bias": np.zeros(4, np.float32),
               "model.text_proj.1.weight": np.ones(4, np.float32), "model.text_proj.1.bias": np.zeros(4, np.float32)},
              str(ckpt / "model.safetensors"))
    shift = np.zeros(DIM)
    shift[0] = 0.5
    hf = {"vectors": raw.astype(np.float32)}
    vl = {"single": (raw + shift).astype(np.float32), "batch": raw.astype(np.float32)}
    out = parity_embed.side_analysis(tmp_path, texts, hf, vl)
    stored = {r["text"]: r for r in out["sources"]["stored"]}
    assert stored[texts[0]]["side"] == pytest.approx(1.0) and stored[texts[1]]["side"] == pytest.approx(-1.0)
    assert stored[texts[0]]["orthogonal"] == pytest.approx(0.0, abs=1e-6)
    assert all(r["text_proj_cosine"] == pytest.approx(1.0) for r in out["sources"]["transformers"])
    single = {r["text"]: r for r in out["sources"]["vllm_single"]}
    # Both training vectors get the same offset: the difference between them (the side) stays.
    assert single[texts[0]]["side"] - single[texts[1]]["side"] == pytest.approx(2.0, abs=1e-5)


@pytest.mark.parametrize("ngpu,per_gpu,on_vllm,expect", [
    (2, 4, 0, ["1", "1", "1", "1"]),                      # the first run: GPU 0 holds only vLLM
    (2, 3, 2, ["0", "1", "0", "1", "1"]),                 # shared GPU 0: the slots alternate over the GPUs
    (1, 2, 0, ["0", "0"]),                                # one GPU: all on GPU 0
    (4, 1, 1, ["0", "1", "2", "3"]),
])
def test_slot_layout(ngpu, per_gpu, on_vllm, expect):
    """The slot list of live_job.sh: run its bash lines for a given GPU count."""
    import subprocess
    script = (HERE / "live_job.sh").read_text().splitlines()
    a = next(i for i, x in enumerate(script) if x.startswith("declare -A NSLOT"))
    b = next(i for i, x in enumerate(script) if x.startswith("else NSLOT[0]"))
    c = next(i for i, x in enumerate(script) if x.startswith("SLOTS=()"))
    d = next(i for i, x in enumerate(script) if "simulator workers start" in x)
    code = "\n".join(["fail() { echo FAIL; exit 1; }", "step() { :; }"] + script[a:b + 1] + script[c:d + 1]
                     + ['echo "${SLOTS[*]}"; echo "$VLLM_GPU_UTIL"'])
    env = {"PATH": "/usr/bin:/bin", "NGPU": str(ngpu), "SLOTS_PER_GPU": str(per_gpu),
           "SLOTS_ON_VLLM_GPU": str(on_vllm)}
    out = subprocess.run(["bash", "-c", code], env=env, capture_output=True, text=True, check=True).stdout.split("\n")
    assert out[0].split() == expect
    assert float(out[1]) == (0.5 if ngpu > 1 and on_vllm > 0 else 0.6 if ngpu > 1 else 0.35)


def test_slots_spread_over_gpus(tmp_path):
    """Two sessions at once run on two GPUs, also when the slot list puts both GPU 0 slots first."""
    mgr = manager(tmp_path, slots=4, max_queue=8, steps=40, gpus=["0", "0", "1", "1"])
    for _ in range(3):                                   # three waves: the rule must hold after slots were used
        sids = [mgr.submit(pins.SO101_INSTRUCTIONS["left"], "left", 10000 + i).id for i in range(2)]
        done = [wait_done(mgr, sid) for sid in sids]
        assert all(s.status == "done" for s in done)
        assert sorted(str(s.gpu) for s in done) == ["0", "1"]
    assert mgr._next_slot().index == 0 and not mgr.busy and sum(mgr.gpu_active.values()) == 0
    mgr.stop()


def test_embed_one_at_a_time(tmp_path):
    """By default the encoder gets one instruction at a time; --embed-batching turns the line off."""
    mgr = manager(tmp_path, slots=2, steps=4)
    assert hasattr(mgr.embed_lock, "acquire")
    sids = [mgr.submit("move it to the left", "left", 10000 + i).id for i in range(2)]
    done = [wait_done(mgr, sid) for sid in sids]
    assert all(s.status == "done" and s.embed_wait_s is not None and s.embed_s is not None for s in done)
    mgr.stop()
    import contextlib
    s = [backend.Slot(0, FakePolicy(), FakeSim(4), FakeEncoder(), "0")]
    free = backend.SessionManager(s, mgr.static, backend.Metrics(), grpc_url=None, run_dir=None, embed_batching=True)
    assert isinstance(free.embed_lock, contextlib.nullcontext)
    free.stop()
