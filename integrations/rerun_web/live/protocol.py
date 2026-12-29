"""Interfaces of the live VLA test (ours): text encoder, policy backend, simulator, and their clients.

The backend (backend.py) runs one episode with three parts that live in three processes and three Python
environments:

  TextEncoder     instruction -> text vector          VLLMEncoder: HTTP to `vllm serve` (/v1/embeddings)
  PolicyBackend   (images, state) -> action            NemotronVLABackend: wire.py to policy_server.py (GPU)
  SimClient       action -> next state, outcome        wire.py to sim_worker.py (CPU MuJoCo, EGL cameras)

PolicyBackend is the plug point for another VLA. A model that reads the words itself (for example a SageVLA
server) sets `text_input = "text"`; then the backend skips the encoder and passes only the instruction.
This module needs only the standard library, NumPy and httpx (for VLLMEncoder).
"""

from __future__ import annotations

import abc
import base64
import pathlib
import time

import numpy as np

from vla.nemotron_vla import wire


def connect(port: int, timeout: float) -> wire.Client:
    """A wire.py client with TCP_NODELAY: each request is one small write, and Nagle's rule must not delay it."""
    import socket
    client = wire.Client(port, timeout=timeout)
    client.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return client


def wait_for_port(port_file: pathlib.Path, timeout: float) -> int:
    """The port that a server wrote into its port file (wire servers bind 127.0.0.1:0)."""
    deadline = time.time() + timeout
    while not port_file.is_file():
        if time.time() > deadline:
            raise TimeoutError(f"{port_file} did not appear in {timeout} s")
        time.sleep(0.5)
    return int(port_file.read_text().strip())


def center(vector: np.ndarray, text_center: np.ndarray | None) -> np.ndarray:
    """The text vector as the checkpoint expects it: minus the training mean if the checkpoint was centered.

    train.py (center_texts) subtracts a float64 mean from float32 vectors and stores float32 results; the same
    arithmetic here keeps a live vector on the scale of the stored ones.
    """
    v = np.asarray(vector, np.float32)
    if text_center is None:
        return v
    return (v.astype(np.float64) - np.asarray(text_center, np.float64)).astype(np.float32)


# ---- Text encoders ------------------------------------------------------------------------------------------

class TextEncoder(abc.ABC):
    name: str = "encoder"

    @abc.abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """(len(texts), D) float32."""


class VLLMEncoder(TextEncoder):
    """Mean-pooled Nemotron vectors from `vllm serve --runner pooling --convert embed` (serve_embed.sh).

    The server sends float32 vectors as base64 (encoding_format, embed_dtype, endianness: vLLM 0.35.0
    vllm/entrypoints/pooling/base/protocol.py, EncodingRequestMixin). use_activation=False keeps the raw mean:
    for `embed` the activation is an L2 normalization (docs/models/pooling_models/README.md, lines 304 and 310).
    """

    def __init__(self, base_url: str, model: str, timeout: float = 30.0):
        import httpx
        self.name = f"vllm:{model}"
        self.model = model
        self.client = httpx.Client(base_url=base_url, timeout=timeout)

    def embed(self, texts: list[str]) -> np.ndarray:
        r = self.client.post("/v1/embeddings", json={
            "model": self.model, "input": list(texts), "encoding_format": "base64", "embed_dtype": "float32",
            "endianness": "little", "use_activation": False})
        r.raise_for_status()
        data = sorted(r.json()["data"], key=lambda d: d["index"])
        return np.stack([np.frombuffer(base64.b64decode(d["embedding"]), "<f4") for d in data]).astype(np.float32)

    def tokenize(self, text: str) -> list[int]:
        r = self.client.post("/tokenize", json={"model": self.model, "prompt": text})
        r.raise_for_status()
        return list(r.json()["tokens"])

    def close(self) -> None:
        self.client.close()


# ---- Policy backends ----------------------------------------------------------------------------------------

class PolicyBackend(abc.ABC):
    """One policy session slot: reset() once per episode, then act() once per control step."""

    name: str = "policy"
    text_input: str = "vector"           # "vector": needs a TextEncoder vector; "text": reads the words itself

    @abc.abstractmethod
    def info(self) -> dict:
        """Name, cameras, known instructions ("texts"); for vector backends also `text_center` (array or None)
        and `text_emb` (the stored vectors of "texts", as the model receives them)."""

    @abc.abstractmethod
    def reset(self, instruction: str, seed: int, text_vector: np.ndarray | None) -> None:
        """Start an episode. text_vector None: use the instruction (a stored vector, or a text model)."""

    @abc.abstractmethod
    def act(self, images: dict[str, np.ndarray], obs: np.ndarray) -> tuple[np.ndarray, float]:
        """(action, seconds of compute on the server) for one control step."""

    def close(self) -> None:
        pass


class NemotronVLABackend(PolicyBackend):
    """policy_server.py over wire.py: a Nemotron-VLA checkpoint on one GPU, one session at a time."""

    text_input = "vector"

    def __init__(self, port: int, timeout: float = 120.0):
        self.port, self.timeout = port, timeout
        self.client = connect(port, timeout)
        meta, arrays = self.client.call({"op": "hello"})
        self._info = dict(meta, text_center=arrays.get("text_center"), text_emb=arrays.get("text_emb"))
        self.name = meta["name"]

    def info(self) -> dict:
        return self._info

    def reset(self, instruction: str, seed: int, text_vector: np.ndarray | None) -> None:
        arrays = None if text_vector is None else {"text_vec": np.asarray(text_vector, np.float32)}
        self.client.call({"op": "reset", "instruction": instruction, "seed": int(seed)}, arrays)

    def act(self, images: dict[str, np.ndarray], obs: np.ndarray) -> tuple[np.ndarray, float]:
        meta, arrays = self.client.call({"op": "act"}, {"obs": np.asarray(obs, np.float32),
                                                        **{f"images_{k}": v for k, v in images.items()}})
        return arrays["action"], float(meta.get("compute_s", 0.0))

    def reconnect(self) -> None:
        try:
            self.client.sock.close()
        except OSError:
            pass
        self.client = connect(self.port, self.timeout)

    def close(self) -> None:
        self.client.close()


# ---- Simulator ----------------------------------------------------------------------------------------------

STATE_ARRAYS = ("obs", "body_pos", "body_quat_wxyz", "cam_pos", "cam_mat", "qpos", "cube")


class SimClient:
    """sim_worker.py over wire.py: one SO101PickCube scene in CPU MuJoCo with offscreen cameras."""

    def __init__(self, port: int, timeout: float = 120.0):
        self.port, self.timeout = port, timeout
        self.client = connect(port, timeout)
        self.meta, self.static_arrays = self.client.call({"op": "hello"})
        self.cameras = [c["name"] for c in self.meta["geometry"]["cameras"]]

    @staticmethod
    def split(meta: dict, arrays: dict[str, np.ndarray]) -> dict:
        """One state message -> {"step", "done", "obs", ..., "images": {cam: uint8}, "jpeg": {cam: bytes}}."""
        state = {"step": int(meta["step"]), "done": bool(meta.get("done", False)),
                 "sim_s": float(meta.get("sim_s", 0.0))}
        state.update({k: arrays[k] for k in STATE_ARRAYS})
        state["images"] = {k[len("images_"):]: v for k, v in arrays.items() if k.startswith("images_")}
        state["jpeg"] = {k[len("jpeg_"):]: v.tobytes() for k, v in arrays.items() if k.startswith("jpeg_")}
        return state

    def reset(self, goal: str, seed: int) -> dict:
        return self.split(*self.client.call({"op": "reset", "goal": goal, "seed": int(seed)}))

    def step(self, action: np.ndarray) -> dict:
        return self.split(*self.client.call({"op": "step"}, {"action": np.asarray(action, np.float32)}))

    def outcome(self) -> dict:
        meta, _ = self.client.call({"op": "outcome"})
        return meta

    def reconnect(self) -> None:
        try:
            self.client.sock.close()
        except OSError:
            pass
        self.client = connect(self.port, self.timeout)

    def close(self) -> None:
        self.client.close()


def verdict(outcome: dict, intended: str | None) -> str:
    """success / wrong side / missed for the intended goal; 'no goal' when the visitor named none."""
    if intended is None:
        return "no goal"
    if outcome["dist"][intended] < outcome["success_radius"]:
        return "success"
    return "wrong side" if outcome["nearest"] != intended else "missed"
