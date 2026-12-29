"""The trained Nemotron-VLA as a closed-loop policy (ours).

At each control step: RADIO encodes the camera frames (online), the instruction vector comes from the table in
the checkpoint (Nemotron ran once, in features.py), and the DDPM head samples one action with T = 20 reverse
steps (upstream models.py, NemotronVLA.act). The noise of the sampler comes from the global CUDA generator,
which reset() seeds, so an episode repeats exactly on the same GPU.
"""

from __future__ import annotations

import numpy as np
import torch

from . import data, encoders, hub, upstream


class VLAPolicy:
    def __init__(self, checkpoint: str, device: str = "cuda"):
        ck = hub.load(checkpoint)   # a train.py .pt file, or a Hub folder (model.safetensors + config.json)
        if ck["upstream_models_sha256"] != upstream.models().SOURCE_SHA256:
            raise SystemExit("[policy] the checkpoint was trained with another upstream models.py")
        cfg = ck["config"]
        m = upstream.models()
        self.model = m.NemotronVLA(radio_dim=cfg["radio_dim"], nemotron_dim=cfg["nemotron_dim"],
                                   state_dim=cfg["state_dim"], action_dim=cfg["action_dim"], d_model=cfg["d_model"],
                                   n_heads=cfg["n_heads"], diffusion_T=cfg["diffusion_T"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(device).eval()
        self.device = device
        self.name = ck["name"]
        self.cameras = ck["cameras"]
        self.slices = [tuple(s) for s in ck["state_slices"]]
        self.norm = ck["norm"]
        self.texts = {t: i for i, t in enumerate(ck["texts"])}
        self.text_emb = torch.from_numpy(np.asarray(ck["text_emb"], np.float32)).to(device)
        self.text_centered = ck.get("text_center") is not None   # train.py --text-center stored shifted vectors
        self.radio, _ = encoders.load_radio(device)
        self.txt = None

    def info(self) -> dict:
        return {"name": self.name, "cameras": self.cameras, "state_slices": self.slices,
                "texts": list(self.texts), "normalize": self.norm["action"] is not None,
                "text_center": self.text_centered}

    def reset(self, instruction: str, seed: int) -> None:
        if instruction not in self.texts:
            raise KeyError(f"instruction {instruction!r} has no Nemotron vector in the checkpoint; "
                           f"known: {list(self.texts)}")
        self.txt = self.text_emb[self.texts[instruction]].unsqueeze(0)
        torch.manual_seed(seed)

    @torch.no_grad()
    def act(self, images: dict[str, np.ndarray], obs: np.ndarray) -> np.ndarray:
        """images: camera -> uint8 (224, 224, 3); obs: the full observation (1-D). Returns the action (1-D)."""
        feats = [torch.from_numpy(encoders.radio_features(self.radio, images[c][None], self.device))
                 for c in self.cameras]
        vis = torch.cat(feats, dim=1).to(self.device)
        o = np.asarray(obs, np.float32)[None]
        state = o if not self.slices else np.concatenate([o[:, a:b] for a, b in self.slices], axis=1)
        state = torch.from_numpy(data.normalize(state, self.norm["state"])).to(self.device)
        a = self.model.act(vis, self.txt, state).float().cpu().numpy()
        return data.denormalize(a, self.norm["action"])[0]
