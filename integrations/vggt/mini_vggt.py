"""VGGT written again as plain functions, to read the method line by line (own code, Apache-2.0).

The file holds the whole path from pictures to cameras, depth and points: DINOv2 patch tokens, 24 rounds of frame and
global attention, the camera head with its four refinement steps, and the DPT head. The track head is left out.
It has no parameters of its own: every function takes `W`, the dictionary of the released weights (facebook/VGGT-1B),
and picks tensors by name. tests/test_mini_vggt.py checks each output against the upstream model.

Shapes: S pictures, P tokens for each picture (1 camera + 4 register + patches), C = 1024 channels.

Switches for experiments:
    mix       "global": the published model. "frame": the global blocks see one picture only, so no picture knows another
    watch     a function (layer, q, k) that receives queries and keys of each global block
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as TF

PATCH, CHANNELS, HEADS, ROUNDS = 14, 1024, 16, 24
SPECIAL = 5                       # 1 camera token + 4 register tokens in front of the patch tokens
DPT_LAYERS = (4, 11, 17, 23)      # rounds whose tokens the dense heads read


# ------------------------------------------------------------------------------------------------ transformer parts
def linear(x, W, name):
    return TF.linear(x, W[name + ".weight"], W.get(name + ".bias"))


def norm(x, W, name, eps=1e-5):
    return TF.layer_norm(x, x.shape[-1:], W[name + ".weight"], W[name + ".bias"], eps)


def rope(x, pos, base=100.0):
    """Rotary position code in 2D. Half of the channels turn with the row of the token, half with the column.

    Channel pair k turns by the angle position * base^(-2k / d). A dot product of two turned vectors depends on the
    difference of their positions only. Position 0 is kept for the camera and register tokens: they do not turn."""
    def turn(part, p):
        d = part.shape[-1]
        angle = p[..., None] * base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
        cos, sin = (f(angle).repeat(1, 1, 2)[:, None].to(x.dtype) for f in (torch.cos, torch.sin))
        a, b = part.chunk(2, -1)
        return part * cos + torch.cat([-b, a], -1) * sin
    rows, cols = x.chunk(2, -1)
    return torch.cat([turn(rows, pos[..., 0]), turn(cols, pos[..., 1])], -1)


def block(x, W, name, pos=None, eps=1e-5, qk_norm=False, watch=None):
    """One transformer block: x + attention(x), then x + MLP(x), each with a learned scale (LayerScale)."""
    B, N, C = x.shape
    qkv = linear(norm(x, W, name + ".norm1", eps), W, name + ".attn.qkv")
    q, k, v = qkv.reshape(B, N, 3, HEADS, C // HEADS).permute(2, 0, 3, 1, 4)
    if qk_norm:
        q, k = norm(q, W, name + ".attn.q_norm"), norm(k, W, name + ".attn.k_norm")
    if pos is not None:
        q, k = rope(q, pos), rope(k, pos)
    if watch is not None:
        watch(q, k)
    y = TF.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
    x = x + W[name + ".ls1.gamma"] * linear(y, W, name + ".attn.proj")
    y = linear(TF.gelu(linear(norm(x, W, name + ".norm2", eps), W, name + ".mlp.fc1")), W, name + ".mlp.fc2")
    return x + W[name + ".ls2.gamma"] * y


# ------------------------------------------------------------------------------------------------------- backbone
def dino_tokens(images, W, name="aggregator.patch_embed"):
    """DINOv2 ViT-L/14: (S, 3, H, W) with values 0 to 1 -> (S, H/14 * W/14, C). Each picture alone."""
    mean, std = (torch.tensor(c, device=images.device)[None, :, None, None] for c in ((.485, .456, .406), (.229, .224, .225)))
    x = TF.conv2d((images - mean) / std, W[name + ".patch_embed.proj.weight"], W[name + ".patch_embed.proj.bias"], stride=PATCH)
    grid = x.shape[-2:]
    x = x.flatten(2).transpose(1, 2)
    code = W[name + ".pos_embed"].float()             # learned for a 37 x 37 grid, resized to the grid of this picture
    side = math.isqrt(code.shape[1] - 1)
    first, patches = code[:, :1], code[:, 1:].reshape(1, side, side, CHANNELS).permute(0, 3, 1, 2)
    if tuple(grid) != (side, side):
        patches = TF.interpolate(patches, size=tuple(grid), mode="bicubic", antialias=True)
    patches = patches.flatten(2).transpose(1, 2)
    S = len(x)
    x = torch.cat([(W[name + ".cls_token"] + first).expand(S, -1, -1), W[name + ".register_tokens"].expand(S, -1, -1),
                   x + patches.to(x.dtype)], 1)
    for i in range(24):
        x = block(x, W, f"{name}.blocks.{i}", eps=1e-6)
    return norm(x, W, name + ".norm", 1e-6)[:, SPECIAL:]


def backbone(images, W, mix="global", watch=None):
    """Alternating attention: (S, 3, H, W) -> {round: (S, P, 2C)} for the rounds of DPT_LAYERS.

    Picture 0 gets its own camera and register tokens. That is the only thing that makes it the reference picture."""
    S, _, H, Wd = images.shape
    x = dino_tokens(images, W)
    which = torch.tensor([0] + [1] * (S - 1), device=x.device)
    x = torch.cat([W["aggregator.camera_token"][0, which], W["aggregator.register_token"][0, which], x], 1)
    P = x.shape[1]
    grid = torch.cartesian_prod(torch.arange(H // PATCH), torch.arange(Wd // PATCH)) + 1
    pos = torch.cat([torch.zeros(SPECIAL, 2, dtype=grid.dtype), grid]).to(x.device).expand(S, -1, -1)
    kept = {}
    for r in range(ROUNDS):
        x = frame = block(x, W, f"aggregator.frame_blocks.{r}", pos, qk_norm=True)          # (S, P, C)
        see = (lambda q, k, r=r: watch(r, q, k)) if watch else None
        if mix == "global":                                                                # one sequence of S * P tokens
            x = block(x.reshape(1, S * P, CHANNELS), W, f"aggregator.global_blocks.{r}", pos.reshape(1, S * P, 2),
                      qk_norm=True, watch=see).reshape(S, P, CHANNELS)
        else:                                                                              # the same weights, no exchange
            x = block(x, W, f"aggregator.global_blocks.{r}", pos, qk_norm=True, watch=see)
        if r in DPT_LAYERS:
            kept[r] = torch.cat([frame, x], -1)
    return kept


# ---------------------------------------------------------------------------------------------------------- heads
def camera_head(tokens, W, steps=4, name="camera_head"):
    """Camera tokens (S, 2C) -> list of (S, 9): translation 3, quaternion 4 (x, y, z, w), field of view 2.

    Each step reads the last estimate, bends the tokens with it (AdaLN: scale, shift and gate from the estimate),
    lets the S cameras talk to each other in four blocks, and adds a correction to the estimate."""
    x = norm(tokens, W, name + ".token_norm")[None]
    raw, out = None, []
    for _ in range(steps):
        last = W[name + ".empty_pose_tokens"].expand(1, x.shape[1], -1) if raw is None else raw
        shift, scale, gate = linear(TF.silu(linear(last, W, name + ".embed_pose")), W, name + ".poseLN_modulation.1").chunk(3, -1)
        y = x + gate * (TF.layer_norm(x, x.shape[-1:], eps=1e-6) * (1 + scale) + shift)
        for i in range(4):
            y = block(y, W, f"{name}.trunk.{i}")
        y = linear(TF.gelu(linear(norm(y, W, name + ".trunk_norm"), W, name + ".pose_branch.fc1")), W, name + ".pose_branch.fc2")
        raw = y if raw is None else raw + y
        out.append(torch.cat([raw[..., :7], TF.relu(raw[..., 7:])], -1)[0])
    return out


def _wave_code(x, aspect):
    """Fixed sine and cosine code of the pixel position, added with weight 0.1."""
    h, w = x.shape[-2:]
    diag = math.hypot(aspect, 1.0)
    us = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype) * aspect / diag * (w - 1) / w
    vs = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype) / diag * (h - 1) / h
    d = x.shape[1] // 4
    omega = 100.0 ** (-torch.arange(d, device=x.device, dtype=torch.float64) / d)
    def waves(p):
        a = p.double()[:, None] * omega
        return torch.cat([a.sin(), a.cos()], 1).to(x.dtype)
    eu, ev = waves(us)[None].expand(h, -1, -1), waves(vs)[:, None].expand(-1, w, -1)
    return x + 0.1 * torch.cat([eu, ev], -1).permute(2, 0, 1)[None]


def dense_head(kept, size, W, name):
    """DPT head: tokens of four rounds -> feature maps of four sizes -> fused from coarse to fine -> (S, H, W, channels)."""
    H, Wd = size
    maps = []
    for i, r in enumerate(DPT_LAYERS):
        x = norm(kept[r][:, SPECIAL:], W, name + ".norm").transpose(1, 2).unflatten(2, (H // PATCH, Wd // PATCH))
        x = _wave_code(TF.conv2d(x, W[f"{name}.projects.{i}.weight"], W[f"{name}.projects.{i}.bias"]), Wd / H)
        if i < 2:                                                                     # 4 times and 2 times finer
            x = TF.conv_transpose2d(x, W[f"{name}.resize_layers.{i}.weight"], W[f"{name}.resize_layers.{i}.bias"], stride=4 >> i)
        elif i == 3:                                                                  # 2 times coarser
            x = TF.conv2d(x, W[f"{name}.resize_layers.3.weight"], W[f"{name}.resize_layers.3.bias"], stride=2, padding=1)
        maps.append(TF.conv2d(x, W[f"{name}.scratch.layer{i + 1}_rn.weight"], padding=1))

    def conv(x, n, pad=1):
        return TF.conv2d(x, W[f"{name}.scratch.{n}.weight"], W[f"{name}.scratch.{n}.bias"], padding=pad)

    def residual(x, n):
        # Upstream uses ReLU(inplace=True), which overwrites x before the skip adds it. The released weights were
        # trained this way, so the skip carries relu(x) and not x as in the DPT paper.
        x = TF.relu(x)
        return x + conv(TF.relu(conv(x, n + ".conv1")), n + ".conv2")

    y = None
    for i in (3, 2, 1, 0):
        net = f"refinenet{i + 1}"
        y = maps[i] if y is None else y + residual(maps[i], net + ".resConfUnit1")
        to = maps[i - 1].shape[-2:] if i else tuple(2 * s for s in y.shape[-2:])
        y = TF.interpolate(residual(y, net + ".resConfUnit2"), size=to, mode="bilinear", align_corners=True)
        y = conv(y, net + ".out_conv", 0)
    y = TF.interpolate(conv(y, "output_conv1"), size=(H, Wd), mode="bilinear", align_corners=True)
    return conv(TF.relu(conv(_wave_code(y, Wd / H), "output_conv2.0")), "output_conv2.2", 0).permute(0, 2, 3, 1)


# --------------------------------------------------------------------------------------------------- the whole model
def forward(images, W, mix="global", watch=None, points=False, chunk=8):
    """images (S, 3, H, W) in 0 to 1 -> pose_steps, depth, depth_conf (and points, points_conf)."""
    kept = backbone(images, W, mix, watch)
    size = images.shape[-2:]
    out = {"pose_steps": camera_head(kept[23][:, 0].float(), W), "kept": kept}
    def head(name):
        S = len(images)
        return torch.cat([dense_head({r: t[i:i + chunk].float() for r, t in kept.items()}, size, W, name)
                          for i in range(0, S, chunk)])
    d = head("depth_head")
    out["depth"], out["depth_conf"] = d[..., 0].exp(), 1 + d[..., 1].exp()
    if points:
        p = head("point_head")
        out["points"], out["points_conf"] = p[..., :3].sign() * torch.expm1(p[..., :3].abs()), 1 + p[..., 3].exp()
    return out


def camera_from_pose(pose, size):
    """Nine numbers -> camera_from_world (S, 4, 4) and K (S, 3, 3) for the network picture (edges at 0 and W)."""
    H, Wd = size
    t, (x, y, z, w) = pose[:, :3], (pose[:, 3:7] / pose[:, 3:7].norm(dim=1, keepdim=True)).T
    R = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    T = torch.eye(4, dtype=pose.dtype, device=pose.device).repeat(len(pose), 1, 1)
    T[:, :3, :3], T[:, :3, 3] = R, t
    K = torch.zeros(len(pose), 3, 3, dtype=pose.dtype, device=pose.device)
    K[:, 1, 1], K[:, 0, 0] = H / 2 / torch.tan(pose[:, 7] / 2), Wd / 2 / torch.tan(pose[:, 8] / 2)
    K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = Wd / 2, H / 2, 1.0
    return T, K


def load_weights(path, device="cuda", dtype=None):
    """The released tensors by name. dtype casts the backbone only: the heads stay in float32, as upstream runs them."""
    from safetensors.torch import load_file
    W = load_file(str(path), device=str(device))
    if dtype is not None:
        W = {k: v.to(dtype) if k.startswith("aggregator.") else v for k, v in W.items()}
    return W
