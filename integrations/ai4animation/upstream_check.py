"""Runs the upstream framework without a display and records what it does.

This script imports third_party/ai4animationpy (CC BY-NC 4.0). It copies nothing from it. Run it with an
environment that has the upstream requirements (README.md, section 9, gives the commands):

    PYTHONPATH=third_party/ai4animationpy:. PYTHON -m integrations.ai4animation.upstream_check

It writes results/upstream_check.json. Each part runs on its own: an error in one part is recorded and
the next part still runs.

Parts:
  motions      the motion files of the release: skeletons, frame rates, lengths
  networks     the released network files: classes, sizes, one forward pass
  toy          the upstream codebook matching model and the upstream plain network on our two-branch task
  pae          the upstream periodic autoencoder on our gait windows
  controller   the upstream quadruped controller, driven by a fixed stick input, with stand-ins for the
               window, the camera and the gamepad
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
UPSTREAM = REPO / "third_party" / "ai4animationpy"


def part_motions():
    out = {}
    for folder in sorted((UPSTREAM / "Demos" / "_ASSETS_").iterdir()):
        files = sorted((folder / "Motions").glob("*.npz")) if (folder / "Motions").is_dir() else []
        rows, seconds = [], 0.0
        for f in files:
            with np.load(f, allow_pickle=True) as d:
                frames, joints = d["positions"].shape[:2]
                fps = float(d["framerate"])
                rows.append({"file": f.name, "frames": int(frames), "joints": int(joints), "framerate": fps,
                             "seconds": frames / fps, "keys": sorted(d.files)})
                seconds += frames / fps
        if rows:
            out[folder.name] = {"files": len(rows), "seconds": seconds, "joints": rows[0]["joints"],
                                "framerate": rows[0]["framerate"], "keys": rows[0]["keys"],
                                "megabytes": sum(f.stat().st_size for f in files) / 1e6}
    return out


def part_networks():
    import torch

    out = {}
    for rel in ("Locomotion/Quadruped/Network.pt", "Locomotion/Quadruped/Postprocessor.pt",
                "Locomotion/Biped/Network.pt", "Locomotion/Biped/PostProcessor.pt",
                "Authoring/Models/Network.pt", "Authoring/Models/PostProcessor.pt"):
        path = UPSTREAM / "Demos" / rel
        model = torch.load(path, weights_only=False, map_location="cpu")
        model.eval()
        row = {"megabytes": path.stat().st_size / 1e6, "class": f"{type(model).__module__}.{type(model).__name__}",
               "parameters": int(sum(p.numel() for p in model.parameters())), "input_dim": int(model.input_dim()),
               "parts": {name: type(child).__name__ for name, child in model.named_children()}}
        sampler, prior = getattr(model, "Sampler", None), getattr(model, "Prior", None)
        book = getattr(sampler if sampler is not None else model, "Codebook", None)
        if book is not None:
            row["codebook_channels"], row["codebook_classes"] = int(book.Channels), int(book.Classes)
        if sampler is not None:
            row["sampler_parts"] = {name: type(child).__name__ for name, child in sampler.named_children()}
            row["prior_parts"] = {name: type(child).__name__ for name, child in prior.named_children()}
        widths = sorted({int(p.shape[0]) for name, p in model.named_parameters() if p.dim() == 2 and "Statistics" not in name})
        row["layer_widths"] = widths
        x = torch.zeros(1, row["input_dim"])
        with torch.no_grad():
            y = model(x)
            start = time.perf_counter()
            for _ in range(20):
                model(x)
            row["forward_ms_cpu"] = (time.perf_counter() - start) / 20 * 1e3
            if sampler is not None:
                torch.manual_seed(0)
                drawn = torch.stack([model(x, iterations=1, sample=True) for _ in range(8)])
                row["sampled_outputs_differ"] = bool(drawn.std(0).max() > 1e-6)
        row["output_shape"] = list(y.shape)
        row["output_values"] = int(y.numel())
        row["output_finite"] = bool(torch.isfinite(y).all())
        out[rel] = row
    return out


def part_toy(steps=3000):
    import torch
    from ai4animation import CodebookMatching, MultiLayerPerceptron

    from .experiments import two_branch_data, branch_error

    torch.manual_seed(0)
    torch.set_num_threads(2)
    x, y = two_branch_data(4096, seed=0)
    xt, yt = torch.tensor(x), torch.tensor(y)
    xv, yv = two_branch_data(512, seed=1)
    out = {"steps": steps}
    gen = torch.Generator().manual_seed(0)
    models = [("MultiLayerPerceptron.Model", lambda: MultiLayerPerceptron.Model(input_dim=1, output_dim=y.shape[1], hidden_dim=128, dropout=0.0))]
    for channels, classes in ((8, 8), (1, 64), (32, 2)):
        models.append((f"CodebookMatching.DenseModel, {channels} x {classes}", lambda c=channels, k=classes: CodebookMatching.DenseModel(
            input_dim=1, output_dim=y.shape[1], encoder_dim=128, decoder_dim=128, estimator_dim=128,
            codebook_channels=c, codebook_classes=k, dropout=0.0)))
    for name, make in models:
        torch.manual_seed(0)
        model = make()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        model.train()
        for step in range(steps):
            rows = torch.randint(0, len(xt), (64,), generator=gen)
            _, loss = model.learn(xt[rows], yt[rows], step == 0)
            opt.zero_grad()
            sum(loss.values()).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(xv), iterations=1, sample=True) if "Codebook" in name else model(torch.tensor(xv))
        out[name] = branch_error(xv, pred.numpy())
    return out


def part_pae(steps=1500):
    import torch
    from ai4animation import PeriodicAutoencoder

    from . import gaits
    from .experiments import gait_windows, phase_report

    torch.manual_seed(0)
    torch.set_num_threads(2)
    train, _ = gait_windows(gaits.dataset(seed=0))
    test, meta = gait_windows(gaits.dataset(seed=1, clips_per_gait=10, starts=0))
    # Upstream wants (batch, samples, features). Ours is (batch, features, samples).
    xt, xv = torch.tensor(train).swapaxes(1, 2), torch.tensor(test).swapaxes(1, 2)
    model = PeriodicAutoencoder.Model(feature_dim=12, hidden_dim=64, phase_channels=2, sequence_window=1.0,
                                      sequence_length=61, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    gen = torch.Generator().manual_seed(0)
    model.train()
    for step in range(steps):
        rows = torch.randint(0, len(xt), (64,), generator=gen)
        _, loss = model.learn(xt[rows], step == 0)
        opt.zero_grad()
        sum(loss.values()).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        features = model.Statistics.Normalize(xv)
        embedding = model.Compressor(features).squeeze(-2)
        frequency = torch.nn.functional.softplus(model.FrequencyEncoder(embedding)).numpy()
        amplitude = torch.sigmoid(model.AmplitudeEncoder(embedding)).numpy()
        vec = torch.nn.functional.normalize(model.PhaseEncoder(embedding).reshape(-1, 2, 2), dim=-1)
        shift = (-torch.atan2(vec[..., 1], vec[..., 0]) / (2.0 * np.pi)).numpy()
        rebuilt, _ = model(xv)
        ratio = float(torch.mean((rebuilt - xv) ** 2) / xv.var())
    # Upstream advances its phase as +F t, ours as -S: give the report the same sign convention as ours.
    return {"steps": steps, "error_over_variance": ratio,
            "channels": phase_report(amplitude, frequency, -shift, meta)}


class _Nothing:
    """Takes each attribute access and each call and does nothing. Stands in for buttons, canvases and meshes."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self

    def __call__(self, *args, **kwargs):
        return self

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())


class _Stub(_Nothing):
    """Stand-in for the window system of the framework: a camera that does not move and a gamepad."""

    def __init__(self, stick):
        self.stick = stick
        self.Camera = self
        self.IO = self
        self.Entity = self

    def GetPosition(self):
        return np.array([0.0, 2.0, -50.0], dtype=np.float32)  # far behind the start, so "up" on the stick is +z

    def GamepadAvailable(self):
        return True

    def GetLeftStick(self):
        return np.array(self.stick, dtype=np.float32)

    def IsLeftStickPressed(self):
        return False

    def IsR1Down(self):
        return False

    IsL1Down = IsL2Down = IsR1Down

    def Update(self):
        from ai4animation import AI4Animation

        AI4Animation.__UPDATE__()


def part_controller(seconds=8.0, stick=0.5, fps=30):
    import importlib.util

    from ai4animation import AI4Animation, Scene, Time

    folder = UPSTREAM / "Demos" / "Locomotion" / "Quadruped"
    os.chdir(folder)  # the program opens "Guidances" relative to the working folder
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("upstream_quadruped_program", folder / "Program.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import torch

    notes = {}
    program = None
    plain_load = torch.load

    def load(path, *args, **kwargs):
        """torch.load for this process: finds a file whose name differs in case, and maps CUDA tensors to the CPU."""
        path = Path(path)
        if not path.is_file():
            twins = [f for f in path.parent.iterdir() if f.name.lower() == path.name.lower()]
            if twins:
                notes["file_name"] = f"the program asks for {path.name}, the release holds {twins[0].name}"
                path = twins[0]
        if not torch.cuda.is_available():
            notes["device"] = "the network files hold CUDA tensors; mapped to the CPU in this process"
            kwargs = {"map_location": "cpu", **kwargs}
        return plain_load(path, *args, **kwargs)

    torch.load = load
    for character in ("dog", "wolf"):  # "dog" is the default character of the upstream program
        module.CHARACTER_MODELS = {character: f"{character.capitalize()}.glb"}
        program = module.Program()
        program.Character = character
        AI4Animation.Program = program
        AI4Animation.RunMode = AI4Animation.Mode.MANUAL
        AI4Animation.Profiler = None
        AI4Animation.Scene = Scene()
        AI4Animation.Standalone = _Stub((0.0, stick))
        AI4Animation.GUI = AI4Animation.Draw = AI4Animation.Color = _Nothing()
        Time.TotalTime = 0.0
        try:
            program.Start()
            notes["character"] = character
            break
        except Exception as error:
            notes[f"start_error_{character}"] = f"{type(error).__name__}: {error}"
            program = None
    if program is None:
        raise RuntimeError(f"no character started: {notes}")
    root, feet, speed_wanted = [], [], []
    start = time.perf_counter()
    for _ in range(int(seconds * fps)):
        AI4Animation.Update(1.0 / fps)
        root.append(np.array(program.Actor.Skeleton.GetRootPosition(), dtype=float).reshape(3))
        feet.append(np.array(program.Actor.Skeleton.GetPositions(program.ContactIndices), dtype=float))
        speed_wanted.append(float(program.PIDSpeedHistory[1, -1]))
    wall = time.perf_counter() - start
    root, feet = np.array(root), np.array(feet)
    half = len(root) // 2
    step = np.linalg.norm(np.diff(root[half:, [0, 2]], axis=0), axis=-1) * fps
    height = feet[half:, :, 1]
    low = height < height.min(0) + 0.02
    slide = np.linalg.norm(np.diff(feet[half:, :, :][:, :, [0, 2]], axis=0), axis=-1) * fps
    on = low[1:] & low[:-1]
    return {**notes, "seconds": seconds, "frames": len(root), "stick": stick, "wall_seconds": wall,
            "frames_per_wall_second": len(root) / wall, "target_speed_mps": float(np.mean(speed_wanted[half:])),
            "root_speed_mps": float(step.mean()), "distance_m": float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]])),
            "foot_skate_mps": float(slide[on].mean()) if on.any() else None,
            "contact_bones": list(program.ContactBones), "guidance": str(program.CurrentGuidanceState),
            "time_is": float(Time.TotalTime)}


def main():
    sys.path.insert(0, str(UPSTREAM))
    os.environ.setdefault("MPLBACKEND", "Agg")
    out = {"upstream_commit": os.popen(f"git -C {UPSTREAM} rev-parse HEAD").read().strip(),
           "python": sys.version.split()[0]}
    try:
        import numpy
        import torch

        out["numpy"], out["torch"] = numpy.__version__, torch.__version__
    except ImportError as error:
        out["import_error"] = str(error)
    cwd = os.getcwd()
    for name, part in (("motions", part_motions), ("networks", part_networks), ("toy", part_toy),
                       ("pae", part_pae), ("controller", part_controller)):
        if len(sys.argv) > 1 and name not in sys.argv[1:]:
            continue
        start = time.perf_counter()
        try:
            out[name] = part()
            print(f"[upstream_check] {name}: ok ({time.perf_counter() - start:.0f} s)", flush=True)
        except Exception as error:  # each part reports its own failure
            out[name] = {"error": f"{type(error).__name__}: {error}", "trace": traceback.format_exc().splitlines()[-6:]}
            print(f"[upstream_check] {name}: FAILED {type(error).__name__}: {error}", flush=True)
        os.chdir(cwd)
    target = HERE / "results" / "upstream_check.json"
    if target.is_file() and len(sys.argv) > 1:
        old = json.loads(target.read_text())
        old.update(out)
        out = old
    target.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"[upstream_check] wrote {target}")


if __name__ == "__main__":
    main()
