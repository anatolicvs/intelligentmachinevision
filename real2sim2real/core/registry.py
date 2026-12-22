"""Plugin registry: which program fills which stage, in which Python environment.

Each upstream tool keeps its own environment (torch, CUDA and simulator versions clash). A plugin
is a function `run(scene: Path, out: Path, params: dict) -> dict` inside one environment. The
registry reads `plugins.yaml` and `envs.yaml` beside this package.
"""
from __future__ import annotations

import os
import string
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .bundle import STAGES

PACKAGE_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PACKAGE_DIR.parent


@dataclass(frozen=True)
class EnvSpec:
    name: str
    python: str          # interpreter path; may hold ${IMV_DATA}; "current" = the calling interpreter
    install: str = ""    # repository-relative install script
    note: str = ""

    def interpreter(self) -> str | None:
        if self.python == "current":
            return None
        env = {"IMV_DATA": os.environ.get("IMV_DATA", str(Path.home() / "imv_data")), **os.environ}
        return string.Template(self.python).safe_substitute(env)


@dataclass(frozen=True)
class PluginSpec:
    name: str            # "<stage>.<tool>", for example "recon.gsplat"
    stage: str
    env: str
    entry: str           # "module.path:function"
    license: str = ""
    gpu: bool = False
    upstream: str = ""   # third_party submodule folder, if any
    description: str = ""
    defaults: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.stage not in STAGES:
            raise ValueError(f"{self.name}: unknown stage {self.stage!r}")
        if not self.name.startswith(self.stage + "."):
            raise ValueError(f"{self.name}: name must start with its stage {self.stage!r}")
        mod, sep, fn = self.entry.partition(":")
        if not (mod and sep and fn):
            raise ValueError(f"{self.name}: entry {self.entry!r} must be 'module:function'")


class Registry:
    def __init__(self, plugins: dict[str, PluginSpec], envs: dict[str, EnvSpec]):
        for p in plugins.values():
            if p.env not in envs:
                raise ValueError(f"{p.name}: unknown environment {p.env!r}")
        self.plugins, self.envs = plugins, envs

    @classmethod
    def load(cls, plugins_yaml: str | os.PathLike | None = None,
             envs_yaml: str | os.PathLike | None = None) -> "Registry":
        plugins_yaml = Path(plugins_yaml or PACKAGE_DIR / "plugins.yaml")
        envs_yaml = Path(envs_yaml or PACKAGE_DIR / "envs.yaml")
        envs = {k: EnvSpec(name=k, **v) for k, v in (yaml.safe_load(envs_yaml.read_text()) or {}).items()}
        plugins = {}
        for item in yaml.safe_load(plugins_yaml.read_text()) or []:
            spec = PluginSpec(**item)
            if spec.name in plugins:
                raise ValueError(f"duplicate plugin {spec.name}")
            plugins[spec.name] = spec
        return cls(plugins, envs)

    def get(self, name: str) -> PluginSpec:
        try:
            return self.plugins[name]
        except KeyError:
            raise KeyError(f"unknown plugin {name!r}; known: {sorted(self.plugins)}") from None

    def for_stage(self, stage: str) -> list[PluginSpec]:
        return [p for p in self.plugins.values() if p.stage == stage]
