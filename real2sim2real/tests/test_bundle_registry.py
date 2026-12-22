"""Scene bundle, registry and dispatcher, with toy plugins in this file."""
import json
import sys
from pathlib import Path

import pytest
import yaml

from real2sim2real.core import dispatch
from real2sim2real.core.bundle import STAGES, SceneBundle
from real2sim2real.core.registry import EnvSpec, PluginSpec, Registry


def toy_recon(scene, out, params):
    """A plugin: writes one file and reports what it read."""
    (Path(out) / "splat.ply").write_text("ply\n")
    return {"n": params["n"], "scene": Path(scene).name}


def toy_fail(scene, out, params):
    raise ValueError("bad input")


def _registry(tmp_path, python="current"):
    envs = {"core": EnvSpec("core", "current"), "other": EnvSpec("other", python)}
    plugins = {
        "recon.toy": PluginSpec("recon.toy", "recon", "core", f"{__name__}:toy_recon", defaults={"n": 1}),
        "recon.toy_sub": PluginSpec("recon.toy_sub", "recon", "other", f"{__name__}:toy_recon"),
        "metric.fail": PluginSpec("metric.fail", "metric", "core", f"{__name__}:toy_fail"),
    }
    return Registry(plugins, envs)


def test_bundle_create_select_and_paths(tmp_path):
    b = SceneBundle(tmp_path / "kitchen").create(meta={"device": "phone"})
    assert b.manifest()["name"] == "kitchen"
    with pytest.raises(FileExistsError):
        SceneBundle(tmp_path / "kitchen").create()
    assert b.stage_dir("capture") == b.root / "capture"
    with pytest.raises(LookupError):
        b.stage_dir("recon")
    b.select("recon", "recon.gsplat")
    assert b.stage_dir("recon") == b.root / "recon" / "recon.gsplat"
    with pytest.raises(ValueError):
        b.select("cooking", "x")


def test_plugin_spec_checks():
    with pytest.raises(ValueError):
        PluginSpec("recon.x", "nope", "core", "m:f")
    with pytest.raises(ValueError):
        PluginSpec("poses.x", "recon", "core", "m:f")
    with pytest.raises(ValueError):
        PluginSpec("recon.x", "recon", "core", "no_function")
    with pytest.raises(ValueError):
        Registry({"recon.x": PluginSpec("recon.x", "recon", "missing", "m:f")}, {})


def test_dispatch_in_process_records_and_selects(tmp_path):
    reg = _registry(tmp_path)
    b = SceneBundle(tmp_path / "s").create()
    res = dispatch.run(b, "recon.toy", {"n": 3}, registry=reg)
    assert res == {"n": 3, "scene": "s"}
    rec = b.manifest()["records"][-1]
    assert rec["status"] == "done" and rec["params"] == {"n": 3} and rec["result"] == res
    assert b.selected("recon") == "recon.toy" and b.done("recon")
    assert (b.stage_dir("recon") / "splat.ply").exists()
    assert json.loads((b.stage_dir("recon") / "result.json").read_text()) == res


def test_dispatch_subprocess_uses_the_environment_interpreter(tmp_path):
    reg = _registry(tmp_path, python=sys.executable)
    b = SceneBundle(tmp_path / "s").create()
    res = dispatch.run(b, "recon.toy_sub", {"n": 5}, registry=reg)
    assert res == {"n": 5, "scene": "s"}
    assert b.done("recon", "recon.toy_sub")


def test_dispatch_records_failures(tmp_path):
    reg = _registry(tmp_path)
    b = SceneBundle(tmp_path / "s").create()
    with pytest.raises(RuntimeError, match="bad input"):
        dispatch.run(b, "metric.fail", registry=reg)
    rec = b.manifest()["records"][-1]
    assert rec["status"] == "failed" and "bad input" in rec["error"]
    assert b.selected("metric") is None


def test_missing_interpreter_names_the_install_script(tmp_path):
    reg = _registry(tmp_path, python=str(tmp_path / "no" / "python"))
    b = SceneBundle(tmp_path / "s").create()
    with pytest.raises(RuntimeError, match="no interpreter"):
        dispatch.run(b, "recon.toy_sub", {"n": 1}, registry=reg)


def test_shipped_yaml_files_load():
    reg = Registry.load()
    assert reg.plugins, "plugins.yaml lists no plugin"
    for p in reg.plugins.values():
        assert p.stage in STAGES
    stages_covered = {p.stage for p in reg.plugins.values()}
    assert {"capture", "poses", "metric"} <= stages_covered
    raw = yaml.safe_load((Path(dispatch.__file__).parents[1] / "plugins.yaml").read_text())
    assert all("license" in item and item["license"] for item in raw)


def test_every_entry_module_exists():
    root = Path(dispatch.__file__).parents[2]
    for p in Registry.load().plugins.values():
        module = p.entry.partition(":")[0]
        assert (root / (module.replace(".", "/") + ".py")).exists(), p.entry
