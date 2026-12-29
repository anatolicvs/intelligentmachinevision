# SPDX-License-Identifier: Apache-2.0
import json

from integrations.policy_api import hub, pins


def test_export_keeps_weights_and_drops_local_folders(tmp_path):
    run, out = tmp_path / "run", tmp_path / "out"
    for i, name in enumerate(("lora/seed0", "lora/seed1", "lora/seed2", "florence_lora")):
        d = run / name
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(bytes([i]) * 9)
        (d / "adapter_config.json").write_text(json.dumps({"r": 8, "revision": None, "base_model_name_or_path": "/x/y"}))
        (d / "train.json").write_text(json.dumps({"seed": i, "tensorboard": "/x/tb"}))
    hub.export(run, out)
    assert (out / "student/seed2/adapter_model.safetensors").read_bytes() == bytes([2]) * 9
    for folder, key in ((out / "student/seed1", "student"), (out / "florence", "florence")):
        config = json.loads((folder / "adapter_config.json").read_text())
        assert config == {"r": 8, "revision": pins.MODELS[key]["revision"],
                          "base_model_name_or_path": pins.MODELS[key]["repo"]}
        assert "tensorboard" not in json.loads((folder / "train.json").read_text())
    assert "/x/" not in "".join(p.read_text() for p in out.rglob("*.json"))
