# Run one stage, add your own tool

[Back to the start](../README.md)

The pipeline is a chain of stages. Each stage has one or more tools, and each tool reads files and writes files.
So you can run one tool alone, or put your own tool into the chain. This page does both with the scene of the first run:

```bash
cd real2sim2real
./start          # makes the scene folder my_first_run/scene (2 minutes, no GPU)
./start shell    # opens a shell in which `python` knows all packages
```

## Run one tool

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_first_run/scene")
result = dispatch.run(scene, "export.mujoco_urdf", {"settle_seconds": 5.0})
print(result)
```

| Part of the call | Meaning |
|---|---|
| `scene` | The folder of one scene. Every tool reads its input from there. |
| `"export.mujoco_urdf"` | Stage `export`, tool `mujoco_urdf`. [`plugins.yaml`](../plugins.yaml) lists all names. |
| `{"settle_seconds": 5.0}` | Settings of this tool. Without them, the defaults in `plugins.yaml` apply. |

It prints a short result:

```text
{'bodies': 4, 'all_stable': True, 'max_shift_m': 5.956678514551262e-06}
```

The tool wrote its files to `my_first_run/scene/export/export.mujoco_urdf/`. The rule is always `scene/STAGE/STAGE.TOOL/`.
The file `manifest.json` in the scene folder records each run: tool, settings, time, version of the code and result.
So you can look up later how each file came about.

## Write your own tool

The pipeline guesses the mass of a thing from its material and its volume. For the tea tin it says 0.203 kg.
You own a kitchen scale, and it says 0.250 kg. This tool puts your number in place of the guess.

1. Write the function. Save it as `plugins/my_tools.py`:

```python
"""My own tools."""
import json


def scale(scene, out, params):
    """Replace the guessed mass of a thing by the mass that I measured with a kitchen scale."""
    data = json.loads((scene / "physics" / "physics.table" / "objects_properties.json").read_text())    # the guess of the pipeline
    for thing in data["objects"]:
        if thing["id"] in params["kg"]:
            thing["mass_kg"] = params["kg"][thing["id"]]
            thing["source"] = "kitchen scale"
    (out / "objects_properties.json").write_text(json.dumps(data, indent=1))    # write only into `out`
    return {"weighed": sorted(params["kg"])}
```

`scene` is the scene folder, `out` is the folder for your files, and `params` holds the settings.

2. Tell the pipeline about it. Add these lines at the end of `plugins.yaml`:

```yaml
- name: physics.scale
  stage: physics
  env: core
  entry: real2sim2real.plugins.my_tools:scale
  license: my own code
  defaults: {kg: {}}
```

`env` names the Python environment. `core` is the one of `./start shell`. A tool with other packages gets its own entry in [`envs.yaml`](../envs.yaml).

3. Run your tool, then write the scene again:

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_first_run/scene")
print(dispatch.run(scene, "physics.scale", {"kg": {"tea_tin": 0.25}}))    # my tin weighs 250 g
print(dispatch.run(scene, "export.mujoco_urdf"))                          # the scene with the new mass
```

```text
{'weighed': ['tea_tin']}
{'bodies': 4, 'all_stable': True, 'max_shift_m': 5.956678514551262e-06}
```

4. Look at the effect:

```bash
grep -o 'body name="tea_tin".*mass="[0-9.]*"' my_first_run/scene/export/export.mujoco_urdf/simulation_mujoco/scene.xml | grep -o 'mass=.*'
```

It prints `mass="0.25"`. Before, it was `mass="0.203068"`.

The export did not ask for your tool by name. It reads the stage `physics`, and the last tool that ran there counts.
To try a tool without this effect, call `dispatch.run(..., select=False)`.
