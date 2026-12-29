# Run one stage, add your own tool

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

Open the shell of the project with `./start shell`. In it, `python` knows all packages.

## Run one plugin

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_scene")                      # a folder with manifest.json
result = dispatch.run(scene, "recon.gsplat", {"steps": 7000, "depth_weight": 0.1})
scene.stage_dir("recon")                             # output folder of the selected recon plugin
```

The dispatcher records each run in `manifest.json`: plugin, parameters, start and end time, repository commit and result.

## Add a plugin

1. Write `run(scene, out, params) -> dict` in a module under `real2sim2real/plugins/`.
2. Write output files only inside `out`.
3. Add one entry to `plugins.yaml`: `name` (stage dot tool), `stage`, `env`, `entry`, `license`, `defaults`.
4. Add the environment to `envs.yaml` if the plugin needs its own packages.
