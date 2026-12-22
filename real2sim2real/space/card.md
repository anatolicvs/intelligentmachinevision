---
title: Real2Sim2Real Robot Playground
emoji: 🦾
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: true
license: apache-2.0
short_description: Turn a table video into physics, then let a robot grasp
models:
- anatolicvs/pi05-r2s-tidybot-tabletop-lora
- anatolicvs/pi05-r2s-g1-tabletop-lora
datasets:
- anatolicvs/r2s-tabletop-scene
- anatolicvs/openarm-r2s-scenes
tags:
- robotics
- mujoco
- real2sim
- simulation
---

# Real2Sim2Real Robot Playground

Pick a robot, change how slippery its fingers are, and press Run. The page simulates a new episode with MuJoCo
WebAssembly in your browser. There is no server behind it.

The code is the folder [`real2sim2real/space/`](https://github.com/anatolicvs/intelligentmachinevision/tree/main/real2sim2real/space)
of the public repository. A script planned each layout beforehand with the object poses. The page replays its motor commands
and computes the physics itself.

## Limits

Everything here is simulation. No result comes from a physical robot. The scene "rebuilt from a video" comes from a
rendered test video, so the exact answer is known and the error can be measured.

## Licenses

| Part | License |
|---|---|
| Code of the Space and of the testbed | Apache-2.0 |
| TidyBot, Kinova Gen3 and Robotiq 2F-85 models (MuJoCo Menagerie) | BSD-3-Clause and the licenses in the dataset |
| OpenArm model (Enactic) | Apache-2.0 |
| MuJoCo WebAssembly 4.0.1 (Google DeepMind) | Apache-2.0 |
| three.js 0.188.0 | MIT |
| Scanned objects on the TidyBot table: R2S2R by the InSpatio Team | CC BY 4.0, we added collision parts, masses and friction |
