# References

This file lists every source that `third_party/` uses. Each repository is a git submodule at the commit in the table.
The digest of each source is in `third_party/_digests/`.

## Repositories

| Repository | Upstream | Commit | License | Use in this project |
|---|---|---|---|---|
| mujoco_playground | <https://github.com/google-deepmind/mujoco_playground> | `6664040` | Apache-2.0 | GPU simulation and PPO training. SO-101 tasks, deploy and teleoperation code. |
| mujoco_menagerie | <https://github.com/google-deepmind/mujoco_menagerie> | `370c439` | MIT, plus one license for each model | Robot models for training and for the live viewer. |
| physical-ai-studio | <https://github.com/open-edge-platform/physical-ai-studio> | `8f13241` | Apache-2.0 | Imitation learning: ACT, SmolVLA, Pi0.5 on LeRobot 0.6. |
| RoboDojo | <https://github.com/RoboDojo-Benchmark/RoboDojo> | `f57e163` | MIT | Policy-server protocol and evaluation metrics. |
| RoboLab | <https://github.com/NVlabs/RoboLab> | `9cce00c` | Apache-2.0 | Reference for VLA evaluation tasks. Not run. |
| examples-monorepo | <https://github.com/rerun-io/examples-monorepo> | `59b2d3a` | No root license file | Perception packages: depth, segmentation, SLAM, TensorRT export. |
| trossen-oss | <https://github.com/rerun-io/trossen-oss> | `beebd8c` | MIT or Apache-2.0 | Rerun data pipeline: collect, refine, train. |
| lerobot-rerun-train-viz | <https://github.com/rerun-io/lerobot> (branch `alexander/train_viz`) | `4e3c0ef` | Apache-2.0 | Pattern for training plots in Rerun. Read only. |
| pora-exercises | <https://github.com/StanfordASL/pora-exercises> | `02ee142` | No license file | Notebooks of "Principles of Robot Autonomy". |
| robotics | <https://github.com/gtbook/robotics> | `7b786c5` | BSD-3-Clause (code). The prose has its own terms. | Notebooks of "Introduction to Robotics and Perception". |
| xsoma | <https://github.com/nico-bohlinger/xsoma> | `835410a` | MIT | G1 locomotion in JAX. Frontier stage. |
| xmimic | <https://github.com/nico-bohlinger/xmimic> | `54860e1` | MIT | G1 motion tracking in JAX. Frontier stage. |
| mjlab-agility | <https://github.com/nguyenvchuong/mjlab-agility> | `c6be1fb` | Apache-2.0 | Digit V3 locomotion with ONNX export. Frontier stage. |
| isaaclab-microduck | <https://github.com/kabilankb/isaaclab-microduck> | `4310fe0` | Apache-2.0 | Biped on Isaac Lab. Reference only. |
| ml-halo | <https://github.com/apple-aiml-research/ml-halo> | `35d8334` | Apple sample code license | Perceptive humanoid motion. Reference only. |
| VLSplat | <https://github.com/yuntaeJ/VLSplat> | `e70b805` | No root license. 3DGS non-commercial terms apply. | Open-vocabulary 3D segmentation on Gaussian splats. |
| VABAR | <https://github.com/BerkeleyAutomation/VABAR> | `64b594e` | Apache-2.0 | Benchmark for agentic manipulation: 6 task classes on Newton. Installed without RTX; suites build. |
| splat_analyzer | <https://github.com/nigelhartman/splat_analyzer> | `a3cd884` | MIT | 3D object boxes in a Gaussian splat. Real-to-sim layout. |
| TinySDP | <https://github.com/A2R-Lab/TinySDP> | `3acf0f9` | MIT | MPC with a semidefinite obstacle constraint. |
| GLASS | <https://github.com/A2R-Lab/GLASS> | `faf2c7a` | MIT | CUDA linear-algebra primitives for solvers. |
| MPCGPU | <https://github.com/A2R-Lab/MPCGPU> | `3a55f78` | MIT | GPU nonlinear MPC. |
| survey-physics-embedded-robot-learning | <https://github.com/TUM-AVS/survey-physics-embedded-robot-learning> | `1c59576` | Apache-2.0 | Literature catalog, 375 references. |
| ros2_ros2 | <https://github.com/ros2/ros2> (branch `rolling`) | `f6edfcd` | No license file in the repository | The list `ros2.repos` of the ROS 2 core repositories. Reading only. |
| ros2_examples | <https://github.com/ros2/examples> (branch `rolling`) | `74deefc` | Apache-2.0 | 23 minimal ROS 2 packages. Templates for the lab in `integrations/ros2/`. |
| ros2srrc | <https://github.com/IFRA-Cranfield/ros2srrc> (branch `humble`) | `84e20d9` | Apache-2.0 | ROS 2 sim-to-real control. Reference only. |
| ros_k8s | <https://github.com/fujitatomoya/ros_k8s> | `53a607c` | CC BY 4.0 | ROS 2 on Kubernetes. Reference only. |
| awesome-robotics-projects | <https://github.com/mjyc/awesome-robotics-projects> | `9943f0e` | CC0-1.0 | Link list of open robot projects. |

The course base of this repository is <https://github.com/mees-robot-learning-course/ethz-course-2026>.

## Books and Courses

| Source | Link | Use |
|---|---|---|
| Gammelli, Lorenzetti, Luo, Zardini, Pavone. "Principles of Robot Autonomy". Cambridge University Press, 2026. | <https://porabook.com/book/>, [arXiv 2608.03496](https://arxiv.org/abs/2608.03496) | The main text. 22 chapter digests in `_digests/pora/`. |
| Dellaert, Hutchinson. "Introduction to Robotics and Perception". | <https://www.roboticsbook.org> | Second text for perception and estimation. |
| Stanford AA203 and AA174A lecture recordings | <https://porabook.com/lectures/> | Lectures for the book chapters. |
| "Introduction to Mobile Robotics", University of Freiburg, SS 2016. | <http://ais.informatik.uni-freiburg.de/teaching/ss16/robotics/index_en.php> | Probabilistic robotics, filters, SLAM. |
| OpenAI Spinning Up, "Running Experiments" | <https://spinningup.openai.com/en/latest/user/running.html> | Experiment discipline: seeds and grids. |
| Stable-Baselines3, PPO | <https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html> | Reference PPO implementation. |

## Papers

| Paper | Link | Use |
|---|---|---|
| "A Decade of Learning-Based Control: From Theoretic Foundations to Practical Deployment". CDC tutorial paper, 2026. | [arXiv 2610.29187](https://arxiv.org/abs/2610.29187), <https://learning-based-control.github.io/tutorial/> | Stability and safety of learned controllers. Abstract and site read. |
| TUM-AVS. Survey of physics-embedded robot learning. 2026. | [arXiv 2609.22319](https://arxiv.org/abs/2609.22319) | Taxonomy of physics in robot learning. |
| A2R Lab. TinySDP. RSS 2026. | [arXiv 2605.13748](https://arxiv.org/abs/2605.13748) | Semidefinite MPC. |
| A2R Lab. GLASS. 2026. | [arXiv 2609.28179](https://arxiv.org/abs/2609.28179) | GPU linear algebra for robotics. |
| A2R Lab. MPCGPU. ICRA 2024. | [arXiv 2309.08079](https://arxiv.org/abs/2309.08079) | GPU nonlinear MPC. |
| Apple. HALO. 2026. | [arXiv 2611.06908](https://arxiv.org/abs/2611.06908) | Perceptive whole-body humanoid motion. |

The arXiv numbers of the repository papers come from the repository files. They were not opened.

## Tools and Web Pages

| Source | Link | Use |
|---|---|---|
| MuJoCo live viewer | <https://live.mujoco.org/> | Look at a robot model in the browser. |
| Rerun, "What is Rerun" | <https://rerun.io/learn/what-is-rerun> | The data layer for robot episodes. |
| Rerun web viewer JavaScript package | <https://ref.rerun.io/docs/js/stable/web-viewer/index.html> | Embedded viewer in `tools/serve_recordings.py`. |
| Rerun snippet index | <https://github.com/rerun-io/rerun/blob/latest/docs/snippets/INDEX.md> | Logging patterns. `lerobot_export` for dataset export. |
| Rerun example: DROID semantic search | <https://rerun.io/examples/robotics/droid_semantic_search> | Search episodes by text or image. |
| Rerun example: LeRobot | <https://rerun.io/examples/generative-vision/lerobot> | Training plots in Rerun. |
| Rerun example: animated URDF | <https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd> | A URDF driven by logged joint states. |
| `rerun-lerobot` | <https://pypi.org/project/rerun-lerobot/> | Rerun recordings to LeRobot v3 datasets. |
| gpuasm | <https://gpuasm.com/> | Inspect GPU machine code of simulation and solver kernels. |
| SASS King, Part 1 | <https://florianmattana.com/posts/sass_king/> | How to read NVIDIA SASS. |
| NVIDIA Isaac ROS 5.0 | <https://blogs.nvidia.com/blog/isaac-ros-5-0-agentic-open-source-robotics/> | GPU perception on the robot computer. |
| Isaac ROS Nvblox | <https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html> | 3D reconstruction and cost maps. |
| Isaac Sim 6.2.0 and NuRec | <https://radiancefields.com/nvidia-isaac-sim-6-2-0-turns-on-gaussian-depth-and-albedo-for-nurec-scenes> | Gaussian-splat scenes as simulation assets. |
| Seeed reBot Arm for VLA research | <https://www.seeedstudio.com/blog/2026/11/09/choose-a-robot-arm-to-buy-for-vla-research-seeed-rebot-arm-is-built-for-it-industrial-precision-with-nvidia-isaac-and-hf-lerobot/> | Robot purchase decision. The page was not readable; facts come from search results. |
| Seeed reBot DevArm design files | <https://github.com/Seeed-Projects/reBot-DevArm> | Open hardware of the reBot arm. |

## Not in Git

| Item | Reason |
|---|---|
| `third_party/_web/` | Local copies of web pages and book chapters. They are copyrighted text of the authors. |
| Python environments (`.venv`, `.pixi`) | Build them with the commands in `NAVIGATION.md`. |
| Training runs, datasets, model weights | They are on the cluster under `/data/dust/user/oezkanay/`. |
