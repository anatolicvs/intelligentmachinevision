"""Object map lab: a robot sees objects, keeps a belief about them, and shows all of it in Rerun.

Sources: third_party/rerun (tag 0.44.0), third_party/_digests/rerun.md,
third_party/_digests/pora/sensor-fusion.md (object tracking), fundamentals/tsdf_mapping (the 3D map).
Lesson: README.md in this folder. Environment: the uv venv with rerun-sdk 0.44.0 (see README.md, Prerequisites).
No GPU is necessary: depth and segmentation come from ray casting on the CPU.
"""
