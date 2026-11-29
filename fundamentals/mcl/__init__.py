"""Map-based Monte Carlo localization (MCL) as small NumPy programs.

Source: University of Freiburg, "Introduction to Mobile Robotics", summer term 2023,
lectures 06 (motion models), 07 (sensor models), 09 (particle filter, MCL), 15 p31-36 (n_eff),
and exercise sheets 04-06. Local copy (private, not tracked): third_party/_web/freiburg_ss23/.
Lesson: README.md in this folder. Environment: pixi `pora` (NumPy, SciPy, Matplotlib, pytest).

Modules, in the order of the lesson:
    sampling       normal samplers from uniforms (sum of 12, Box-Muller, rejection), triangular
    motion         odometry motion model: sample form (L06 p24) and density form (L06 p16)
    world          occupancy grid, distance field, ray casting, simulated laser scanner, trajectories
    sensor_models  beam model (L07 p9-11) and likelihood-field / endpoint model (L07 p24-30)
    resampling     multinomial, stratified, systematic (L09 p25), residual; n_eff (L15 p34)
    mcl            the particle filter loop, random-particle injection (L09 p66), augmented MCL
    experiments    multi-seed experiments: JSON + figures in figures/
"""
