"""Walking controller for the Unitree G1 with hands: a PPO policy drives legs and waist, the arms are free.

Modules:
  layout   joint groups, default pose, observation layout (NumPy only)
  model    the MuJoCo model, built from the menagerie file g1_with_hands.xml (training and player share it)
  arms     random smooth arm and hand targets, and the payload (NumPy)
  env      the MJX training task (JAX; imports MuJoCo Playground, Apache-2.0)
  train    Brax PPO training with TensorBoard logs
  export   Brax parameters to ONNX, checked against the JAX policy
  player   CPU MuJoCo player: ONNX legs plus external arm and hand targets
  evaluate sim2sim evaluation over many episodes
  push_test pushes from 12 sides: a sudden base velocity or a force on the torso
  bench    environment steps per second of the MJX task
"""
