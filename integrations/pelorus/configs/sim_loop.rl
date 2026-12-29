# Pelorus settings for the simulated rig of integrations/plain_slam (ours).
# Values that the rig fixes come from integrations/plain_slam/rig.py and make_bag.py.
# All other settings keep the defaults of pelorus_core/default.rl.

lidar {
  topic = "/sim/lidar/points"
  # Each point: x, y, z, intensity (float32) and timestamp (float64, Unix seconds).
  # That is the byte layout of Pelorus HesaiPoint (pelorus_core/src/lib.rs).
  vendor = Hesai
}

imu {
  topic = "/sim/imu"
  # rig.py G_NODE: the simulated accelerometer uses 9.79 m/s^2.
  gravity = 9.79
  from_lidar_transform {
    use_tf_tree = false
    # rig.py LidarConfig: p_B = R_BL p_L + t_BL with t_BL = (0.10, 0.0, 0.15) m and R_BL = I.
    translation = [100mm, 0mm, 150mm]
    rotation = [ [1.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0],
                 [0.0, 0.0, 1.0] ]
  }
}

output {
  # Report the pose of the IMU frame, the frame of the ground truth topic /sim/truth/pose.
  base_link.from_lidar_transform {
    use_tf_tree = false
    translation = [100mm, 0mm, 150mm]
    rotation = [ [1.0, 0.0, 0.0],
                 [0.0, 1.0, 0.0],
                 [0.0, 0.0, 1.0] ]
  }
  terminal.ui = false
}
