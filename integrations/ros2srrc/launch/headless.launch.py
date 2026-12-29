"""Headless launch of one ros2srrc robot with MoveIt 2 and the ros2srrc action servers (ours).

    ros2 launch integrations/ros2srrc/launch/headless.launch.py hardware:=mock
    ros2 launch integrations/ros2srrc/launch/headless.launch.py hardware:=gz package:=ros2srrc_ur3 config:=ur3_1

Arguments:
    package    robot package of ros2srrc. Default ros2srrc_irb120
    config     ID in PACKAGE/config/configurations.yaml. Default irb120_1
    hardware   mock: ros2_control mock hardware, no simulator, wall clock.
               gz:   Gz Harmonic, server only (`gz sim -s`), simulation clock.
    rendering  true adds `--headless-rendering` to the Gz server (EGL, for camera sensors). Default false
    world      SDF world for hardware:=gz. Default: ros2srrc_gz/worlds/ros2srrc_gz.sdf

Why this file exists: upstream `moveit2.launch.py` always starts the Gz GUI and RViz
(S:ros2srrc_launch/moveit2/moveit2.launch.py:190, 421-445) and has no mock hardware.
S = third_party/ros2srrc. This file starts the same nodes with the same parameters, except:
    - no Gz GUI (`-s`), no RViz, no camera image bridge unless rendering:=true
    - no static transform world -> base_link (moveit2.launch.py:240-246): the URDF already has the
      chain world -> robot_stand -> base_link (S:packages/ros2srrc_irb120/urdf/irb120.urdf.xacro:99-110)
    - the end-effector controller file is looked up in the installed package, not in ~/dev_ws
      (upstream: moveit2.launch.py:124-130)
    - `move_group` starts when the trajectory controller is active, not 2 s after the spawn; the three action
      servers start 3 s after that, not 5 s after the spawn
    - the controller spawners wait up to 60 s for the controller manager, and Gz prints warnings (`-v 2`)
"""

import os
import sys

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import srrc_lib  # noqa: E402


def _load_yaml(package, relative_path):
    path = os.path.join(get_package_share_directory(package), relative_path)
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        return yaml.safe_load(handle)


def _gripper_controllers(end_effector):
    """Names of the GripperActionController entries (same rule as upstream GetEEctr, lines 100-121)."""
    data = _load_yaml("ros2srrc_endeffectors", f"{end_effector}/config/controller.yaml")
    if data is None:
        return []
    params = data["controller_manager"]["ros__parameters"]
    return [name for name, value in params.items()
            if isinstance(value, dict) and "GripperActionController" in value.get("type", "")]


def _setup(context):
    package = LaunchConfiguration("package").perform(context)
    config_id = LaunchConfiguration("config").perform(context)
    hardware = LaunchConfiguration("hardware").perform(context)
    rendering = LaunchConfiguration("rendering").perform(context).lower() == "true"
    world = LaunchConfiguration("world").perform(context)
    if hardware not in ("mock", "gz"):
        raise RuntimeError(f"hardware:={hardware} is not valid. Use mock or gz.")

    package_share = get_package_share_directory(package)
    config = srrc_lib.load_configuration(package_share, config_id)
    robot, end_effector = config["rob"], config["ee"]
    has_ee = end_effector != "none"
    use_sim_time = hardware == "gz"
    sim_time = {"use_sim_time": use_sim_time}
    print(f"[srrc_headless] {config['ID']} -> {config['Name']} (robot {robot}, end-effector {end_effector}, "
          f"hardware {hardware})")

    # Robot description: the same xacro call as upstream (moveit2.launch.py:205-228).
    doc = xacro.parse(open(os.path.join(package_share, "urdf", config["urdf"])))
    xacro.process_doc(doc, mappings={"EE": "true" if has_ee else "false", "EE_name": end_effector, "prefix": ""})
    urdf = doc.toxml()
    if hardware == "mock":
        urdf = srrc_lib.to_mock_hardware(urdf)
    robot_description = {"robot_description": urdf}

    # Semantic description (moveit2.launch.py:311-321).
    srdf_path = os.path.join(get_package_share_directory("ros2srrc_moveit"), "config",
                             srrc_lib.srdf_file_name(robot, end_effector))
    srdf_doc = xacro.parse(open(srdf_path))
    xacro.process_doc(srdf_doc, mappings={"prefix": "", "name": robot})
    srdf_doc.documentElement.setAttribute("name", robot)
    robot_description_semantic = {"robot_description_semantic": srdf_doc.toxml()}

    kinematics = _load_yaml("ros2srrc_robots", f"{robot}/config/kinematics.yaml")
    moveit_params = srrc_lib.moveit_parameters(
        kinematics,
        _load_yaml("ros2srrc_robots", f"{robot}/config/joint_limits.yaml"),
        _load_yaml("ros2srrc_robots", f"{robot}/config/pilz_cartesian_limits.yaml"),
        _load_yaml("ros2srrc_robots", f"{robot}/config/controller_moveit2.yaml"),
    )
    robot_description_kinematics = {"robot_description_kinematics": kinematics or {}}
    gripper_controllers = _gripper_controllers(end_effector) if has_ee else []

    actions = []
    robot_state_publisher = Node(
        package="robot_state_publisher", executable="robot_state_publisher", output="both",
        parameters=[robot_description, sim_time])
    actions.append(robot_state_publisher)

    spawner_args = ["--controller-manager", "/controller_manager", "--controller-manager-timeout", "60"]
    joint_state_broadcaster = Node(package="controller_manager", executable="spawner",
                                   arguments=["joint_state_broadcaster", *spawner_args])
    trajectory_controller = Node(package="controller_manager", executable="spawner",
                                 arguments=["joint_trajectory_controller", *spawner_args])
    gripper_spawners = [Node(package="controller_manager", executable="spawner", arguments=[name, *spawner_args])
                        for name in gripper_controllers]

    if hardware == "gz":
        gz_args = f'-s -r -v 2 {"--headless-rendering " if rendering else ""}"{world}"'
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")),
            launch_arguments={"gz_args": gz_args, "on_exit_shutdown": "true"}.items()))
        actions.append(Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                            arguments=["/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"]))
        actions.append(Node(package="ros_gz_bridge", executable="parameter_bridge", output="screen",
                            name="gz_spawn_service_bridge",
                            arguments=["/world/ros2srrc_GzWorld/create@ros_gz_interfaces/srv/SpawnEntity"]))
        if rendering:
            actions.append(Node(package="ros_gz_image", executable="image_bridge", output="screen",
                                name="camera_image_bridge", arguments=["/camera/image_raw"]))
        spawn_entity = Node(package="ros_gz_sim", executable="create", output="both",
                            arguments=["-topic", "robot_description", "-name", robot,
                                       "-x", "0", "-y", "0", "-z", "0"])
        actions.append(spawn_entity)
        # gz_ros2_control starts the controller manager inside the Gz server after the spawn.
        actions.append(RegisterEventHandler(OnProcessExit(
            target_action=spawn_entity, on_exit=[joint_state_broadcaster, trajectory_controller])))
    else:
        controller_files = [os.path.join(get_package_share_directory("ros2srrc_robots"), robot, "config",
                                         "controller.yaml")]
        ee_file = os.path.join(get_package_share_directory("ros2srrc_endeffectors"), end_effector, "config",
                               "controller.yaml")
        if has_ee and os.path.exists(ee_file):
            controller_files.append(ee_file)
        # The controller manager of Jazzy reads the URDF from the topic /robot_description
        # (ros2_control doc/migration.rst, "CM now subscribes to robot_description topic").
        actions.append(Node(
            package="controller_manager", executable="ros2_control_node", output="both",
            parameters=[*controller_files, sim_time]))
        actions.extend([joint_state_broadcaster, trajectory_controller])

    for spawner in gripper_spawners:
        actions.append(RegisterEventHandler(OnProcessExit(target_action=trajectory_controller, on_exit=[spawner])))

    move_group = Node(
        package="moveit_ros_move_group", executable="move_group", output="screen",
        parameters=[robot_description, robot_description_semantic, *moveit_params, sim_time])

    # The three ros2srrc interfaces, with the upstream parameters (moveit2.launch.py:451-524).
    interface_params = [robot_description, robot_description_semantic, robot_description_kinematics, sim_time,
                        {"ROB_PARAM": robot}, {"move_group_ns": ""}]
    move_params = [*interface_params, {"ENV_PARAM": "gazebo"}]
    if gripper_controllers:
        move_params += [{"EE_PARAM": end_effector}, {"EE_CONTROLLER_NAMES": gripper_controllers},
                        {"EE_CONTROLLER_ACTION_NAMESPACES": ["gripper_cmd"] * len(gripper_controllers)}]
    else:
        move_params += [{"EE_PARAM": "none"}]
    interfaces = [
        Node(name="move", package="ros2srrc_execution", executable="move", output="screen", parameters=move_params),
        Node(name="robmove", package="ros2srrc_execution", executable="robmove", output="screen",
             parameters=interface_params),
        Node(name="robpose", package="ros2srrc_execution", executable="robpose", output="screen",
             parameters=interface_params),
    ]
    actions.append(RegisterEventHandler(OnProcessExit(
        target_action=trajectory_controller,
        on_exit=[move_group, TimerAction(period=3.0, actions=interfaces)])))
    return actions


def generate_launch_description():
    default_world = os.path.join(get_package_share_directory("ros2srrc_gz"), "worlds", "ros2srrc_gz.sdf")
    return LaunchDescription([
        DeclareLaunchArgument("package", default_value="ros2srrc_irb120"),
        DeclareLaunchArgument("config", default_value="irb120_1"),
        DeclareLaunchArgument("hardware", default_value="mock", choices=["mock", "gz"]),
        DeclareLaunchArgument("rendering", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("world", default_value=default_world),
        OpaqueFunction(function=_setup),
    ])
