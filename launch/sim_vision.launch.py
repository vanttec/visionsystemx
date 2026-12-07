"""Vision stack on the Gazebo simulator (vanttec_usv_gz), for mission tests.

Gazebo side (usv-gz container):
    ros2 launch usv_description gazebo_launch.py world:=vision_course.sdf
This side (vanttec-dev container):
    ros2 launch visionsystemx sim_vision.launch.py realism:=real detector:=synthetic

Data flow, with the same topics as the boat from /bebblebrox/video on:

  Gazebo camera, LiDAR ──> sim_sensor_degrader ──> /bebblebrox/video, /velodyne_points
  Gazebo boxes ──> sim_bbox_detector ─┐  (detector:=synthetic)
  /bebblebrox/video ──> yolo ─────────┴─> /yolo/detections   (detector:=yolo)
  /yolo/detections + /velodyne_points ──> lidar_bbox_range ──> /bebblebrox/objects/yolo
  /bebblebrox/objects/yolo + /usv/state/pose ──> global_obstacle_register ──> /obj_list(_global)
  sim_vision_eval: truth vs estimate in RViz and in the Gazebo window

Arguments
  realism     ideal | real | harsh   (config/sim_realism_<realism>.yaml)
  detector    synthetic | yolo
  engine_path TensorRT engine for detector:=yolo, built for THIS GPU
  localization, register, rviz   true | false
  gz_partition  must match GZ_PARTITION in the Gazebo container
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.actions import SetParameter
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    cfg = lambda *p: PathJoinSubstitution([FindPackageShare('visionsystemx'), 'config', *p])
    realism = LaunchConfiguration('realism')
    profile = cfg(['sim_realism_', realism, '.yaml'])

    args = [
        DeclareLaunchArgument('realism', default_value='real',
                              description='ideal | real | harsh'),
        DeclareLaunchArgument('detector', default_value='synthetic',
                              description='synthetic (Gazebo boxes + noise) | yolo (TensorRT on the render)'),
        DeclareLaunchArgument('engine_path',
                              default_value='/vanttec/usv/yoloModels/SARASOTA_5060.engine'),
        DeclareLaunchArgument('localization', default_value='true'),
        DeclareLaunchArgument('register', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gz_partition', default_value='vanttec'),
        # Gazebo clock (bridged /clock): delays and lifetimes in world time, so the
        # results do not depend on the real-time factor of this computer
        DeclareLaunchArgument('use_sim_time', default_value='true'),
    ]
    sim_time = SetParameter(name='use_sim_time', value=LaunchConfiguration('use_sim_time'))

    degrader = Node(
        package='visionsystemx', executable='sim_sensor_degrader.py',
        name='sim_sensor_degrader', output='screen', parameters=[profile],
        additional_env={'OMP_NUM_THREADS': '2'},
    )

    synthetic = Node(
        package='visionsystemx', executable='sim_bbox_detector.py',
        name='sim_bbox_detector', output='screen', parameters=[profile],
        condition=LaunchConfigurationEquals('detector', 'synthetic'),
    )

    yolo = Node(
        package='visionsystemx', executable='yolo', name='yolo', output='screen',
        parameters=[{'engine_path': LaunchConfiguration('engine_path'),
                     'video_topic': '/bebblebrox/video',
                     'output_topic': '/yolo/detections',
                     'threshold': 0.2}],  # same as vision.launch.py
        condition=LaunchConfigurationEquals('detector', 'yolo'),
    )

    lidar_range = Node(
        package='visionsystemx', executable='lidar_bbox_range_node.py',
        name='lidar_bbox_range', output='screen',
        parameters=[profile, {'config_file': 'fusion_sim.yaml', 'enable_debug': True}],
        additional_env={'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
    )

    localization = Node(
        package='usv_localization', executable='localization', name='localization_node',
        output='screen', condition=IfCondition(LaunchConfiguration('localization')),
    )

    register = Node(
        package='usv_missions', executable='global_obstacle_register_node',
        name='global_obstacle_register_node', output='log',
        condition=IfCondition(LaunchConfiguration('register')),
    )

    evaluator = Node(
        package='visionsystemx', executable='sim_vision_eval.py', name='sim_vision_eval',
        output='screen',
        additional_env={'GZ_PARTITION': LaunchConfiguration('gz_partition'), 'GZ_IP': '127.0.0.1'},
    )

    # LiDAR mount on base_link (FRD, from sim_vision_eval TF): Gazebo pose 0.45 0 0.36
    # in FLU, and the cloud frame is FLU, hence the 180 deg roll.
    lidar_tf = Node(
        package='tf2_ros', executable='static_transform_publisher', name='lidar_tf',
        arguments=['--x', '0.45', '--y', '0', '--z', '-0.36', '--qx', '1', '--qy', '0',
                   '--qz', '0', '--qw', '0', '--frame-id', 'base_link', '--child-frame-id', 'velodyne'],
    )

    rviz = Node(
        package='rviz2', executable='rviz2', name='rviz2',
        arguments=['-d', cfg('sim_vision.rviz')],
        condition=IfCondition(LaunchConfiguration('rviz')),
    )

    return LaunchDescription(args + [sim_time, degrader, synthetic, yolo, lidar_range,
                                     localization, register, evaluator, lidar_tf, rviz])
