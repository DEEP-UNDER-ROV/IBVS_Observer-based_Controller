#!/usr/bin/env python3
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    parameters = [
        {
            "frame_id": "camera_link",
            "subscribe_stereo": True,
            "subscribe_odom_info": True,
            "wait_imu_to_init": True,
        }
    ]

    remappings = [
        ("imu", "/imu/data"),
        ("left/image_rect", "/camera/infra1/image_rect_raw"),
        ("left/camera_info", "/camera/infra1/camera_info"),
        ("right/image_rect", "/camera/infra2/image_rect_raw"),
        ("right/camera_info", "/camera/infra2/camera_info"),
    ]

    return LaunchDescription(
        [
            # Launch arguments
            DeclareLaunchArgument(
                "unite_imu_method",
                default_value="2",
                description='0-None, 1-copy, 2-linear_interpolation. Use unite_imu_method:="1" if imu topics stop being published.',
            ),

            DeclareLaunchArgument('use_sim', default_value='true'),
            # Hack to disable IR emitter
            SetParameter(name="depth_module.emitter_enabled", value=0),
            # Launch camera driver
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    [
                        os.path.join(get_package_share_directory("realsense2_camera"), "launch"),
                        "/rs_launch.py",
                    ]
                ),
                launch_arguments={
                    "camera_namespace": "",
                    "enable_gyro": "true",
                    "enable_accel": "true",
                    "unite_imu_method": LaunchConfiguration("unite_imu_method"),
                    "enable_color": "true",
                    "enable_depth": "false",
                    "enable_infra1": "true",
                    "enable_infra2": "true",
                    "enable_sync": "true",
                }.items(),
                condition=UnlessCondition(LaunchConfiguration('use_sim')),
            ),
            # Node(
            #     package='rtabmap_odom', executable='stereo_odometry', output='screen',
            #     parameters=parameters,
            #     remappings=remappings),
            # Node(
            #     package='rtabmap_slam', executable='rtabmap', output='screen',
            #     parameters=parameters,
            #     remappings=remappings,
            #     arguments=['-d']),
            # Node(
            #     package='rtabmap_viz', executable='rtabmap_viz', output='screen',
            #     parameters=parameters,
            #     remappings=remappings),
            # Compute quaternion of the IMU
            Node(
                package="imu_filter_madgwick",
                executable="imu_filter_madgwick_node",
                output="screen",
                parameters=[{"use_mag": False, "world_frame": "enu", "publish_tf": False}],
                remappings=[("imu/data_raw", "/camera/imu")],
            ),
        ]
    )
