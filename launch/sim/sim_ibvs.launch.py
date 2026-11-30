import os
from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    vision_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            os.path.join(get_package_share_directory('rov_vision'), 'launch', 'uw_rs_apriltag_triangulation.launch.xml'
            )))

    mavros_launch = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            os.path.join(get_package_share_directory('rov_gz'), 'launch', 'ibvs', 'rov.launch.xml'
            )))

    ibvs_visualize = TimerAction(
        period=10.0,
        actions=[
            Node(package='ibvs',
                executable='visualize',
                output='screen'
            )])

    return LaunchDescription([
        vision_launch,
        mavros_launch,
        ibvs_visualize
    ])