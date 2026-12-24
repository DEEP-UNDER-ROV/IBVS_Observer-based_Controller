import os
from datetime import datetime

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    home_dir = os.path.expanduser('~')
    
    timestamp = datetime.now().strftime('%Y_%m_%d-%H_%M_%S')
    bag_output_path = os.path.join(home_dir, f'rosbag_{timestamp}')

    record_process = ExecuteProcess(
        cmd=[
            'ros2', 'bag', 'record',
            '-s', 'mcap',
            '-o', bag_output_path,
            '--max-cache-size', '100000000',
            '--topics',
            '/rov_perception/apriltag/corners',
            '/rov_perception/detection1',
            '/rov_perception/detection2',
            '/rov_control/ibvs/error/img',
            '/rov_control/ibvs/ukf/data',
            '/rov_control/ibvs/nu_B_hat',
            '/rov_control/ibvs/pos_hat',
            '/rov_control/ibvs/torque',
            '/mavros/imu/data',
            '/mavros/imu/data_raw',
            '/rov_perception/camera/imu',
            '/mavros/rc/override',
            '/rov_control/camera/overlay/image_raw/compressed',
            '/rov_control/slam/velocity',
        ], output='screen'
    )

    return LaunchDescription([
        record_process
    ])
