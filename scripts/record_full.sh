#!/bin/bash

# Navigate to data directory
DATA_DIR="$HOME/rov_ws/data"
mkdir -p "$DATA_DIR"
cd "$DATA_DIR" || exit

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BAG_NAME="ibvs_${TIMESTAMP}"
echo "Starting rosbag recording: ${BAG_NAME}"

ros2 bag record \
    -o "${BAG_NAME}" \
    --max-cache-size 100000000 \
    --include-hidden-topics \
    /rov_perception/apriltag/corners \
    /rov_perception/detection1 \
    /rov_perception/detection2 \
    /rov_control/ibvs/error/px \
    /rov_control/ibvs/error/no \
    /rov_control/ibvs/ukf/data \
    /rov_control/ibvs/nu_B_hat \
    /rov_control/ibvs/pos_hat \
    /rov_control/ibvs/torque \
    /mavros/imu/data \
    /mavros/imu/data_raw \
    /rov_perception/camera/accel/sample \
    /rov_perception/camera/gyro/sample \
    /rov_perception/camera/imu \
    /mavros/rc/override \
    /rov_control/camera/overlay/image_raw/compressed