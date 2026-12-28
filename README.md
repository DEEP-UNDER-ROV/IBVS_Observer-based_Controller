# Stereo-enhanced Image-based Visual Servoing (IBVS) for U-ROV with Observer-based Controller

A ROS2 implementation of **Stereo-enhanced Image-based Visual Servoing (IBVS)** for Underwater ROV with Observer-based controller using **stereo vision camera**, **AprilTag feature extraction**, **pixhawk IMU sensor**, and a **PD-augmented control law** via ssh communication between Ground Station and the U-ROV.

<img width="400" height="235" alt="frame_proj" src="https://github.com/user-attachments/assets/735eaa02-1c44-456e-be8e-baf356a61081" /> 
<img width="400" height="235" alt="image" src="https://github.com/user-attachments/assets/272a90fc-369b-4f92-8113-ba26e3a0ce3c" />





The system estimates target pose directly from image features and generates PWM commands sent to the FCU via MAVRROS for closed-loop visual servoing.

---

## System Architecture
<img width="1410" height="461" alt="system_architecture" src="https://github.com/user-attachments/assets/b721e75f-17e7-4577-bab8-cabcfa49b3e6" />


## Dependencies

* [ROS2 Jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
* [Mavlink MAVROS](https://github.com/mavlink/mavros/blob/ros2/docs/installation.md)
* [RealSense library](https://github.com/realsenseai/librealsense/blob/master/doc/installation.md)
* [RealSense-ROS](https://github.com/realsenseai/realsense-ros?tab=readme-ov-file)
* Python 3.11+
* OpenCV
* [QGround Control v5.0.8](https://github.com/mavlink/qgroundcontrol/releases/tag/v5.0.8)
* [DU Perception Library](https://github.com/DEEP-UNDER-ROV/DU_Perception_Apriltag_Triangulate)

---

## Installation
Install required library for Python3 + GStreamer in [requirements.txt](https://github.com/DEEP-UNDER-ROV/IBVS_Observer-based_Controller/blob/FIFISH/requirements.txt)

Clone the DU Perception repository first into your ROS2 workspace, follow the guides on [readme.md](https://github.com/DEEP-UNDER-ROV/DU_Perception_Apriltag_Triangulate/blob/main/README.md) <br>
Clone IBVS repository into your ROS2 workspace;

```bash
cd ~/your_ws/src

git clone https://github.com/DEEP-UNDER-ROV/IBVS.git
```

Build the package.

```bash
cd ~/your_ws

colcon build

source install/setup.bash
```

---

## Running
Launch DU Perception + MavROS

```bash
ros2 launch ibvs mav_cam.launch.py
```


Launch IBVS system:

```bash
ros2 launch ibvs visualize
ros2 launch ibvs ibvs
```

The IBVS node have several parameters to be configured:
* matrix_3d  -> Stereo-triangulation of SE-IBVS or clasic-IBVS
* use_icam   -> Use FCU-CAM IMU or standalone FCU IMU to estimate ROV state
* use_dls    -> Configure the interaction matrix inverse using DLS or pinv
* use_stereo -> Configure to use both left and right IR cam (Stereo-IBVS)
* use_fossen -> Switch the ROV model prediction update using Fossen or IMU
* use_smc    -> Switch between SMC or PID control law

To run the respective parameters use
```bash
ros2 run ibvs ibvs --ros-args -p (parameter):=True/False
```
---

## Data record for Analyze
To record the necessary topics for data analyzation, this scripts can be run as follows:<br>
Minimalize record (for later code debug):
```bash
bash scripts/record_min.sh
```
or
```bash
ros2 launch ibvs record_min.launch.py
```

For full record to plot the controller data:
```bash
bash scripts/record_full.sh
```
or
```bash
ros2 launch ibvs record_full.launch.py
```

IBVS dataset to run the example are stored in [GDrive](https://drive.google.com/drive/folders/19GsWyTGXJVLEdaR8SIeXy5LVW_Z2Vmbe?usp=sharing)


---

## Published Topics

| Topic                              | Description                                     |
| ---------------------------------- | ----------------------------------------------- |
| `/rov_perception/apriltag/corners` | AprilTag position corner features in world      |
| `/rov_perception/detection1`       | Left IR camera corner detection in image plane  |
| `/rov_perception/detection2`       | Right IR camera corner detection in image plane |
| `/rov_control/ibvs/error/px`       | Pixel image feature error                       |
| `/rov_control/ibvs/error/no`       | Normalize image feature error                   |
| `/rov_control/ibvs/nu_B_hat`       | Estimated ROV Body velocity                     |
| `/rov_control/ibvs/pos_hat`        | Estimated position in FLU frame                 |
| `/rov_control/ibvs/ukf/data`       | UKF data debug                                  |
| `/mavros/rc/override`              | RC input override commands                      |
| `/rov_control/camera/overlay`      | GCS Stream Visualizaiton                        |
