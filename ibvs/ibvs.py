#!/usr/bin/env python3 -> with Camera IMU
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.qos import (QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy)
import numpy as np
import time
from ibvs.config import parameter as param

from apriltag_msgs.msg import AprilTagDetectionArray
from geometry_msgs.msg import PolygonStamped, TwistStamped, WrenchStamped, PointStamped
from std_msgs.msg import Float32MultiArray, Int16MultiArray
from mavros_msgs.msg import OverrideRCIn
from rcl_interfaces.msg import SetParametersResult
from sensor_msgs.msg import Imu
from cv_bridge import CvBridge

from .control import IBVS_Controller
from .estimator_fc_cam import UKF_Estimator_FCAM
from .estimator_fc import UKF_Estimator_FC

class IBVSRCController(Node):
    def __init__(self):
        super().__init__("IBVS_RC_Controller")

        self.bridge = CvBridge()
        imu_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE, history=HistoryPolicy.KEEP_LAST, depth=25)
        
        # ---------------- Subscribers ----------------
        self.sub_corners    = self.create_subscription(PolygonStamped, "/rov_perception/apriltag/corners", self.cb_corners, qos_profile_sensor_data)
        self.sub_detection  = self.create_subscription(AprilTagDetectionArray, "/rov_perception/detection1", self.cb_detection_left, qos_profile_sensor_data)
        self.fcu_att_sub    = self.create_subscription(Imu, '/mavros/imu/data', self.cb_fcu_att, qos_profile_sensor_data)
        self.camera_imu_sub = self.create_subscription(Imu, '/rov_perception/camera/imu', self.cb_camera_imu, imu_qos)
        self.fcu_imu_sub    = self.create_subscription(Imu, '/mavros/imu/data_raw', self.cb_fcu_imu, imu_qos)
        self.slam_vel_sub   = self.create_subscription(TwistStamped, "/rov_perception/orb_slam3/velocity", self.cb_slam_vel, qos_profile_sensor_data)

        # ---------------- Publishers ----------------
        self.rc_override_pub = self.create_publisher(OverrideRCIn, "/mavros/rc/override", 10)

        self.slam_vel_pub = self.create_publisher(TwistStamped, "/rov_control/slam/velocity", 30)
        self.nu_B_hat_pub = self.create_publisher(TwistStamped, "/rov_control/ibvs/nu_B_hat", 30)
        self.pos_hat_pub  = self.create_publisher(PointStamped, "/rov_control/ibvs/pos_hat", 30)
        self.torque_pub   = self.create_publisher(WrenchStamped, "/rov_control/ibvs/torque", 30)

        self.ukf_data_pub = self.create_publisher(Float32MultiArray, "/rov_control/ibvs/ukf/data", 30)
        self.err_px_pub   = self.create_publisher(Float32MultiArray, "/rov_control/ibvs/error/px", 30)
        self.err_no_pub   = self.create_publisher(Float32MultiArray, "/rov_control/ibvs/error/no", 30)
        self.err_img_pub  = self.create_publisher(Float32MultiArray, "/rov_control/ibvs/error/img", 30)

        self.declare_state()
        self.current_pwm = [1500] * 18


        # ---------- Desired Tag Configuration ----------
        self.desired_pts, R = self.desired_corners(Z_DES=param.control.Z_DES, pitch_deg=param.control.PITCH_DES_DEG, yaw_deg=param.control.YAW_DES_DEG, roll_deg=param.control.ROLL_DES_DEG)
        self.desired_normal = R @ np.array([0.0, 0.0, 1.0])

        p0, p1 = self.desired_pts[3], self.desired_pts[2]
        self.desired_roll = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])
        self.desired_pitch = np.arctan2(-self.desired_normal[1], self.desired_normal[2])
        self.desired_yaw = np.arctan2(self.desired_normal[0], self.desired_normal[2])


        # ---------- UKF Parameter ----------
        self.N = 4 
        self.n_dim = 3 * self.N if self.matrix_3d else 2 * self.N
        self.n_cam = self.n_dim

        self.ukf_state = self.n_cam + 31

        self.pN_hat   = np.zeros((3,1))
        self.nu_B_hat = np.zeros((6,1))
        self.nu_C_hat = np.zeros((6,1))
        self.tau_ukf  = np.zeros((6,1))
        self.b_a_hat  = np.zeros((3,1))
        self.b_g_hat  = np.zeros((3,1))

        self.shared = param.Shared_State()
        self.geometry = param.IBVS_Build(N=self.N, matrix_3d=self.matrix_3d,)           

        if self.use_icam:
            self.estimator = UKF_Estimator_FCAM(
                shared      = self.shared,
                nx          = self.ukf_state,
                feature_dim = self.n_dim,
                N           = self.N,
                matrix_3d   = self.matrix_3d,
                stereo_cam  = self.use_stereo,
                use_fossen  = self.use_fossen,
                logger      = self.get_logger(),)
        else:
            self.estimator = UKF_Estimator_FC(
                shared      = self.shared,
                nx          = self.ukf_state,
                feature_dim = self.n_dim,
                N           = self.N,
                matrix_3d   = self.matrix_3d,
                stereo_cam  = self.use_stereo,
                use_fossen  = self.use_fossen,
                logger      = self.get_logger(),)            

        self.controller = IBVS_Controller(
            shared    = self.shared, 
            N         = self.N,
            matrix_3d = self.matrix_3d, 
            use_dls   = self.use_dls, 
            use_smc   = self.use_smc,)

    def stamp_to_sec(self, stamp):
        return (float(stamp.sec) + float(stamp.nanosec) * 1e-9)

    def get_node_time_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def declare_state(self):
        # ---------------------- System Flags ----------------------
        self.declare_parameter('matrix_3d',  True)
        self.declare_parameter('use_icam',   True)
        self.declare_parameter('use_dls',    True)
        self.declare_parameter('use_stereo', False)
        self.declare_parameter('use_fossen', False)
        self.declare_parameter('use_smc',    False)

        # self.matrix_3d    = self.get_parameter('matrix_3d').value
        # self.use_dls  = self.get_parameter('use_dls').value
        # self.use_stereo   = self.get_parameter('use_stereo').value
        # self.use_fossen   = self.get_parameter('use_fossen').value
        # self.use_smc      = self.get_parameter('use_smc').value

        self.matrix_3d: bool  = bool(self.get_parameter('matrix_3d').value)
        self.use_icam: bool   = bool(self.get_parameter('use_icam').value)
        self.use_dls: bool    = bool(self.get_parameter('use_dls').value)
        self.use_stereo: bool = bool(self.get_parameter('use_stereo').value)
        self.use_fossen: bool = bool(self.get_parameter('use_fossen').value)
        self.use_smc: bool    = bool(self.get_parameter('use_smc').value)

        self.use_camera_ukf = True
        self.tag_was_initialized = False
        self.reset_on_reacquire = False
        
        # ------------------------ Timestamps -----------------------
        self.last_tag_time = None
        self.last_ukf_time = None
        self.last_fcu_imu_time = None
        self.last_cam_imu_time = None

        self.last_fcu_imu_stamp = None
        self.last_cam_imu_stamp = None
        self.last_fcu_imu_rx = None
        self.last_cam_imu_rx = None
        self.last_control_wall_time = None

        self.attitude_time = None
        self.q_fcu_latest = None
        self.q_fcu_latest_time = None
        self.last_camera_time = None
        self.control_dt = None

        # -------------------------- Timers --------------------------
        self.camera_imu_fcu_timeshift = 0.0070266278004497695
        self.camera_imu_cam_timeshift = -0.0011277133958297952
        self.TAG_TIMEOUT = 0.5  # seconds
        self.create_timer(0.1, self.tag_watchdog)
        self.create_timer(1.0/25.0, self.publish_rc)

        # ------------------------- Variables ------------------------
        self.R_NB_latest = None
        self.detected_uv_left = None
        self.latest_distance_mean = None
        self.e_norm_left = None
        self.e_pixel_left = None
        self.last_camera_innovation = None

        self.get_logger().info(
            f"IBVS {'3D' if self.matrix_3d else '2D'} matrix framework "
            f"Control using {'SMC' if self.use_smc else 'PD'} "
            f"with {'DLS' if self.use_dls else 'Non-DLS'} "
            f"of {'Stereo' if self.use_stereo else 'non-stereo'} cam "
            f"with {'FCU-CAM' if self.use_icam else 'FCU'} UKF "
            f"using {'Fossen' if self.use_fossen else 'IMU'} model.")

    # =========================================================
    def reset_state(self):
        self.controller.reset()
        self.estimator.reset()

        self.shared.last_distance = None
        self.shared.camera_measurement_valid = False
        self.last_camera_innovation = None

        self.get_logger().info("IBVS State variables successfully reset.")

    # =========================================================
    def update_estimator(self):
        if self.use_icam:
            self.s_hat    = self.estimator.ukf_x[self.estimator.idx_s].copy()
            self.qN_hat   = self.estimator.ukf_x[self.estimator.idx_qN].copy()
            self.pN_hat   = self.estimator.ukf_x[self.estimator.idx_pN].copy()
            self.vB_hat   = self.estimator.ukf_x[self.estimator.idx_vB].copy()
            self.wB_hat   = self.estimator.ukf_x[self.estimator.idx_wB].copy()
            self.bo_hat   = self.estimator.ukf_x[self.estimator.idx_bo].copy()
            self.bg_F_hat = self.estimator.ukf_x[self.estimator.idx_bg_F].copy()
            self.aB_hat   = self.estimator.ukf_x[self.estimator.idx_aB].copy()
            self.ba_F_hat = self.estimator.ukf_x[self.estimator.idx_ba_F].copy()
            self.bg_C_hat = self.estimator.ukf_x[self.estimator.idx_bg_C].copy()
            self.ba_C_hat = self.estimator.ukf_x[self.estimator.idx_ba_C].copy()
        else :
            self.s_hat  = self.estimator.ukf_x[self.estimator.idx_s].copy()
            self.vB_hat = self.estimator.ukf_x[self.estimator.idx_vB].copy()
            self.wB_hat = self.estimator.ukf_x[self.estimator.idx_wB].copy()
            self.bo_hat = self.estimator.ukf_x[self.estimator.idx_bo].copy()
            self.bg_hat = self.estimator.ukf_x[self.estimator.idx_bg].copy()
            self.aB_hat = self.estimator.ukf_x[self.estimator.idx_aB].copy()
            self.ba_hat = self.estimator.ukf_x[self.estimator.idx_ba].copy()            
        
        self.nu_B_hat = np.concatenate([self.vB_hat, self.wB_hat]).reshape(6, 1)
        self.nu_C_hat = self.geometry.T_bc_0 @ self.nu_B_hat

    # =========================================================
    def cb_control(self, control_dt):
        if not self.shared.ukf_initialized or not self.shared.camera_measurement_valid or self.shared.last_distance is None:
            return

        if self.e_norm_left is None or self.e_pixel_left is None:
            return

        self.control_dt = control_dt

        distance_mean = self.latest_distance_mean
        tau, pwm = self.controller.compute_control( 
                feature_hat   = self.s_hat,
                last_distance = self.shared.last_distance,
                nu_B_hat      = self.nu_B_hat,
                e_pixel       = self.e_pixel_left,
                dt            = control_dt,
                tag_lost      = self.shared.tag_lost,)

        self.tau_ukf = np.asarray(tau, dtype=float).reshape(6,1)
        self.publish_torque(self.torque_pub, "body", self.get_clock().now().to_msg(), tau)

        pwm = self.controller.compute_force_pwm(tau)
        self.current_pwm = pwm
        
        self.log_debug(tau, self.nu_B_hat, pwm)

    # ========================================================= 
    def predict_to_time(self, t_msg):
        if self.last_ukf_time is None:
            self.last_ukf_time = t_msg
            self.current_sigma_pred = self.estimator.generate_sigma_points(self.estimator.ukf_x, self.estimator.ukf_P)
            return True

        dt = t_msg - self.last_ukf_time
        if dt < -0.05:
            self.get_logger().warn(f"Out-of-order measurement: {dt:.6f} s")
            return False

        if dt <= 1e-4:
            self.current_sigma_pred = self.estimator.generate_sigma_points(self.estimator.ukf_x, self.estimator.ukf_P)
            return True

        if dt > 0.2:
            self.get_logger().warn(f"Large timestamp gap ({dt:.4f} s); re-syncing UKF clock.")
            self.last_ukf_time = t_msg
            self.current_sigma_pred = self.estimator.generate_sigma_points(self.estimator.ukf_x, self.estimator.ukf_P)
            return True

        last_distance = self.shared.last_distance
        if last_distance is None:
            last_distance = getattr(self, 'prev_valid_distance', param.control.Z_DES)
        else:
            self.prev_valid_distance = last_distance

        x_pred, P_pred, sigma_pred = self.estimator.ukf_predict(self.estimator.ukf_x, self.estimator.ukf_P, dt, last_distance, self.tau_ukf)
        self.estimator.ukf_x = x_pred
        self.estimator.ukf_P = P_pred
        self.last_ukf_time = t_msg
        self.current_sigma_pred = sigma_pred
        return True
    
    # =========================================================
    def check_sensor_frequency(self, msg, sensor_name, last_stamp, expected_hz):
        t = self.stamp_to_sec(msg.header.stamp)

        if t <= 0.0:
            return last_stamp

        if last_stamp is None:
            return t
        
        dt = t - last_stamp
        if dt <= 0.0:
            self.get_logger().warn(f"{sensor_name}: Invalid message timestamp interval: {dt:.6f} s")
            return t
        
        measured_hz = 1.0 / dt
        if measured_hz < expected_hz:
            self.get_logger().warn(
                f"{sensor_name}: Sensor frequency below expected "
                f"{expected_hz} Hz: {measured_hz:.2f} Hz "
                f"(dt={dt:.6f} s)",
                throttle_duration_sec=1.0)

        return t


    # =========================================================
    def check_callback_frequency(self, sensor_name, last_rx, expected_hz):
        now = time.monotonic()
        if last_rx is None:
            return now

        dt = now - last_rx
        if dt <= 0.0:
            return now

        measured_hz = 1.0 / dt
        if measured_hz < expected_hz:
            self.get_logger().warn(
                f"{sensor_name}: Callback execution frequency below expected "
                f"{expected_hz} Hz: {measured_hz:.2f} Hz "
                f"(dt={dt:.6f} s)",
                throttle_duration_sec=1.0)

        return now

    # =========================================================
    def cb_camera_imu(self, msg):
        if not self.use_icam:
            return
        
        t = self.get_node_time_sec()
        if not self.shared.ukf_initialized:
            return

        self.last_cam_imu_stamp = self.check_sensor_frequency(
            msg, "Camera IMU", self.last_cam_imu_stamp,
            expected_hz=190.0)

        self.last_cam_imu_rx = self.check_callback_frequency(
            "Camera IMU", self.last_cam_imu_rx,
            expected_hz=190.0)

        accel_cam = np.array([msg.linear_acceleration.x, 
                              msg.linear_acceleration.y, 
                              msg.linear_acceleration.z], dtype=np.float64)
        gyro_cam  = np.array([msg.angular_velocity.x, 
                              msg.angular_velocity.y, 
                              msg.angular_velocity.z], dtype=np.float64)

        if not np.isfinite(accel_cam).all() or not np.isfinite(gyro_cam).all():
            self.get_logger().warn("Invalid camera IMU sample.")
            return

        R_BI = param.tf_frame.T_BI[:3, :3]
        
        accel_cam_B, gyro_cam_B = self.imu_R_to_B(R_BI, accel_cam, gyro_cam)
        z_cam_imu = np.concatenate([accel_cam_B, gyro_cam_B])

        if not self.predict_to_time(t):
            return
        
        sigma_cam = self.current_sigma_pred
        self.estimator.ukf_x, self.estimator.ukf_P, ICam_innovation, S_ICam, K_ICam, ICam_meas_residual = self.estimator.ukf_update_imu_cam(self.estimator.ukf_x, self.estimator.ukf_P, sigma_cam, z_cam_imu)

        self.update_estimator()
        self.publish_position(self.pos_hat_pub, "odom", msg.header.stamp, self.pN_hat)
        self.publish_twist(self.nu_B_hat_pub, "nu_B_hat", msg.header.stamp, self.vB_hat, self.wB_hat)
        self.ukf_logging(source="cam_imu", innovation=ICam_innovation, K=K_ICam, z=z_cam_imu)

        control_now = time.monotonic()
        if self.last_control_wall_time is None:
            self.last_control_wall_time = control_now
            return

        control_dt = control_now - self.last_control_wall_time
        self.last_control_wall_time = control_now
        self.cb_control(control_dt)

    # =========================================================
    def cb_fcu_imu(self, msg):
        t = self.get_node_time_sec()
        if not self.shared.ukf_initialized:
            return       

        self.last_fcu_imu_stamp = self.check_sensor_frequency(
            msg, "FCU IMU", self.last_fcu_imu_stamp,
            expected_hz=90.0)

        self.last_fcu_imu_rx = self.check_callback_frequency(
            "FCU IMU", self.last_fcu_imu_rx,
            expected_hz=90.0)

        accel_fcu = np.array([msg.linear_acceleration.x, 
                              msg.linear_acceleration.y, 
                              msg.linear_acceleration.z], dtype=np.float64)
        gyro_fcu  = np.array([msg.angular_velocity.x, 
                              msg.angular_velocity.y, 
                              msg.angular_velocity.z], dtype=np.float64)

        if not np.isfinite(accel_fcu).all() or not np.isfinite(gyro_fcu).all():
            self.get_logger().warn("Invalid FCU IMU sample.")
            return

        R_NB = self.R_NB_latest.copy()
        R_BF = param.tf_frame.T_BF[:3, :3]

        accel_fcu_B, gyro_fcu_B = self.imu_R_to_B(R_BF, accel_fcu, gyro_fcu)
        z_fcu_imu = np.concatenate([accel_fcu_B, gyro_fcu_B])

        if not self.predict_to_time(t):
            return

        sigma_fcu = self.current_sigma_pred
        self.estimator.ukf_x, self.estimator.ukf_P, fcu_innovation, S_fcu, K_fcu, _ = self.estimator.ukf_update_imu_fcu(self.estimator.ukf_x, self.estimator.ukf_P, sigma_fcu, z_fcu_imu, R_NB)

        self.update_estimator()
        self.ukf_logging(source="fcu_imu", innovation=fcu_innovation, K=K_fcu, z=z_fcu_imu)

    # =========================================================
    def cb_fcu_att(self, msg):
        if self.use_icam:
            t = self.get_node_time_sec()
            q_fcu = np.array([
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w], dtype=np.float64)

            q_fcu = self.estimator.quaternion._normalize_quaternion(q_fcu)

            if not np.isfinite(q_fcu).all():
                self.get_logger().warn("Invalid FCU quaternion received; ignoring.")
                return

            R_EF = self.quaternion_to_rotation(q_fcu)
            R_BF = param.tf_frame.T_BF[:3, :3]
            R_NB = param.tf_frame.R_NE @ R_EF @ R_BF.T

            q_NB = self.estimator.quaternion._rotmat_to_quat(R_NB)

            self.R_NB_latest = R_NB
            self.q_fcu_latest = q_NB
            self.attitude_time = t

            if not self.shared.ukf_initialized:
                return

            if not self.predict_to_time(t):
                return

            sigma_q = self.current_sigma_pred        
            self.estimator.ukf_x, self.estimator.ukf_P, q_innov, S_q, K_q, _ = self.estimator.ukf_update_attitude_fcu(self.estimator.ukf_x, self.estimator.ukf_P, sigma_q, q_NB)
            self.update_estimator()
            self.ukf_logging(source="fcu_q", innovation=q_innov, K=K_q, z=self.q_fcu_latest)

        else :
            R_EF = self.quaternion_to_rotation(msg.orientation)        
            R_BF = param.tf_frame.T_BF[:3, :3]

            self.R_NB_latest = param.tf_frame.R_NE @ R_EF @ R_BF.T 
            self.attitude_time = self.stamp_to_sec(msg.header.stamp)
    # =========================================================
    def cb_corners(self, msg):
        if self.detected_uv_left is None or len(msg.polygon.points) != self.N:
            return
        
        camera_time = self.stamp_to_sec(msg.header.stamp)
        camera_time_ukf = camera_time - self.camera_imu_fcu_timeshift

        if self.last_camera_time is None:
            camera_dt = 0.033
        else:
            camera_dt = camera_time_ukf - self.last_camera_time

        self.last_camera_time = camera_time_ukf
        self.last_camera_dt = camera_dt

        tag_reacquired = self.tag_was_initialized and self.shared.tag_lost
 
        self.last_tag_time = self.get_clock().now()
        self.shared.tag_lost = False

        result = self.compute_image_error_pixel(msg)
        if result is None:
            return

        distance_mean, e_pixel_img, e_pixel_left, e_norm_left, measurement_left = result

        z_cam = measurement_left.flatten()
        self.publish_error(e_pixel_left, e_norm_left, e_pixel_img)

        if not self.shared.ukf_initialized:
            if self.use_icam :
                q_N0 = getattr(self, "q_fcu_latest", None)
                self.estimator.initialize_ukf_from_camera(measurement_left, q_N0)
            else :
                self.estimator.initialize_ukf_from_camera(measurement_left)

            self.shared.ukf_initialized = True
            self.tag_was_initialized = True
            self.shared.camera_measurement_valid = True
            self.get_logger().info("UKF initialized from camera.")
            return

        if tag_reacquired:
            self.get_logger().warn("AprilTag REACQUIRED -> resetting UKF/controller state.")
            self.reset_state()
            if self.use_icam :
                q_N0 = getattr(self, "q_fcu_latest", None)
                self.estimator.initialize_ukf_from_camera(measurement_left, q_N0)
            else :
                self.estimator.initialize_ukf_from_camera(measurement_left)

            self.shared.ukf_initialized = True
            self.shared.camera_measurement_valid = True
            self.shared.tag_lost = False
            return

        t = self.get_node_time_sec()
        if not self.predict_to_time(t):
            return

        sigma_camera = self.current_sigma_pred
        self.estimator.ukf_x, self.estimator.ukf_P, cam_innovation, S_cam, K_cam, z_cam_mean = self.estimator.ukf_update_camera(self.estimator.ukf_x, self.estimator.ukf_P, sigma_camera, z_cam)

        self.update_estimator()
        self.ukf_logging(source="camera", innovation=cam_innovation, K=K_cam, z=z_cam)

        self.latest_distance_mean = distance_mean
        self.e_norm_left = e_norm_left.copy()
        self.e_pixel_left = e_pixel_left.copy()
        self.last_camera_innovation = cam_innovation.copy()
        self.shared.camera_measurement_valid = True

    # =========================================================
    def cb_slam_vel(self, msg):
        if msg is None:
            return
        
        slam_vel_flu = np.array([
            msg.twist.linear.x,
            msg.twist.linear.y,
            msg.twist.linear.z])

        slam_rot_flu = np.array([
            msg.twist.angular.x,
            msg.twist.angular.y,
            msg.twist.angular.z])

        slam_vel_ned = np.array([
             slam_vel_flu[0],
            -slam_vel_flu[1],
            -slam_vel_flu[2]])
        
        slam_rot_ned = np.array([
             slam_rot_flu[0],
            -slam_rot_flu[1],
            -slam_rot_flu[2]])

        self.publish_twist(self.slam_vel_pub, "slam_vel", msg.header.stamp, slam_vel_ned, slam_rot_ned)




    # =========================================================
    def desired_corners(self, Z_DES, pitch_deg=0.0, yaw_deg=0.0, roll_deg=0.0):
        half = param.camera.TAG_SIZE / 2.0

        corners = np.array([
            [-half,  half, 0],
            [ half,  half, 0],
            [ half, -half, 0],
            [-half, -half, 0]
        ], dtype=float)

        rx, ry, rz = np.deg2rad(pitch_deg), np.deg2rad(yaw_deg), np.deg2rad(roll_deg)

        Rx = np.array([[1,0,0],
                    [0,np.cos(rx),-np.sin(rx)],
                    [0,np.sin(rx), np.cos(rx)]])

        Ry = np.array([[ np.cos(ry),0,np.sin(ry)],
                    [0,1,0],
                    [-np.sin(ry),0,np.cos(ry)]])

        Rz = np.array([[np.cos(rz),-np.sin(rz),0],
                    [np.sin(rz), np.cos(rz),0],
                    [0,0,1]])

        # Rotate corners
        R = Rz @ Ry @ Rx
        corners = (R @ corners.T).T
        corners[:,2] += Z_DES

        # Perspective projection
        x = corners[:, 0] / corners[:,2]
        y = corners[:, 1] / corners[:,2]

        # Convert to pixels
        u = param.camera.FX * x + param.camera.CX
        v = param.camera.FY * y + param.camera.CY

        desired_pixels = np.column_stack((u, v))
        return desired_pixels, R

    # =========================================================
    def build_imu_measurement(self, msg):
        accel = np.array([
            msg.linear_acceleration.x,
            msg.linear_acceleration.y,
            msg.linear_acceleration.z
        ], dtype=np.float64)

        gyro = np.array([
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z
        ], dtype=np.float64)

        return np.hstack([accel, gyro])

    # =========================================================
    def imu_R_to_B(self, R, accel, gyro):
        accel  = np.asarray(accel , dtype=np.float64).reshape(3)
        gyro = np.asarray(gyro, dtype=np.float64).reshape(3)

        accel_B = R @ accel 
        gyro_B = R @ gyro

        return accel_B, gyro_B

    # =========================================================
    def cb_detection_left(self, msg):
        if len(msg.detections) == 0:
            self.detected_uv_left = None
            self.shared.last_distance = None
            return

        det = msg.detections[0]
        self.detected_uv_left = np.array([[c.x, c.y] for c in det.corners],dtype=np.float64)

    # =========================================================   
    def pixel_to_norm(self, u, v):
        x = (u - param.camera.CX)/ param.camera.FX
        y = (v - param.camera.CY)/ param.camera.FY

        return x, y
    
    # =========================================================
    def compute_image_error_pixel(self, msg):
        e_pixel_left = []
        e_norm_left = []
        measurement_left = []
        depth = []
        e_pixel_img = []

        pts = np.array([[p.x, p.y, p.z] for p in msg.polygon.points])
        for i in range(4):
            u_l, v_l = self.detected_uv_left[i]
            Z = pts[i, 2]
            if not np.isfinite(Z) or Z <= 0 or Z < 1e-4:
                return None

            x_l, y_l = self.pixel_to_norm(u_l, v_l)
            depth.append(Z)

            ud_l, vd_l = self.desired_pts[i]
            xd_l, yd_l = self.pixel_to_norm(ud_l, vd_l)
            e_pixel_img.extend([u_l - ud_l, v_l - vd_l])

            if self.matrix_3d:
                measurement_left.extend([u_l, v_l, Z])
                e_pixel_left.extend([u_l - ud_l, v_l - vd_l, Z - param.control.Z_DES])
                e_norm_left.extend([x_l - xd_l, y_l - yd_l, Z - param.control.Z_DES])

            elif not self.matrix_3d:
                measurement_left.extend([u_l, v_l])
                e_pixel_left.extend([u_l - ud_l, v_l - vd_l])
                e_norm_left.extend([x_l - xd_l, y_l - yd_l])

        distance = np.asarray(depth, dtype=np.float64).reshape(4, 1)
        distance_mean = float(np.mean(depth))

        e_pixel_left = np.asarray(e_pixel_left).reshape(-1, 1)
        e_norm_left = np.asarray(e_norm_left).reshape(-1, 1)
        measurement_left = np.asarray(measurement_left,dtype=np.float64).reshape(-1, 1)    

        e_pixel_img = np.asarray(e_pixel_img).reshape(-1, 1)        
        self.shared.last_distance = distance.copy()

        return (distance_mean, e_pixel_img, e_pixel_left, e_norm_left, measurement_left)

    # =========================================================
    def quaternion_to_rotation(self, q):
        if hasattr(q, 'x'):
            x = q.x
            y = q.y
            z = q.z
            w = q.w
        else:
            q = np.asarray(q, dtype=np.float64).reshape(4)
            x, y, z, w = q

        q = np.array([x, y, z, w], dtype=np.float64)

        n = np.linalg.norm(q)
        if not np.isfinite(n) or n < 1e-12:
            raise ValueError("Invalid quaternion.")

        x, y, z, w = q / n

        R = np.array([
            [1.0 - 2.0*(y*y + z*z), 2.0*(x*y - z*w),       2.0*(x*z + y*w)],
            [2.0*(x*y + z*w),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z - x*w)],
            [2.0*(x*z - y*w),       2.0*(y*z + x*w),       1.0 - 2.0*(x*x + y*y)]
        ], dtype=np.float64)

        return R
    
    # =========================================================
    def quaternion_to_euler(self, q):
        x, y, z, w = q.x, q.y, q.z, q.w

        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1.0:
            pitch = np.copysign(np.pi / 2.0, sinp)
        else:
            pitch = np.arcsin(sinp)

        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    # =========================================================
    def publish_twist(self, pub, frame, stamp, linear, angular):
        msg = TwistStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame

        msg.twist.linear.x = float(linear[0])
        msg.twist.linear.y = float(linear[1])
        msg.twist.linear.z = float(linear[2])
        msg.twist.angular.x = float(angular[0])
        msg.twist.angular.y = float(angular[1])
        msg.twist.angular.z = float(angular[2])

        pub.publish(msg)

    # =========================================================
    def publish_torque(self, pub, frame, stamp, tau):
        msg = WrenchStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame

        tau = tau.flatten()

        msg.wrench.force.x = float(tau[0])
        msg.wrench.force.y = float(tau[1])
        msg.wrench.force.z = float(tau[2])
        msg.wrench.torque.x = float(tau[3])
        msg.wrench.torque.y = float(tau[4])
        msg.wrench.torque.z = float(tau[5])

        pub.publish(msg)

    # =========================================================
    def publish_position(self, pub, frame, stamp, pos):
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = frame

        pos = np.asarray(pos, dtype=float).reshape(-1)
        msg.point.x = float(pos[0])
        msg.point.y = float(pos[1])
        msg.point.z = float(pos[2])

        pub.publish(msg)
        
    # =========================================================
    def ukf_logging(self, source, innovation, K, z, x_prior=None):
        innovation = np.asarray(innovation, dtype=np.float64).reshape(-1)
        K = np.asarray(K, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64).reshape(-1)

        source_map = {"fcu_imu": 0.0, "cam_imu": 1.0, "camera": 2.0, "fcu_q": 3.0}
        source_id = source_map.get(source, -1.0)

        innovation_norm = np.linalg.norm(innovation)
        gain_norm = np.linalg.norm(K, ord="fro")

        state_correction = K @ innovation
        state_correction_norm = np.linalg.norm(state_correction)

        measurement_norm = np.linalg.norm(z)

        msg = Float32MultiArray()
        msg.data = [
            float(source_id),
            float(innovation_norm),
            float(gain_norm),
            float(state_correction_norm),
            float(measurement_norm),
        ]

        self.ukf_data_pub.publish(msg)

        self.get_logger().info(
            f"[UKF-{source.upper()}] "
            f"innov={innovation_norm:.5e} | "
            f"||K||={gain_norm:.5e} | "
            f"||K*innov||={state_correction_norm:.5e} | ",
            throttle_duration_sec=1.0
        )

    # =========================================================
    def log_debug(self, tau=None, nu_hat=None, pwm=None):
        nu_hat = np.asarray(nu_hat, dtype=np.float64).reshape(-1)
        tau = np.asarray(tau, dtype=np.float64).reshape(-1)
        pwm = np.asarray(pwm, dtype=np.float64).reshape(-1)
        
        if nu_hat is not None:
            nu_hat = np.asarray(nu_hat, dtype=np.float64).reshape(-1)
            self.get_logger().info(
                f"Surge = {nu_hat[0]:.2f} m/s|"
                f"Sway = {nu_hat[1]:.2f} m/s|"
                f"Heave = {nu_hat[2]:.2f} m/s|"
                f"Roll = {nu_hat[3]:.2f} m/s|"
                f"Pitch = {nu_hat[4]:.2f} m/s|"
                f"Yaw = {nu_hat[5]:.2f} m/s|",
                throttle_duration_sec=1.0)
            
        if tau is not None:
            tau = np.asarray(tau, dtype=np.float64).reshape(-1)
            self.get_logger().info(
                f"Surge = {tau[0]:.2f} N|"
                f"Sway = {tau[1]:.2f} N|"
                f"Heave = {tau[2]:.2f} N|"
                f"Roll = {tau[3]:.2f} N|"
                f"Pitch = {tau[4]:.2f} N|"
                f"Yaw = {tau[5]:.2f} N",
                throttle_duration_sec=1.0)
        
        if pwm is not None:
            pwm = np.asarray(pwm, dtype=np.float64).reshape(-1)
            self.get_logger().info(
                f"Surge={pwm[4]} |"
                f"Sway={pwm[5]} |"
                f"Heave={pwm[2]} |"
                f"Roll={pwm[1]} |"
                f"Pitch={pwm[0]} |"
                f"Yaw={pwm[3]}",
                throttle_duration_sec=1.0)

    # =========================================================
    def publish_rc(self):
        rc_msg = OverrideRCIn()
        # rc_msg.channels = [int(c) for c in self.current_pwm]
        rc_msg.channels = list(map(int, self.current_pwm))
        self.rc_override_pub.publish(rc_msg)

    # =========================================================
    def publish_error(self, e_pixel, e_norm, e_img):
        err_px_msg = Float32MultiArray()
        err_px_msg.data = e_pixel.astype(np.float32).ravel().tolist()
        self.err_px_pub.publish(err_px_msg)

        err_no_msg = Float32MultiArray()
        err_no_msg.data = e_norm.astype(np.float32).ravel().tolist()
        self.err_no_pub.publish(err_no_msg)

        err_img_msg = Float32MultiArray()
        err_img_msg.data = e_img.astype(np.float32).ravel().tolist()
        self.err_img_pub.publish(err_img_msg)
        
    # =========================================================
    def tag_watchdog(self):
        if self.last_tag_time is None:
            return

        dt = (self.get_clock().now() - self.last_tag_time).nanoseconds * 1e-9

        if dt > self.TAG_TIMEOUT:
            if not self.shared.tag_lost:
                self.shared.tag_lost = True
                self.shared.camera_measurement_valid = False
                self.get_logger().warn("AprilTag LOST")
            
            # Only reset to neutral IF the tag is actually lost
            self.current_pwm = [1500] * 18
            # self.current_pwm[2] = 1500 + 100
            # self.current_pwm[5] = 1500 - 30

# =============================================================
def main():
    rclpy.init()
    node = IBVSRCController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
