import os
from datetime import datetime

import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import TwistStamped
from mavros_msgs.msg import OverrideRCIn, State
from sensor_msgs.msg import Imu


AXES = ["surge", "sway", "heave", "roll", "pitch", "yaw"]

# NED body quantity used to judge each axis
SIGNALS = {
    "velocity": {"surge": "vel_x", "sway": "vel_y", "heave": "vel_z",
                 "roll": "gyro_x", "pitch": "gyro_y", "yaw": "gyro_z"},
    "accel": {"surge": "accel_x", "sway": "accel_y", "heave": "accel_z",
              "roll": "gyro_x", "pitch": "gyro_y", "yaw": "gyro_z"},
}

DEFAULT_CHANNEL = {"surge": 5, "sway": 6, "heave": 3, "roll": 2, "pitch": 1, "yaw": 4}

GRAVITY = 9.80665


def quaternion_to_rotation(x, y, z, w):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


EXPECTED_SIGN = {"surge": 1, "sway": 1, "heave": -1, "roll": 1, "pitch": 1, "yaw": 1}


class RcSignTest(Node):
    def __init__(self):
        super().__init__("rc_sign_test")

        self.declare_parameter("topics.rc_override", "/mavros/rc/override")
        self.declare_parameter("topics.state", "/mavros/state")
        self.declare_parameter("topics.imu", "/mavros/imu/data")
        self.declare_parameter("topics.velocity_body", "/mavros/local_position/velocity_body")

        for axis in AXES:
            self.declare_parameter(f"rc.channel.{axis}", DEFAULT_CHANNEL[axis])
        self.declare_parameter("rc.neutral", 1500)

        self.declare_parameter("test.axes", AXES)
        self.declare_parameter("test.pwm_offset", 100)
        self.declare_parameter("test.pulse_duration", 1.0)
        self.declare_parameter("test.settle_duration", 0.5)
        self.declare_parameter("test.rest_duration", 3.0)
        self.declare_parameter("test.repeats", 2)
        self.declare_parameter("test.required_mode", "MANUAL")
        self.declare_parameter("test.min_snr", 3.0)
        self.declare_parameter("test.rate", 25.0)
        self.declare_parameter("test.linear_signal", "velocity")

        self.declare_parameter("output.dir", "~/.ros")
        self.declare_parameter("output.file", "rc_axis_sign.yaml")

        self.channel = {axis: self.get_parameter(f"rc.channel.{axis}").value for axis in AXES}
        self.neutral = self.get_parameter("rc.neutral").value
        self.axes = list(self.get_parameter("test.axes").value)
        self.pwm_offset = self.get_parameter("test.pwm_offset").value
        self.pulse_duration = self.get_parameter("test.pulse_duration").value
        self.settle_duration = self.get_parameter("test.settle_duration").value
        self.rest_duration = self.get_parameter("test.rest_duration").value
        self.repeats = self.get_parameter("test.repeats").value
        self.required_mode = self.get_parameter("test.required_mode").value
        self.min_snr = self.get_parameter("test.min_snr").value
        rate = self.get_parameter("test.rate").value
        linear_signal = self.get_parameter("test.linear_signal").value
        if linear_signal not in SIGNALS:
            raise ValueError(f"test.linear_signal must be one of {list(SIGNALS)}")
        self.signal_of_axis = SIGNALS[linear_signal]

        for axis in self.axes:
            if axis not in AXES:
                raise ValueError(f"Unknown axis '{axis}', use one of {AXES}")

        self.rc_pub = self.create_publisher(
            OverrideRCIn, self.get_parameter("topics.rc_override").value, 10)
        self.create_subscription(
            State, self.get_parameter("topics.state").value, self.cb_state, 10)
        self.create_subscription(
            Imu, self.get_parameter("topics.imu").value, self.cb_imu, qos_profile_sensor_data)
        self.create_subscription(
            TwistStamped, self.get_parameter("topics.velocity_body").value, self.cb_velocity,
            qos_profile_sensor_data)

        self.armed = False
        self.mode = ""
        self.latest = {"accel_x": None, "accel_y": None, "accel_z": None,
                       "vel_x": None, "vel_y": None, "vel_z": None,
                       "gyro_x": None, "gyro_y": None, "gyro_z": None}
        self.samples = []

        self.plan = self.build_plan()
        self.step_index = -1
        self.step_start = None
        self.finished = False
        self.results = {axis: [] for axis in self.axes}

        self.timer = self.create_timer(1.0 / rate, self.tick)

        self.get_logger().info(
            f"RC sign test ready. Arm the vehicle in {self.required_mode} with it in open water. "
            f"Axes: {self.axes}, offset ±{self.pwm_offset} PWM, "
            f"{self.pulse_duration:.1f} s pulses, {self.repeats} repeats.")

    def build_plan(self):
        plan = []
        for axis in self.axes:
            for _ in range(self.repeats):
                for direction in (+1, -1):
                    plan.append({"axis": axis, "direction": 0, "duration": self.rest_duration,
                                 "role": "baseline"})
                    plan.append({"axis": axis, "direction": direction, "duration": self.pulse_duration,
                                 "role": "pulse"})
                    plan.append({"axis": axis, "direction": 0, "duration": self.settle_duration,
                                 "role": "settle"})
        plan.append({"axis": None, "direction": 0, "duration": self.rest_duration, "role": "end"})
        return plan

    def cb_state(self, msg):
        self.armed = msg.armed
        self.mode = msg.mode

    def cb_imu(self, msg):
        # The accelerometer also sees gravity, and a thruster pulse tilts the ROV,
        # so remove gravity using the attitude before judging linear motion.
        q = msg.orientation
        R_world_body = quaternion_to_rotation(q.x, q.y, q.z, q.w)
        gravity_body = R_world_body.T @ np.array([0.0, 0.0, -GRAVITY])
        specific_force = np.array([msg.linear_acceleration.x,
                                   msg.linear_acceleration.y,
                                   msg.linear_acceleration.z])
        accel = specific_force + gravity_body

        # ROS imu is FLU, the controller works in NED body
        self.latest["accel_x"] = accel[0]
        self.latest["accel_y"] = -accel[1]
        self.latest["accel_z"] = -accel[2]
        self.latest["gyro_x"] = msg.angular_velocity.x
        self.latest["gyro_y"] = -msg.angular_velocity.y
        self.latest["gyro_z"] = -msg.angular_velocity.z

    def cb_velocity(self, msg):
        # velocity_body is FLU as well
        self.latest["vel_x"] = msg.twist.linear.x
        self.latest["vel_y"] = -msg.twist.linear.y
        self.latest["vel_z"] = -msg.twist.linear.z

    def sensors_ready(self):
        needed = set(self.signal_of_axis[axis] for axis in self.axes)
        return all(self.latest[name] is not None for name in needed)

    def tick(self):
        if self.finished:
            return

        if not self.sensors_ready():
            missing = [name for name in set(self.signal_of_axis[axis] for axis in self.axes)
                       if self.latest[name] is None]
            self.get_logger().info(f"Waiting for {missing} ...", throttle_duration_sec=2.0)
            return

        vehicle_ok = self.armed and self.mode == self.required_mode
        if self.step_index < 0:
            if vehicle_ok:
                self.start_step(0)
            else:
                self.get_logger().info(
                    f"Waiting for armed + {self.required_mode} (now armed={self.armed}, mode={self.mode})",
                    throttle_duration_sec=2.0)
            return

        if not vehicle_ok:
            self.get_logger().error(
                f"Vehicle left armed {self.required_mode} (armed={self.armed}, mode={self.mode}), aborting.")
            self.release()
            self.finished = True
            return

        now = self.now_sec()
        step = self.plan[self.step_index]
        self.samples.append((now, dict(self.latest)))

        if now - self.step_start >= step["duration"]:
            self.finish_step(step)
            if self.step_index + 1 >= len(self.plan):
                self.release()
                self.write_result()
                self.finished = True
                return
            self.start_step(self.step_index + 1)

        self.publish_rc(self.plan[self.step_index])

    def start_step(self, index):
        self.step_index = index
        self.step_start = self.now_sec()
        self.samples = []
        step = self.plan[index]
        if step["role"] == "pulse":
            sign = "+" if step["direction"] > 0 else "-"
            self.get_logger().info(f"{step['axis']}: pulse {sign}{self.pwm_offset} PWM")

    def finish_step(self, step):
        if step["axis"] is None:
            return
        signal = self.signal_of_axis[step["axis"]]
        values = np.array([sample[signal] for _, sample in self.samples], dtype=float)
        if len(values) == 0:
            return

        if step["role"] == "baseline":
            tail = values[len(values) // 2:]
            self.baseline_mean = float(np.mean(tail))
            self.baseline_std = float(np.std(tail))
        elif step["role"] == "pulse":
            self.pulse_values = values
            self.pulse_direction = step["direction"]
        elif step["role"] == "settle":
            if signal.startswith("accel"):
                # drag decelerates the ROV after the pulse, so only the pulse itself counts
                values = self.pulse_values
            else:
                values = np.concatenate([self.pulse_values, values])
            response = float(np.mean(values) - self.baseline_mean)
            self.results[step["axis"]].append(
                {"direction": self.pulse_direction, "response": response, "noise": self.baseline_std})

    def publish_rc(self, step):
        channels = [OverrideRCIn.CHAN_NOCHANGE] * 18
        for axis in AXES:
            channels[self.channel[axis] - 1] = self.neutral
        if step["axis"] is not None and step["direction"] != 0:
            channels[self.channel[step["axis"]] - 1] = self.neutral + step["direction"] * self.pwm_offset

        msg = OverrideRCIn()
        msg.channels = channels
        self.rc_pub.publish(msg)

    def release(self):
        channels = [OverrideRCIn.CHAN_NOCHANGE] * 18
        for axis in AXES:
            channels[self.channel[axis] - 1] = OverrideRCIn.CHAN_RELEASE
        msg = OverrideRCIn()
        msg.channels = channels
        for _ in range(3):
            self.rc_pub.publish(msg)

    def compute_signs(self):
        summary = {}
        for axis in AXES:
            runs = self.results.get(axis, [])
            if not runs:
                continue
            plus = [run["response"] for run in runs if run["direction"] > 0]
            minus = [run["response"] for run in runs if run["direction"] < 0]
            noise = np.mean([run["noise"] for run in runs])
            difference = float(np.mean(plus) - np.mean(minus))
            snr = abs(difference) / max(noise, 1e-6)
            summary[axis] = {
                "plus": float(np.mean(plus)),
                "minus": float(np.mean(minus)),
                "difference": difference,
                "snr": float(snr),
                "sign": 1 if difference > 0 else -1,
                "trusted": snr >= self.min_snr,
            }
        return summary

    def write_result(self):
        summary = self.compute_signs()

        axis_sign = []
        for axis in AXES:
            if axis in summary:
                axis_sign.append(summary[axis]["sign"])
            else:
                axis_sign.append(EXPECTED_SIGN[axis])

        lines = [f"# rc_sign_test {datetime.now().isoformat(timespec='seconds')}",
                 f"# mode {self.required_mode}, offset {self.pwm_offset} PWM, "
                 f"pulse {self.pulse_duration} s, repeats {self.repeats}",
                 "# axis    signal     +pulse      -pulse      diff        snr     sign"]
        for axis in AXES:
            if axis not in summary:
                lines.append(f"# {axis:8s} not tested")
                continue
            s = summary[axis]
            flag = "" if s["trusted"] else "  WEAK, repeat this axis"
            lines.append(
                f"# {axis:8s} {self.signal_of_axis[axis]:9s} {s['plus']:+.4f}    {s['minus']:+.4f}    "
                f"{s['difference']:+.4f}    {s['snr']:6.1f}  {s['sign']:+d}{flag}")

        untested = [axis for axis in AXES if axis not in summary]
        if untested:
            lines.append(f"# {untested} not tested, their sign is the expected one from the UDIN mixer")
        values = ", ".join(str(sign) for sign in axis_sign)
        lines += ["/**:",
                  "  ros__parameters:",
                  "    rc:",
                  f"      axis_sign: [{values}]",
                  ""]

        out_dir = os.path.expanduser(self.get_parameter("output.dir").value)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, self.get_parameter("output.file").value)
        with open(out_path, "w") as f:
            f.write("\n".join(lines))

        for line in lines:
            self.get_logger().info(line)
        self.get_logger().info(f"Written to {out_path}. RC channels released.")

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9
