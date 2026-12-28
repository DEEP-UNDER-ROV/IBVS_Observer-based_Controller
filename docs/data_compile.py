#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

uv_file       = r"/home/schw4rzeliste/rov_ws/data/final_compiled_dataset.csv"
error_px_file = r"/home/schw4rzeliste/rov_ws/data/ibvs_error_img.csv"
nu_hat_file   = r"/home/schw4rzeliste/rov_ws/data/ibvs_nu_B_hat.csv"
torque_file   = r"/home/schw4rzeliste/rov_ws/data/ibvs_torque.csv"
pwm_file      = r"/home/schw4rzeliste/rov_ws/data/mavros_rc_override.csv"
pos_hat_file  = r"/home/schw4rzeliste/rov_ws/data/ibvs_pos_hat.csv"


uv      = pd.read_csv(uv_file)
err_px  = pd.read_csv(error_px_file)
nu_hat  = pd.read_csv(nu_hat_file)
torque  = pd.read_csv(torque_file)
pwm     = pd.read_csv(pwm_file)
pos_hat = pd.read_csv(pos_hat_file)

start_time = 12.0
end_time = 42.0

fs = 10.0  # Hz

uv = uv[(uv["time"] >= start_time) & (uv["time"] <= end_time)].reset_index(drop=True)
err_px = err_px[(err_px["time"] >= start_time) & (err_px["time"] <= end_time)].reset_index(drop=True)
nu_hat = nu_hat[(nu_hat["time"] >= start_time) & (nu_hat["time"] <= end_time)].reset_index(drop=True)
torque = torque[(torque["time"] >= start_time) & (torque["time"] <= end_time)].reset_index(drop=True)
pwm = pwm[(pwm["time"] >= start_time) & (pwm["time"] <= end_time)].reset_index(drop=True)
pos_hat = pos_hat[(pos_hat["time"] >= start_time) & (pos_hat["time"] <= end_time)].reset_index(drop=True)

t0 = start_time

t_uv = uv["time"].to_numpy() - t0
t_err_px = err_px["time"].to_numpy() - t0
t_nu_hat = nu_hat["time"].to_numpy() - t0
t_torque = torque["time"].to_numpy() - t0
t_pwm = pwm["time"].to_numpy() - t0
t_pos_hat = pos_hat["time"].to_numpy() - t0

uv      = uv.sort_values("time").reset_index(drop=True)
err_px  = err_px.sort_values("time").reset_index(drop=True)
nu_hat  = nu_hat.sort_values("time").reset_index(drop=True)
torque  = torque.sort_values("time").reset_index(drop=True)
pwm     = pwm.sort_values("time").reset_index(drop=True)
pos_hat = pos_hat.sort_values("time").reset_index(drop=True)

t0 = min(
    uv["time"].iloc[0],
    err_px["time"].iloc[0],
    nu_hat["time"].iloc[0],
    torque["time"].iloc[0],
    pwm["time"].iloc[0],
    pos_hat["time"].iloc[0],
)

t_uv      = uv["time"].to_numpy() - t0
t_err_px  = err_px["time"].to_numpy() - t0
t_nu_hat  = nu_hat["time"].to_numpy() - t0
t_torque  = torque["time"].to_numpy() - t0
t_pwm     = pwm["time"].to_numpy() - t0
t_pos_hat = pos_hat["time"].to_numpy() - t0

plt.rcParams.update({
    'font.size': 12,
    'axes.titlesize': 15,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 8
})

# ==============================
# 1. CORNER TRAJECTORIES
# ==============================

fig_corners, ax1 = plt.subplots(figsize=(10,6))

ax1.plot(uv["u0"], uv["v0"], label="corner0")
ax1.plot(uv["u1"], uv["v1"], label="corner1")
ax1.plot(uv["u2"], uv["v2"], label="corner2")
ax1.plot(uv["u3"], uv["v3"], label="corner3")

# desired rectangle
desired_x = [uv["u0_d"][0], uv["u1_d"][0], uv["u2_d"][0], uv["u3_d"][0], uv["u0_d"][0]]
desired_y = [uv["v0_d"][0], uv["v1_d"][0], uv["v2_d"][0], uv["v3_d"][0], uv["v0_d"][0]]

# initial points
ax1.scatter(uv["u0"].iloc[0], uv["v0"].iloc[0], marker='o', color='yellow', s=150, label="Initial point", zorder=5)
ax1.scatter(uv["u1"].iloc[0], uv["v1"].iloc[0], marker='o', color='yellow', s=150, zorder=5)
ax1.scatter(uv["u2"].iloc[0], uv["v2"].iloc[0], marker='o', color='yellow', s=150, zorder=5)
ax1.scatter(uv["u3"].iloc[0], uv["v3"].iloc[0], marker='o', color='yellow', s=150, zorder=5)

# end points
ax1.scatter(uv["u0"].iloc[-1], uv["v0"].iloc[-1], marker='o', color='black', s=150, label="Final point", zorder=5)
ax1.scatter(uv["u1"].iloc[-1], uv["v1"].iloc[-1], marker='o', color='black', s=150, zorder=5)
ax1.scatter(uv["u2"].iloc[-1], uv["v2"].iloc[-1], marker='o', color='black', s=150, zorder=5)
ax1.scatter(uv["u3"].iloc[-1], uv["v3"].iloc[-1], marker='o', color='black', s=150, zorder=5)

ax1.plot(desired_x, desired_y, color='red', linestyle='--', linewidth=2, zorder=5)

ax1.set_xlim([125, 700])
ax1.set_ylim([470, 155])
ax1.invert_yaxis()
ax1.set_aspect('equal')
ax1.set_xlabel("u (pixels)")
ax1.set_ylabel("v (pixels)")
ax1.set_title("Image Feature Trajectories")
ax1.legend(ncol=2)


# ==============================
# 2. DEPTH TRAJECTORIES
# ==============================

fig_depth, ax2 = plt.subplots(figsize=(10,6))

for i in range(4):
    ax2.plot(t_uv, uv[f"z{i}"], label=f"z{i}")

if "z0_d" in uv.columns:
    ax2.axhline(uv["z0_d"][0], linestyle="--", label="Z desired")

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Depth (m)")
ax2.set_title("Depth Trajectories")
ax2.legend()

# ==============================
# 3. FEATURE ERROR (Pixels)
# ==============================

fig_error, ax3 = plt.subplots(figsize=(10,6))

for col in err_px.columns:
    if col != "time":
        ax3.plot(t_err_px, err_px[col], label=col)

ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Pixel Error")
ax3.set_title("IBVS Pixel Error")
ax3.legend(ncol=2)

# ==============================
# 4. Estimated Velocity (nu_hat)
# ==============================

fig_nu, ax4 = plt.subplots(figsize=(10,6))

for col in nu_hat.columns:
    if col != "time":
        ax4.plot(t_nu_hat, nu_hat[col], label=col)

ax4.set_xlabel("Time (s)")
ax4.set_ylabel("Velocity")
ax4.set_title("Estimated Body Velocity ($\\mathbf{\\hat{\\nu}}_B$)")
ax4.legend(ncol=2)

# ==============================
# 5. Control Torque
# ==============================

fig_torque, ax5 = plt.subplots(figsize=(10,6))

for col in torque.columns:
    if col != "time":
        ax5.plot(t_torque, torque[col], label=col)

ax5.set_xlabel("Time (s)")
ax5.set_ylabel("Torque")
ax5.set_title("IBVS Control $\\boldsymbol{\\tau}$")
ax5.legend(ncol=2)

# ==============================
# 6. PWM OUTPUT
# ==============================

fig_pwm, ax6 = plt.subplots(figsize=(10,6))

for col in pwm.columns:
    if col != "time":
        ax6.plot(t_pwm, pwm[col], label=col)

ax6.set_xlabel("Time (s)")
ax6.set_ylabel("PWM")
ax6.set_title("Thruster PWM Outputs")
ax6.legend(ncol=2)

# ============================================================
# 7. Estimated Position (pos_hat) - 3D
# ============================================================

fig_pos_3d = plt.figure(figsize=(10, 8))
ax_pos = fig_pos_3d.add_subplot(111, projection="3d")

ax_pos.plot(
    pos_hat["point_x"],
    pos_hat["point_y"],
    pos_hat["point_z"],
    linewidth=2,
    label=r"$\hat{\mathbf{p}}$")

# Initial position
ax_pos.scatter(
    pos_hat["point_x"].iloc[0],
    pos_hat["point_y"].iloc[0],
    pos_hat["point_z"].iloc[0],
    marker="o",
    s=150,
    label="Initial position")

# Final position
ax_pos.scatter(
    pos_hat["point_x"].iloc[-1],
    pos_hat["point_y"].iloc[-1],
    pos_hat["point_z"].iloc[-1],
    marker="o",
    s=150,
    label="Final position")

ax_pos.set_xlabel("X (m)")
ax_pos.set_ylabel("Y (m)")
ax_pos.set_zlabel("Z (m)")
ax_pos.set_title("Estimated Position Trajectory ($\\hat{\\mathbf{p}}$)")
ax_pos.legend()

plt.tight_layout()


fig_corners.savefig("ibvs_corner_trajectory.png", dpi=400, bbox_inches="tight")
fig_depth.savefig("ibvs_depth_trajectory.png", dpi=400, bbox_inches="tight")
fig_error.savefig("ibvs_pixel_error.png", dpi=400, bbox_inches="tight")
fig_nu.savefig("ibvs_nu_hat.png", dpi=400, bbox_inches="tight")
fig_torque.savefig("ibvs_torque.png", dpi=400, bbox_inches="tight")
fig_pwm.savefig("ibvs_pwm.png", dpi=400, bbox_inches="tight")
fig_pos_3d.savefig("ibvs_pos_hat_3d.png",dpi=400,bbox_inches="tight")

plt.show()