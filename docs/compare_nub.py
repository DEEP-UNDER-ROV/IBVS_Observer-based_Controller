import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# FILE PATHS & CONFIGURATION
# ==========================================
uv_file       = r"/home/schw4rzeliste/rov_ws/datafinal_compiled_dataset.csv"
error_px_file = r"/home/schw4rzeliste/rov_ws/dataibvs_error_img.csv"

# Define N velocity estimation files here with custom labels and line styles
nu_hat_files_config = [
    {"file": r"/home/schw4rzeliste/rov_ws/dataibvs_nu_B_hat1.csv",
     "label": r"PD Control $\hat{\boldsymbol{\nu}}_B$",
     "linestyle": "-",},

    {"file": r"/home/schw4rzeliste/rov_ws/dataibvs_nu_B_hat2.csv",
     "label": r"SMC $\hat{\boldsymbol{\nu}}_B$",
     "linestyle": "--",},

    {"file": r"/home/schw4rzeliste/rov_ws/dataibvs_nu_B_hat3.csv",
     "label": r"SMC_1 $\hat{\boldsymbol{\nu}}_B$",
     "linestyle": "-.",},

    # {"file": r"/home/schw4rzeliste/rov_ws/dataibvs_nu_B_hat4.csv",
    #  "label": r"IBVS-UKF FCU-CAM IMU Fossen $\hat{\boldsymbol{\nu}}_B$",
    #  "linestyle": ":",},
]

start_time = 0.0
end_time = 1000.0
fs = 10.0  # Hz

# ==========================================
# LOAD & FILTER DATASETS
# ==========================================
uv     = pd.read_csv(uv_file)
err_px = pd.read_csv(error_px_file)

uv     = uv[(uv["time"] >= start_time) & (uv["time"] <= end_time)].sort_values("time").reset_index(drop=True)
err_px = err_px[(err_px["time"] >= start_time) & (err_px["time"] <= end_time)].sort_values("time").reset_index(drop=True)

# Dynamically load and filter all N velocity estimation files
nu_hat_datasets = []
all_start_times = [uv["time"].iloc[0], err_px["time"].iloc[0]]

for config in nu_hat_files_config:
    df = pd.read_csv(config["file"])
    df = df[(df["time"] >= start_time) & (df["time"] <= end_time)].sort_values("time").reset_index(drop=True)
    
    all_start_times.append(df["time"].iloc[0])
    
    nu_hat_datasets.append({
        "df": df,
        "label": config["label"],
        "linestyle": config.get("linestyle", "-")
    })

# Common zero-time alignment
t0 = min(all_start_times)

t_uv     = uv["time"].to_numpy() - t0
t_err_px = err_px["time"].to_numpy() - t0

for dataset in nu_hat_datasets:
    dataset["t"] = dataset["df"]["time"].to_numpy() - t0

# ==========================================
# PLOT FORMATTING
# ==========================================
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

corner_indices = [col[1:] for col in uv.columns if col.startswith('u') and not col.endswith('_d')]
desired_x, desired_y = [], []

for idx in corner_indices:
    u_col, v_col = f"u{idx}", f"v{idx}"
    u_d_col, v_d_col = f"u{idx}_d", f"v{idx}_d"
    
    ax1.plot(uv[u_col], uv[v_col], label=f"corner{idx}", linewidth=2)
    
    if u_d_col in uv.columns and v_d_col in uv.columns:
        desired_x.append(uv[u_d_col].iloc[0])
        desired_y.append(uv[v_d_col].iloc[0])
        
    ax1.scatter(uv[u_col].iloc[0], uv[v_col].iloc[0], marker='o', color='yellow', s=150, zorder=5,
                label="Initial point" if idx == corner_indices[0] else "")
    ax1.scatter(uv[u_col].iloc[-1], uv[v_col].iloc[-1], marker='o', color='black', s=150, zorder=5,
                label="Final point" if idx == corner_indices[0] else "")

if desired_x and desired_y:
    desired_x.append(desired_x[0])
    desired_y.append(desired_y[0])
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

z_cols = [col for col in uv.columns if col.startswith('z') and not col.endswith('_d')]
for col in z_cols:
    ax2.plot(t_uv, uv[col], label=col, linewidth=2)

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
        ax3.plot(t_err_px, err_px[col], label=col, linewidth=2)

ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Pixel Error")
ax3.set_title("IBVS Pixel Error")
ax3.legend(ncol=2)

# ==============================
# 4. TRANSLATIONAL VELOCITIES (3 Subplots for N datasets)
# ==============================
# fig_vel, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

# # Map target columns to their corresponding subplot titles
# translational_axes = [
#     ("twist_linear_x", "X / Surge Velocity"),
#     ("twist_linear_y", "Y / Sway Velocity"),
#     ("twist_linear_z", "Z / Heave Velocity")
# ]

# for i, (col, title) in enumerate(translational_axes):
#     ax = axes[i]
    
#     # Iterate through all N velocity datasets dynamically
#     for dataset in nu_hat_datasets:
#         if col in dataset["df"].columns:
#             ax.plot(
#                 dataset["t"],
#                 dataset["df"][col],
#                 linestyle=dataset["linestyle"],
#                 label=dataset["label"],
#                 linewidth=2
#             )
            
#     ax.axhline(0.0, linewidth=1, color="black", alpha=0.5)
#     ax.set_ylabel("Velocity (m/s)")
#     ax.set_title(title)
#     ax.legend(loc="upper right")
#     ax.grid(True, alpha=0.3)

# axes[-1].set_xlabel("Time (s)")

# fig_vel.suptitle(
#     r"Estimated Body Velocity $\hat{\boldsymbol{\nu}}_B$ Saraga Experiment Comparison",
#     fontsize=25
# )

# fig_vel.tight_layout()

# ==============================

fig_vel, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)

# Map target columns to their corresponding titles and y-axis units
translational_axes = [
    ("twist_linear_x", "X / Surge Velocity", "Velocity (m/s)"),
    ("twist_linear_y", "Y / Sway Velocity", "Velocity (m/s)"),
    ("twist_linear_z", "Z / Heave Velocity", "Velocity (m/s)")
]

rotational_axes = [
    ("twist_angular_x", "X / Roll Velocity", "Angular Velocity (rad/s)"),
    ("twist_angular_y", "Y / Pitch Velocity", "Angular Velocity (rad/s)"),
    ("twist_angular_z", "Z / Yaw Velocity", "Angular Velocity (rad/s)")
]

# Helper function to plot onto a specific subplot axis
def plot_velocity(ax, config, datasets):
    col, title, ylabel = config
    for dataset in datasets:
        if col in dataset["df"].columns:
            ax.plot(
                dataset["t"],
                dataset["df"][col],
                linestyle=dataset["linestyle"],
                label=dataset["label"],
                linewidth=1.5,
                alpha=0.7
            )
            
    ax.axhline(0.0, linewidth=1, color="black", alpha=0.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

# Plot translational velocities in Column 0, rotational in Column 1
for i in range(3):
    plot_velocity(axes[i, 0], translational_axes[i], nu_hat_datasets)
    plot_velocity(axes[i, 1], rotational_axes[i], nu_hat_datasets)

# Apply x-label to both subplots in the bottom row
for ax in axes[-1, :]:
    ax.set_xlabel("Time (s)")

fig_vel.suptitle(
    r"Estimated Body Velocity $\hat{\boldsymbol{\nu}}_B$ Saraga Experiment Comparison",
    fontsize=20
)

fig_vel.tight_layout()
plt.show()

# ==============================
# SAVE & SHOW
# ==============================
fig_vel.savefig("nu_hat_velocity_comparison.png", dpi=400, bbox_inches="tight")
fig_corners.savefig("ibvs_corner_trajectory.png", dpi=400, bbox_inches="tight")
fig_depth.savefig("ibvs_depth_trajectory.png", dpi=400, bbox_inches="tight")
fig_error.savefig("ibvs_pixel_error.png", dpi=400, bbox_inches="tight")

plt.show()