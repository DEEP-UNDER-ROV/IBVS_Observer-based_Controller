import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import warnings

uv_file = (
    r"/home/schw4rzeliste/rov_ws/datafinal_compiled_dataset.csv"
)

error_px_file = (
    r"/home/schw4rzeliste/rov_ws/dataibvs_error_img.csv"
)

control_input_files_config = [
    {
        "pwm_file": (r"/home/schw4rzeliste/rov_ws/datamavros_rc_override1.csv"),
        "torque_file": (r"/home/schw4rzeliste/rov_ws/dataibvs_torque1.csv"),
        "label": "PD Control - IMU Model",
        "linestyle": "-"},

    {
        "pwm_file": (r"/home/schw4rzeliste/rov_ws/datamavros_rc_override2.csv"),
        "torque_file": (r"/home/schw4rzeliste/rov_ws/dataibvs_torque2.csv"),
        "label": "PD Control - Fossen Model",
        "linestyle": "--"},

    {
        "pwm_file": (r"/home/schw4rzeliste/rov_ws/datamavros_rc_override3.csv"),
        "torque_file": (r"/home/schw4rzeliste/rov_ws/dataibvs_torque3.csv"),
        "label": "SMC Control - IMU Model",
        "linestyle": "-."},

    {
        "pwm_file": (r"/home/schw4rzeliste/rov_ws/datamavros_rc_override4.csv"),
        "torque_file": (r"/home/schw4rzeliste/rov_ws/dataibvs_torque4.csv"),
        "label": "SMC Control - Fossen Model",
        "linestyle": ":"},
]

pwm_columns = [
    "Surge",
    "Sway",
    "Heave",
    "Roll",
    "Pitch",
    "Yaw"
]

torque_columns = [
    "wrench_force_x",
    "wrench_force_y",
    "wrench_force_z",
    "wrench_torque_x",
    "wrench_torque_y",
    "wrench_torque_z"
]

torque_display_names = {
    "wrench_force_x": r"Surge ($\tau_x$)",
    "wrench_force_y": r"Sway ($\tau_y$)",
    "wrench_force_z": r"Heave ($\tau_z$)",
    "wrench_torque_x": r"Roll ($\tau_{\mathrm{roll}}$)",
    "wrench_torque_y": r"Pitch ($\tau_{\mathrm{pitch}}$)",
    "wrench_torque_z": r"Yaw ($\tau_{\mathrm{yaw}}$)"
}

torque_ylabels = {
    "wrench_force_x": "Force (N)",
    "wrench_force_y": "Force (N)",
    "wrench_force_z": "Force (N)",
    "wrench_torque_x": "Torque (N.m)",
    "wrench_torque_y": "Torque (N.m)",
    "wrench_torque_z": "Torque (N.m)"
}

start_time = 2.0
end_time = 77.0

fs = 10.0  # Hz



def load_filtered_csv(file_path):
    df = pd.read_csv(file_path)
    if "time" not in df.columns:
        raise ValueError(
            f"'time' column not found in:\n{file_path}")

    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df.dropna(subset=["time"])
    df = df[
        (df["time"] >= start_time) &
        (df["time"] <= end_time)]
    df = df.sort_values("time").reset_index(drop=True)
    if df.empty:
        raise ValueError(
            f"No data found between {start_time} and {end_time} seconds:\n"
            f"{file_path}")

    return df

uv = load_filtered_csv(uv_file)
err_px = load_filtered_csv(error_px_file)

control_input_datasets = []

all_start_times = [
    uv["time"].iloc[0],
    err_px["time"].iloc[0]
]

for config in control_input_files_config:
    pwm_df = load_filtered_csv(config["pwm_file"])
    torque_df = load_filtered_csv(config["torque_file"])
    all_start_times.append(pwm_df["time"].iloc[0])
    all_start_times.append(torque_df["time"].iloc[0])
    control_input_datasets.append({
        "pwm_df": pwm_df,
        "torque_df": torque_df,
        "label": config["label"],
        "linestyle": config.get("linestyle", "-")
    })

t0 = min(all_start_times)
t_uv = uv["time"].to_numpy() - t0
t_err_px = err_px["time"].to_numpy() - t0

for dataset in control_input_datasets:
    dataset["t_pwm"] = dataset["pwm_df"]["time"].to_numpy() - t0
    dataset["t_torque"] = dataset["torque_df"]["time"].to_numpy() - t0


def validate_control_columns(datasets, data_key, columns):
    for col in columns:
        found = any(
            col in dataset[data_key].columns
            for dataset in datasets
        )

        if not found:
            available_columns = sorted(set(
                c
                for dataset in datasets
                for c in dataset[data_key].columns
            ))

            raise ValueError(
                f"\nColumn '{col}' was not found in any dataset.\n"
                f"Available columns:\n{available_columns}\n"
                f"Please update the column configuration."
            )

    for dataset in datasets:
        for col in columns:
            if col not in dataset[data_key].columns:
                warnings.warn(
                    f"Column '{col}' is missing in "
                    f"{dataset['label']} ({data_key})."
                )

validate_control_columns(control_input_datasets, "pwm_df", pwm_columns)
validate_control_columns(control_input_datasets, "torque_df", torque_columns)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "lines.linewidth": 1.5,
})

fig_corners, ax1 = plt.subplots(figsize=(10, 6))

corner_indices = [
    col[1:]
    for col in uv.columns
    if re.fullmatch(r"u\d+", col)]
corner_indices = sorted(
    corner_indices,
    key=lambda x: int(x))


if not corner_indices:
    raise ValueError("No corner columns found. Expected columns such as u0, u1, u2...")

desired_x = []
desired_y = []

for idx in corner_indices:
    u_col = f"u{idx}"
    v_col = f"v{idx}"
    u_d_col = f"u{idx}_d"
    v_d_col = f"v{idx}_d"
    ax1.plot(uv[u_col], uv[v_col], label=f"corner{idx}", linewidth=2)

    if u_d_col in uv.columns and v_d_col in uv.columns:
        desired_x.append(uv[u_d_col].iloc[0])
        desired_y.append(uv[v_d_col].iloc[0])

    ax1.scatter(
        uv[u_col].iloc[0], uv[v_col].iloc[0],
        marker="o",
        color="yellow",
        edgecolor="black",
        s=120,
        zorder=5,
        label="Initial point" if idx == corner_indices[0] else "")

    ax1.scatter(
        uv[u_col].iloc[-1], uv[v_col].iloc[-1],
        marker="o",
        color="black",
        s=120,
        zorder=5,
        label="Final point" if idx == corner_indices[0] else "")

if desired_x and desired_y:
    desired_x.append(desired_x[0])
    desired_y.append(desired_y[0])
    ax1.plot(
        desired_x, desired_y,
        color="red",
        linestyle="--",
        linewidth=2,
        label="Desired configuration",
        zorder=5)


ax1.set_xlim([125, 700])
ax1.set_ylim([470, 155])
ax1.set_aspect("equal")
ax1.set_xlabel("u (pixels)")
ax1.set_ylabel("v (pixels)")
ax1.set_title("Image Feature Trajectories")
ax1.legend(ncol=2)
ax1.grid(True, alpha=0.3)
fig_corners.tight_layout()


fig_depth, ax2 = plt.subplots(figsize=(10, 6))
z_cols = [col
    for col in uv.columns
    if col.startswith("z") and not col.endswith("_d")]


for col in z_cols:
    ax2.plot(
        t_uv, uv[col],
        label=col,
        linewidth=2)

if "z0_d" in uv.columns:
    ax2.axhline(
        uv["z0_d"].iloc[0],
        color="red",
        linestyle="--",
        linewidth=1.5,
        label="Z desired")

ax2.set_xlabel("Time (s)")
ax2.set_ylabel("Depth (m)")
ax2.set_title("Depth Trajectories")
ax2.legend()
ax2.grid(True, alpha=0.3)
fig_depth.tight_layout()


fig_error, ax3 = plt.subplots(figsize=(10, 6))
for col in err_px.columns:
    if col != "time":
        ax3.plot(
            t_err_px, err_px[col],
            label=col,
            linewidth=2)

ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Pixel Error")
ax3.set_title("IBVS Pixel Error")
ax3.legend(ncol=2)
ax3.grid(True, alpha=0.3)
fig_error.tight_layout()


def plot_control_input(columns, data_key, time_key, ylabel, suptitle, filename, ncols=2, add_zero_line=False, display_names=None, ylabels=None):
    if display_names is None:
        display_names = {}

    if ylabels is None:
        ylabels = {}

    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(15, 3.5 * nrows),
        sharex=True,
        squeeze=False
    )

    axes_flat = axes.flatten()

    for i, col in enumerate(columns):
        ax = axes_flat[i]
        for dataset in control_input_datasets:
            df = dataset[data_key]
            if col in df.columns:
                ax.plot(
                    dataset[time_key],
                    df[col],
                    linestyle=dataset["linestyle"],
                    label=dataset["label"],
                    linewidth=1.5,
                    alpha=0.8)

        if add_zero_line:
            ax.axhline(
                0.0,
                linewidth=1,
                color="black",
                alpha=0.5
            )

        ax.set_title(display_names.get(col, col))
        ax.set_ylabel(ylabels.get(col, ylabel))
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

    for i in range(len(columns), len(axes_flat)):
        axes_flat[i].set_visible(False)

    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel("Time (s)")

    fig.suptitle(suptitle, fontsize=20)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(filename, dpi=400, bbox_inches="tight")
    return fig


fig_pwm = plot_control_input(
    columns=pwm_columns,
    data_key="pwm_df",
    time_key="t_pwm",
    ylabel="PWM Command",
    suptitle="PWM Control Comparison",
    filename="pwm_control_input_comparison.png",
    ncols=2,
    add_zero_line=False)

fig_torque = plot_control_input(
    columns=torque_columns,
    data_key="torque_df",
    time_key="t_torque",
    ylabel="Control Input",
    suptitle=r"$\boldsymbol{\tau}$ Control Comparison",
    filename="torque_control_input_comparison.png",
    ncols=2,
    add_zero_line=True,
    display_names=torque_display_names,
    ylabels=torque_ylabels)

fig_corners.savefig("ibvs_corner_trajectory.png", dpi=400, bbox_inches="tight")
fig_depth.savefig("ibvs_depth_trajectory.png", dpi=400, bbox_inches="tight")
fig_error.savefig("ibvs_pixel_error.png", dpi=400, bbox_inches="tight")
fig_pwm.savefig("pwm_control_input_comparison.png", dpi=400, bbox_inches="tight")
fig_torque.savefig("torque_control_input_comparison.png", dpi=400,bbox_inches="tight")

plt.show()