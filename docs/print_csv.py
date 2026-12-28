#!/usr/bin/env python3

import os
import pandas as pd
import re

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
from collections import defaultdict

MCAP_FILE = r"/home/schw4rzeliste/rov_ws/data/rosbag_2026_12_21-00_00_06/rosbag_2026_12_21-00_00_06_0.mcap"
OUTPUT_DIR = r"/home/schw4rzeliste/rov_ws/data"

TOPIC_OUTPUT_DIR = OUTPUT_DIR
OUTPUT_FILE = os.path.join(OUTPUT_DIR,"final_compiled_dataset.csv")

SKIP_TOPICS = [
    "/rov_control/camera/overlay/image_raw/compressed",
    "/rov_perception/corrected/left/image_raw/compressed",
    "/rov_perception/corrected/left/image_raw"
]

Z_DES = 1.5
MAX_TIME_DIFF = 0.10

DATA = defaultdict(list)
t0 = None

def normalize_time(t):
    global t0
    if t0 is None:
        t0 = t

    return (t - t0) * 1e-9


def flatten_msg(msg, prefix=""):
    result = {}
    if hasattr(msg, "__slots__"):
        for field in msg.__slots__:
            val = getattr(msg, field)
            key = f"{prefix}{field}"
            if hasattr(val, "__slots__"):
                result.update(flatten_msg(val, key + "_"))

            elif isinstance(val, (list, tuple)):
                for i, v in enumerate(val):
                    result[f"{key}_{i}"] = v

            else:
                result[key] = val

    else:
        result[prefix[:-1]] = msg

    return result


def rename_columns(topic, flat):
    if topic in ["/ibvs/error/px", "/ibvs/error/img",
                 "/ibvs/error/no", "/ibvs/error"]:

        renamed = {}
        for key, value in flat.items():
            if key.startswith("data_"):
                try:
                    i = int(key.split("_")[-1])
                    pair = i // 2 + 1
                    if i % 2 == 0:
                        new_key = f"err_x{pair}"
                    else:
                        new_key = f"err_y{pair}"

                    renamed[new_key] = value
                except ValueError:
                    renamed[key] = value

            else:
                renamed[key] = value

        return renamed

    elif topic == "/ibvs/ukf/data":
        renamed = {}
        ukf_names = {
            0: "source_id",
            1: "innovation_norm",
            2: "gain_norm",
            3: "state_correction_norm",
            4: "measurement_norm",}
        for key, value in flat.items():
            if not key.startswith("data_"):
                renamed[key] = value
                continue

            try:
                i = int(key.replace("data_", ""))

            except ValueError:
                renamed[key] = value
                continue

            if i in ukf_names:
                renamed[ukf_names[i]] = value

            elif i >= 6:
                sigma_nu_size = 6
                sigma_index = i - 5
                if sigma_index < sigma_nu_size:
                    renamed[f"sigma_nu_{sigma_index}"] = value

                else:
                    nu_index = sigma_index - sigma_nu_size
                    renamed[f"nu_B_{nu_index}"] = value

        return renamed
    
    elif topic == "/mavros/rc/override":
        renamed = {}
        rc_names = {
            0: "Pitch", 1: "Roll", 2: "Heave",
            3: "Yaw", 4: "Surge", 5: "Sway",}
        for key, value in flat.items():
            if key.startswith("channels_"):
                try:
                    i = int(key.split("_")[-1])

                    if i < 6:
                        renamed[rc_names[i]] = value

                except ValueError:
                    pass

            else:
                renamed[key] = value

        return renamed
    return flat


def extract_mcap(mcap_file):
    global DATA, t0
    DATA = defaultdict(list)
    t0 = None
    print("Opening MCAP and parsing selected target topics...")
    os.makedirs(TOPIC_OUTPUT_DIR, exist_ok=True)
    print("Opening MCAP and parsing selected target topics...")

    with open(mcap_file, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        topics = set()
        msg_count = 0
        for schema, channel, message, ros_msg in reader.iter_decoded_messages():
            topic = channel.topic
            if topic in SKIP_TOPICS:
                continue

            topics.add(topic)
            t = normalize_time(message.log_time)
            try:
                row = {"time": t}
                flat = flatten_msg(ros_msg)
                flat = rename_columns(topic, flat)
                row.update(flat)
                DATA[topic].append(row)
                msg_count += 1
                if msg_count % 500 == 0:
                    print(f"Processed {msg_count} messages...")

            except Exception as e:
                print(f"Skip {topic}: {e}")

    print(f"\nFinished parsing. Total messages processed: {msg_count}")
    print("\nTopics captured:")
    print("\nExporting individual topic CSV files...")
    topic_data = {}

    for topic, rows in DATA.items():
        df = pd.DataFrame(rows)
        topic_name = topic.strip("/").replace("/", "_")
        csv_path = os.path.join(TOPIC_OUTPUT_DIR, f"{topic_name}.csv")
        df.to_csv(csv_path, index=False)
        topic_data[topic] = df
        print(
            f"Saved: {topic_name}.csv "
            f"({len(df)} rows, {len(df.columns)} columns)")

    print("\nAll topic CSV files exported successfully.")
    return topic_data


def extract_z(point_str):
    if pd.isna(point_str):
        return None

    match = re.search(
        r'z=([-+]?\d*\.\d+|\d+)',
        str(point_str))

    return float(match.group(1)) if match else None


def extract_uv_list(detection):
    if detection is None:
        return [None] * 8

    corners = []

    for point in detection.corners:
        corners.extend([
            float(point.x),
            float(point.y)
        ])

    if len(corners) != 8:
        return [None] * 8

    return corners


def compile_dataset(df_det, df_cor, output_file):
    print("\nLoading extracted MCAP data...")
    if "time" not in df_det.columns:
        raise ValueError("Detection data does not contain 'time'.")

    if "time" not in df_cor.columns:
        raise ValueError("AprilTag data does not contain 'time'.")

    df_det = df_det.copy()
    df_cor = df_cor.copy()

    df_det["time"] = pd.to_numeric(df_det["time"], errors="coerce")
    df_cor["time"] = pd.to_numeric(df_cor["time"], errors="coerce")

    df_det = df_det.dropna(subset=["time"]).copy()
    df_cor = df_cor.dropna(subset=["time"]).copy()

    df_det = df_det.sort_values("time").reset_index(drop=True)
    df_cor = df_cor.sort_values("time").reset_index(drop=True)

    print(f"Detection samples : {len(df_det)}")
    print(f"AprilTag samples  : {len(df_cor)}")

    if df_det.empty or df_cor.empty:
        raise ValueError("Detection or AprilTag data is empty.")

    print(
        f"Detection time    : "
        f"{df_det['time'].iloc[0]:.6f} -> "
        f"{df_det['time'].iloc[-1]:.6f} s"
    )

    print(
        f"AprilTag time     : "
        f"{df_cor['time'].iloc[0]:.6f} -> "
        f"{df_cor['time'].iloc[-1]:.6f} s"
    )

    print("\nExtracting UV coordinates...")
    uv_list = df_det["detections_0"].apply(extract_uv_list)
    uv_df = pd.DataFrame(
        uv_list.tolist(),
        columns=[
            "u0", "v0",
            "u1", "v1",
            "u2", "v2",
            "u3", "v3"])

    uv_df["time_detection"] = df_det["time"].to_numpy()
    uv_df = uv_df.sort_values("time_detection").reset_index(drop=True)

    print("Extracting Z coordinates...")

    z_df = pd.DataFrame()
    z_df["time_apriltag"] = df_cor["time"].to_numpy()
    for i in range(4):
        z_df[f"z{i}"] = (
            df_cor[f"polygon_points_{i}"]
            .apply(extract_z)
            .to_numpy())

    z_df = z_df.sort_values("time_apriltag").reset_index(drop=True)

    print("\nSynchronizing detection and AprilTag data...")
    merged = pd.merge_asof(
        uv_df,
        z_df,
        left_on="time_detection",
        right_on="time_apriltag",
        direction="nearest",
        tolerance=MAX_TIME_DIFF)

    merged["z_time_diff"] = (
        merged["time_apriltag"] -
        merged["time_detection"]).abs()

    merged["time"] = merged["time_detection"]

    targets = {
        "u0_d": 397.24,
        "v0_d": 270.03,
        "z0_d": Z_DES,

        "u1_d": 455.42,
        "v1_d": 270.03,
        "z1_d": Z_DES,

        "u2_d": 455.42,
        "v2_d": 211.63,
        "z2_d": Z_DES,

        "u3_d": 397.24,
        "v3_d": 211.63,
        "z3_d": Z_DES}

    for col, val in targets.items():
        merged[col] = val

    final_df = merged[
        [
            "time",

            "u0", "v0", "z0",
            "u0_d", "v0_d", "z0_d",

            "u1", "v1", "z1",
            "u1_d", "v1_d", "z1_d",

            "u2", "v2", "z2",
            "u2_d", "v2_d", "z2_d",

            "u3", "v3", "z3",
            "u3_d", "v3_d", "z3_d",

            "z_time_diff"
        ]].copy()

    final_df.to_csv(output_file, index=False)

    print(f"\nOutput:\n{output_file}")
    print(f"\nFinal samples: {len(final_df)}")

    print(
        f"Time range: "
        f"{final_df['time'].iloc[0]:.6f}"
        f" -> "
        f"{final_df['time'].iloc[-1]:.6f} s")

    valid_sync = final_df["z_time_diff"].notna()

    print("\nSynchronization statistics:")
    print(f"Matched samples   : {valid_sync.sum()}")
    print(f"Unmatched samples : {(~valid_sync).sum()}")

    if valid_sync.any():
        print(f"Mean |Δt|   : "
              f"{final_df.loc[valid_sync, 'z_time_diff'].mean():.6f} s")
        print(f"Median |Δt| : "
              f"{final_df.loc[valid_sync, 'z_time_diff'].median():.6f} s")
        print(f"Max |Δt|    : "
              f"{final_df.loc[valid_sync, 'z_time_diff'].max():.6f} s")

    print(f"Unmatched Z samples: {final_df['z0'].isna().sum()}")
    return final_df


def main():
    topic_data = extract_mcap(MCAP_FILE)
    detection_topic = "/rov_perception/detection1"
    corners_topic   = "/rov_perception/apriltag/corners"

    if detection_topic not in topic_data:
        raise ValueError(f"Missing MCAP topic: {detection_topic}")

    if corners_topic not in topic_data:
        raise ValueError(f"Missing MCAP topic: {corners_topic}")

    df_det = topic_data[detection_topic]
    df_cor = topic_data[corners_topic]

    print("\nCompiling detection and AprilTag datasets...")
    compile_dataset(df_det, df_cor, OUTPUT_FILE)

    print("\n====================================")
    print("MCAP DATA EXTRACTION COMPLETED")
    print("====================================")

    print(f"Individual topics : {TOPIC_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
