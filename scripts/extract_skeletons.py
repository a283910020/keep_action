import os
import json
import yaml
import glob
import numpy as np

from src.pose_extractor import PoseExtractor
from src.skeleton_utils import (
    normalize_skeleton,
    compute_angle_sequence,
    detect_pose_type,
)
from src.database import SkeletonDatabase


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    keep_data_dir = config["data"]["keep_data_dir"]
    db_dir = config["data"]["skeleton_db_dir"]

    extractor = PoseExtractor("config.yaml")
    extractor.load_model()

    db = SkeletonDatabase(db_dir)

    info_files = glob.glob(os.path.join(keep_data_dir, "*", "*", "info.json"))

    for info_path in info_files:
        info = json.load(open(info_path))
        action_id = info["id"]
        name = info["name"]
        category = info["category"]

        video_path = os.path.join(os.path.dirname(info_path), "video.mp4")
        if not os.path.exists(video_path):
            continue

        try:
            frames_data = extractor.extract_from_video(video_path)
            if not frames_data:
                continue

            angle_seq = compute_angle_sequence(frames_data)

            pose_type = detect_pose_type(np.array(frames_data[0]["keypoints"]))

            db.save_action(
                action_id=action_id,
                name=name,
                category=category,
                frames_data=frames_data,
                angle_sequence=angle_seq,
                pose_type=pose_type,
                steps=info.get("steps"),
                feeling=info.get("feeling"),
                breathing=info.get("breathing"),
            )
            print(f"Processed: {category}/{name}")

        except Exception as e:
            print(f"Error processing {name}: {e}")


if __name__ == "__main__":
    main()