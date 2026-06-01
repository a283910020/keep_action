import os
import json
import glob
import numpy as np


class SkeletonDatabase:
    def __init__(self, db_dir: str):
        self.db_dir = db_dir
        self.database = {}

    def load(self):
        json_files = glob.glob(os.path.join(self.db_dir, "**/*.json"), recursive=True)
        for f in json_files:
            data = json.load(open(f))
            action_id = data["action_id"]
            self.database[action_id] = data
        return len(self.database)

    def save_action(self, action_id: str, name: str, category: str,
                    frames_data: list, angle_sequence: np.ndarray,
                    pose_type: str, steps: list = None,
                    feeling: list = None, breathing: list = None):
        entry = {
            "action_id": action_id,
            "name": name,
            "category": category,
            "pose_type": pose_type,
            "num_frames": len(frames_data),
            "angle_sequence": angle_sequence.tolist(),
            "keypoint_frames": frames_data[:5],
        }
        if steps:
            entry["steps"] = steps
        if feeling:
            entry["feeling"] = feeling
        if breathing:
            entry["breathing"] = breathing

        self.database[action_id] = entry

        category_dir = os.path.join(self.db_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        out_path = os.path.join(category_dir, f"{action_id}.json")
        json.dump(entry, open(out_path, "w"), ensure_ascii=False, indent=2)

    def get_action(self, action_id: str) -> dict:
        return self.database.get(action_id)

    def get_by_category(self, category: str) -> dict:
        return {
            k: v for k, v in self.database.items()
            if v.get("category") == category
        }