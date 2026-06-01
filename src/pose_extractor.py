import os
import cv2
import json
import numpy as np
from mmpose.apis import inference_top_down_pose_model, init_pose_model


class PoseExtractor:
    def __init__(self, config_path: str = "config.yaml"):
        import yaml
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.model = None
        self.conf_threshold = self.config["pose"]["confidence_threshold"]

    def load_model(self):
        cfg_path = self.config["pose"]["model_config"]
        ckpt_path = self.config["pose"]["model_checkpoint"]
        self.model = init_pose_model(cfg_path, ckpt_path, device="cuda:0")

    def extract_from_video(self, video_path: str) -> list:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames_data = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            pose_results, _ = inference_top_down_pose_model(self.model, frame)
            keypoints = pose_results[0]["keypoints"] if pose_results else None

            if keypoints is not None:
                filtered = self._filter_low_confidence(keypoints)
                frames_data.append({
                    "frame_idx": frame_idx,
                    "timestamp": frame_idx / fps,
                    "keypoints": filtered.tolist(),
                })

            frame_idx += 1

        cap.release()
        return frames_data

    def extract_from_image(self, image_path: str) -> np.ndarray:
        img = cv2.imread(image_path)
        pose_results, _ = inference_top_down_pose_model(self.model, img)
        keypoints = pose_results[0]["keypoints"] if pose_results else None
        if keypoints is not None:
            return self._filter_low_confidence(keypoints)
        return None

    def _filter_low_confidence(self, keypoints: np.ndarray) -> np.ndarray:
        result = keypoints.copy()
        low_conf = result[:, 2] < self.conf_threshold
        result[low_conf, :2] = 0.0
        return result