import os
import json
import yaml
import numpy as np

from src.skeleton_utils import (
    normalize_skeleton,
    compute_angle_sequence,
    compute_joint_angles,
    detect_pose_type,
)
from src.database import SkeletonDatabase
from src.dtw_matcher import DTWMatcher
from src.text_matcher import TextMatcher
from src.multimodal_matcher import MultimodalMatcher


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    db_dir = config["data"]["skeleton_db_dir"]

    db = SkeletonDatabase(db_dir)
    count = db.load()
    print(f"Loaded {count} actions from database")

    skeleton_matcher = DTWMatcher(config["matching"]["skeleton_weight"])
    text_matcher = TextMatcher(config["text"]["method"])
    text_matcher.build_index(db.database)

    multimodal = MultimodalMatcher(
        config["matching"]["skeleton_weight"],
        config["matching"]["text_weight"],
    )

    # TODO: 接收输入图像/视频，提取骨骼，匹配
    # 示例：输入一个视频
    input_path = None  # 用户输入
    if input_path:
        from src.pose_extractor import PoseExtractor
        extractor = PoseExtractor("config.yaml")
        extractor.load_model()

        frames = extractor.extract_from_video(input_path)
        query_angles = compute_angle_sequence(frames)
        pose_type = detect_pose_type(np.array(frames[0]["keypoints"]))

        skeleton_results = skeleton_matcher.batch_match(
            query_angles, db.database,
            is_static=False, pose_type=pose_type,
            top_k=config["matching"]["top_k_skeleton"],
        )

        text_results = text_matcher.match("用户描述文本", top_k=config["matching"]["top_k_skeleton"])

        fused = multimodal.fuse(skeleton_results, text_results)

        print(f"\nTop-{config['matching']['top_k_final']} matches:")
        for r in fused[:config["matching"]["top_k_final"]]:
            print(f"  {r['name']}: skeleton={r['skeleton_score']:.3f}, "
                  f"text={r['text_score']:.3f}, final={r['final_score']:.3f}")


if __name__ == "__main__":
    main()