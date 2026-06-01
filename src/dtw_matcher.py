import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import cosine


class DTWMatcher:
    def __init__(self, skeleton_weight: float = 0.7):
        self.skeleton_weight = skeleton_weight

    def match_sequence(
        self,
        query_angles: np.ndarray,
        reference_angles: np.ndarray,
    ) -> float:
        distance, _ = fastdtw(query_angles, reference_angles, dist=cosine)
        max_dist = len(query_angles) + len(reference_angles)
        similarity = 1.0 - (distance / max_dist)
        return max(0.0, similarity)

    def match_static(
        self,
        query_angles: np.ndarray,
        reference_angles: np.ndarray,
    ) -> float:
        similarity = 1.0 - cosine(query_angles, reference_angles)
        return max(0.0, similarity)

    def batch_match(
        self,
        query_angles: np.ndarray,
        database: dict,
        is_static: bool = False,
        pose_type: str = None,
        top_k: int = 50,
    ) -> list:
        candidates = database
        if pose_type:
            candidates = {
                k: v for k, v in database.items()
                if v.get("pose_type") == pose_type
            }

        results = []
        for action_id, ref_data in candidates.items():
            ref_angles = ref_data["angle_sequence"]
            if is_static:
                score = self.match_static(query_angles, ref_angles)
            else:
                score = self.match_sequence(query_angles, ref_angles)
            results.append({
                "action_id": action_id,
                "name": ref_data["name"],
                "category": ref_data["category"],
                "skeleton_score": score,
            })

        results.sort(key=lambda x: x["skeleton_score"], reverse=True)
        return results[:top_k]