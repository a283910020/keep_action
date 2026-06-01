class MultimodalMatcher:
    def __init__(self, skeleton_weight: float = 0.7, text_weight: float = 0.3):
        self.skeleton_weight = skeleton_weight
        self.text_weight = text_weight

    def fuse(
        self,
        skeleton_results: list,
        text_results: list,
    ) -> list:
        skeleton_map = {
            r["action_id"]: r["skeleton_score"]
            for r in skeleton_results
        }
        text_map = {
            r["action_id"]: r["text_score"]
            for r in text_results
        }

        all_ids = set(skeleton_map.keys()) | set(text_map.keys())
        fused = []

        for aid in all_ids:
            s_score = skeleton_map.get(aid, 0.0)
            t_score = text_map.get(aid, 0.0)
            final = (
                self.skeleton_weight * s_score + self.text_weight * t_score
            )
            fused.append({
                "action_id": aid,
                "skeleton_score": s_score,
                "text_score": t_score,
                "final_score": final,
            })

        fused.sort(key=lambda x: x["final_score"], reverse=True)
        return fused