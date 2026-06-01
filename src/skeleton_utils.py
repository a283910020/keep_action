import numpy as np


COCO_17_KEYPOINTS = {
    0: "nose", 1: "left_eye", 2: "right_eye",
    3: "left_ear", 4: "right_ear",
    5: "left_shoulder", 6: "right_shoulder",
    7: "left_elbow", 8: "right_elbow",
    9: "left_wrist", 10: "right_wrist",
    11: "left_hip", 12: "right_hip",
    13: "left_knee", 14: "right_knee",
    15: "left_ankle", 16: "right_ankle",
}

JOINT_ANGLE_TRIPLES = [
    (5, 7, 9, "left_elbow_angle"),
    (6, 8, 10, "right_elbow_angle"),
    (11, 5, 7, "left_shoulder_angle"),
    (12, 6, 8, "right_shoulder_angle"),
    (11, 13, 15, "left_knee_angle"),
    (12, 14, 16, "right_knee_angle"),
    (5, 11, 13, "left_hip_angle"),
    (6, 12, 14, "right_hip_angle"),
]


def normalize_skeleton(keypoints: np.ndarray) -> np.ndarray:
    result = keypoints.copy()
    left_shoulder = result[5, :2]
    right_shoulder = result[6, :2]
    center = (left_shoulder + right_shoulder) / 2.0
    result[:, :2] -= center

    left_hip = result[11, :2]
    right_hip = result[12, :2]
    hip_center = (left_hip + right_hip) / 2.0
    torso_length = np.linalg.norm(center - hip_center)
    if torso_length > 0:
        result[:, :2] /= torso_length

    return result


def compute_joint_angles(keypoints: np.ndarray) -> dict:
    angles = {}
    for a, b, c, name in JOINT_ANGLE_TRIPLES:
        pt_a = keypoints[a, :2]
        pt_b = keypoints[b, :2]
        pt_c = keypoints[c, :2]

        vec_ba = pt_a - pt_b
        vec_bc = pt_c - pt_b

        cos_angle = np.dot(vec_ba, vec_bc) / (
            np.linalg.norm(vec_ba) * np.linalg.norm(vec_bc) + 1e-8
        )
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        angles[name] = np.degrees(angle)

    return angles


def compute_angle_sequence(frames_data: list) -> np.ndarray:
    sequence = []
    for frame in frames_data:
        kpts = np.array(frame["keypoints"])
        normalized = normalize_skeleton(kpts)
        angles = compute_joint_angles(normalized)
        sequence.append(list(angles.values()))

    return np.array(sequence)


def detect_pose_type(keypoints: np.ndarray) -> str:
    head_y = keypoints[0, 1]
    hip_y = (keypoints[11, 1] + keypoints[12, 1]) / 2.0
    ankle_y = (keypoints[15, 1] + keypoints[16, 1]) / 2.0

    head_hip_ratio = (hip_y - head_y) / (ankle_y - head_y + 1e-8)

    if head_y > hip_y:
        return "lying"
    elif head_hip_ratio < 0.3:
        return "sitting"
    elif keypoints[15, 1] < hip_y and keypoints[16, 1] < hip_y:
        return "kneeling"
    else:
        return "standing"