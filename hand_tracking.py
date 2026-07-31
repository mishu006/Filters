import numpy as np

WRIST = 0
THUMB_TIP, THUMB_MCP = 4, 2
INDEX_TIP, INDEX_MCP = 8, 5
MIDDLE_TIP, MIDDLE_MCP = 12, 9
RING_TIP, RING_MCP = 16, 13
PINKY_TIP, PINKY_MCP = 20, 17


def get_point(landmarks, idx, w, h):
    """landmarks: a list of NormalizedLandmark for a single hand
    (result.hand_landmarks[i] from the Tasks API), not the old
    hand_landmarks.landmark object."""
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)


def _dist(landmarks, i, j, w, h):
    a = np.array(get_point(landmarks, i, w, h))
    b = np.array(get_point(landmarks, j, w, h))
    return np.linalg.norm(a - b)


def get_extended_fingers(landmarks, w, h):
    def is_extended(tip, mcp):
        return _dist(landmarks, tip, WRIST, w, h) > _dist(landmarks, mcp, WRIST, w, h) * 1.3

    return {
        "thumb": is_extended(THUMB_TIP, THUMB_MCP),
        "index": is_extended(INDEX_TIP, INDEX_MCP),
        "middle": is_extended(MIDDLE_TIP, MIDDLE_MCP),
        "ring": is_extended(RING_TIP, RING_MCP),
        "pinky": is_extended(PINKY_TIP, PINKY_MCP),
    }