import urllib.request
from pathlib import Path

import numpy as np
from mediapipe.tasks.python.core.base_options import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"

WRIST = 0
THUMB_TIP, THUMB_MCP = 4, 2
INDEX_TIP, INDEX_MCP = 8, 5
MIDDLE_TIP, MIDDLE_MCP = 12, 9
RING_TIP, RING_MCP = 16, 13
PINKY_TIP, PINKY_MCP = 20, 17


def ensure_model(path=MODEL_PATH):
    """Descarga el modelo de MediaPipe la primera vez que se ejecuta."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando modelo de manos en {path} ...")
    tmp = path.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    total = None

    # Descarga reanudable: si la conexion se corta, continua desde donde quedo.
    for _ in range(10):
        done = tmp.stat().st_size if tmp.exists() else 0
        req = urllib.request.Request(MODEL_URL, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = done + int(resp.headers["Content-Length"])
                mode = "ab" if resp.status == 206 else "wb"
                with open(tmp, mode) as f:
                    while chunk := resp.read(64 * 1024):
                        f.write(chunk)
        except OSError:
            pass
        if tmp.exists() and tmp.stat().st_size == total:
            tmp.replace(path)
            return path

    raise RuntimeError(
        f"No se pudo descargar el modelo. Descargalo manualmente de {MODEL_URL} "
        f"y guardalo en {path}"
    )


def create_hand_landmarker(
    max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.6
):
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model())),
        running_mode=RunningMode.VIDEO,
        num_hands=max_num_hands,
        min_hand_detection_confidence=min_detection_confidence,
        min_hand_presence_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )
    return HandLandmarker.create_from_options(options)


def _dist(lm, i, j, w, h):
    a = np.array([lm[i].x * w, lm[i].y * h])
    b = np.array([lm[j].x * w, lm[j].y * h])
    return np.linalg.norm(a - b)


def get_extended_fingers(hand_landmarks, w, h):
    # La API de tareas devuelve una lista de landmarks directamente.
    lm = getattr(hand_landmarks, "landmark", hand_landmarks)

    def is_extended(tip, mcp):
        return _dist(lm, tip, WRIST, w, h) > _dist(lm, mcp, WRIST, w, h) * 1.3

    return {
        "thumb": is_extended(THUMB_TIP, THUMB_MCP),
        "index": is_extended(INDEX_TIP, INDEX_MCP),
        "middle": is_extended(MIDDLE_TIP, MIDDLE_MCP),
        "ring": is_extended(RING_TIP, RING_MCP),
        "pinky": is_extended(PINKY_TIP, PINKY_MCP),
    }