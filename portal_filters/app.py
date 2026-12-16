import time

import cv2
import mediapipe as mp

from .hand_tracking import INDEX_TIP, THUMB_TIP, create_hand_landmarker
from .geometry import render_portal, portal_width, ClosingGestureDetector
from .filters import FILTROS

WINDOW_NAME = " "


def window_closed(name):
    # Detecta el boton de cerrar y Alt+F4: la ventana deja de ser visible.
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def main():
    hands = create_hand_landmarker(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        hands.close()
        raise RuntimeError(
            "No se pudo abrir la camara. Revisa el indice de camara o los permisos."
        )

    filtro_index = 0
    closing_detector = ClosingGestureDetector()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    last_ts = -1

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            # El modo VIDEO exige marcas de tiempo estrictamente crecientes.
            ts = max(int(time.monotonic() * 1000), last_ts + 1)
            last_ts = ts
            results = hands.detect_for_video(mp_image, ts)

            left_hand = None
            right_hand = None

            for hand_landmarks, handedness in zip(
                results.hand_landmarks, results.handedness
            ):
                raw_label = handedness[0].category_name
                label = "Right" if raw_label == "Left" else "Left"

                if label == "Left":
                    left_hand = hand_landmarks
                else:
                    right_hand = hand_landmarks

            if left_hand is not None and right_hand is not None:
                lm_left = left_hand
                lm_right = right_hand

                p1 = (lm_left[INDEX_TIP].x * w, lm_left[INDEX_TIP].y * h)
                p2 = (lm_left[THUMB_TIP].x * w, lm_left[THUMB_TIP].y * h)
                p3 = (lm_right[INDEX_TIP].x * w, lm_right[INDEX_TIP].y * h)
                p4 = (lm_right[THUMB_TIP].x * w, lm_right[THUMB_TIP].y * h)

                width = portal_width(p1, p2, p3, p4)

                if closing_detector.update(width, w):
                    filtro_index = (filtro_index + 1) % len(FILTROS)

                frame = render_portal(frame, p1, p2, p3, p4, FILTROS[filtro_index])

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or window_closed(WINDOW_NAME):
                break
    finally:
        cap.release()
        hands.close()
        cv2.destroyAllWindows()

