import cv2
import time
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_tracking import INDEX_TIP, THUMB_TIP
from geometry import render_portal, portal_width, ClosingGestureDetector
from filters import FILTROS


# Palm Gesture Detector (Open vs. Closed Fist with State Machine)
class PalmStateDetector:
    """Detects when a hand transitions from OPEN to CLOSED once per gesture."""

    def __init__(self, close_threshold=1.1, open_threshold=1.6):
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.is_closed = False

    def check_trigger(self, hand_landmarks):
        """Returns True ONCE when the hand closes."""
        lm = hand_landmarks

        # Wrist (0) and Middle Finger MCP (9)
        w_x, w_y = lm[0].x, lm[0].y
        m_x, m_y = lm[9].x, lm[9].y

        # Reference scale for camera depth invariance
        palm_scale = np.hypot(m_x - w_x, m_y - w_y)
        if palm_scale == 0:
            return False

        # Fingertips: Index (8), Middle (12), Ring (16), Pinky (20)
        tips = [8, 12, 16, 20]
        distances = [
            np.hypot(lm[t].x - w_x, lm[t].y - w_y) / palm_scale for t in tips
        ]
        avg_ratio = sum(distances) / len(distances)

        triggered = False
        if avg_ratio < self.close_threshold:
            if not self.is_closed:
                triggered = True
                self.is_closed = True
        elif avg_ratio > self.open_threshold:
            self.is_closed = False

        return triggered


# HUD Drawing Helper
def draw_hud(frame, intensity, active_filter_name="", has_intensity=True):
    """Draws an interactive control panel overlay on top of the frame."""
    h, w = frame.shape[:2]

    # Background Box
    cv2.rectangle(frame, (20, 20), (300, 110), (20, 20, 20), -1)
    cv2.rectangle(frame, (20, 20), (300, 110), (0, 255, 255), 2)

    # Filter Name
    if active_filter_name:
        cv2.putText(
            frame,
            f"FILTER: {active_filter_name}",
            (35, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # Filter Has-Intensity Indicator
    if active_filter_name:
        cv2.putText(
            frame,
            f"intensity: {has_intensity}",
            (190, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )


    # Intensity Text
    cv2.putText(
        frame,
        f"INTENSITY: {intensity}%",
        (35, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Intensity Progress Bar
    cv2.rectangle(frame, (35, 80), (285, 95), (60, 60, 60), -1)
    fill_w = int((intensity / 100.0) * (285 - 35))
    if has_intensity:
        cv2.rectangle(frame, (35, 80), (35 + fill_w, 95), (0, 255, 0), -1)
    else:
        cv2.rectangle(frame, (35, 80), (35 + fill_w, 95), (155, 155, 155), -1)

    return frame

def main():
    # Initialize HandLandmarker using the new Tasks API
    model_path = "/Users/kiarash/Documents/Programming/Projects/Python-Projects/vr-hand-filters/Filters/models/hand_landmarker.task"

    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    # Camera Setup
    camera_index = 1
    cap = cv2.VideoCapture(camera_index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera at index {camera_index}.")

    print("Connecting to Camera...")

    # Warm-up loop: retry up to 20 times to let Continuity Camera wake up
    camera_ready = False
    for attempt in range(20):
        ok, frame = cap.read()
        if ok and frame is not None:
            camera_ready = True
            print("Camera connected successfully!")
            break
        time.sleep(0.2)

    if not camera_ready:
        cap.release()
        raise RuntimeError("Camera failed to deliver frames during warm-up.")

    # 3. Application State Variables
    filtro_index = 0
    intensity = 50  # Initial intensity percentage (0-100)
    closing_detector = ClosingGestureDetector()
    left_palm_detector = PalmStateDetector()
    right_palm_detector = PalmStateDetector()

    start_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Convert frame to MediaPipe Image format
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Process frame with monotonic timestamp
        frame_timestamp_ms = int((time.time() - start_time) * 1000)
        results = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        left_hand = None
        right_hand = None

        # Parse Detection Results
        if results.hand_landmarks and results.handedness:
            for hand_landmarks, handedness in zip(
                results.hand_landmarks, results.handedness
            ):
                # handedness[0].category_name returns 'Left' or 'Right'
                raw_label = handedness[0].category_name
                # Mirroring correction matching original logic
                label = "Right" if raw_label == "Left" else "Left"

                if label == "Left":
                    left_hand = hand_landmarks
                else:
                    right_hand = hand_landmarks

        # Process Palm Gestures for HUD Intensity Control
        if left_hand is not None:
            if left_palm_detector.check_trigger(left_hand):
                intensity = max(0, intensity - 10)  # Left hand decreases

        if right_hand is not None:
            if right_palm_detector.check_trigger(right_hand):
                intensity = min(100, intensity + 10)  # Right hand increases

        # Geometry & Rendering
        if left_hand is not None and right_hand is not None:
            # Note: In Tasks API, landmark objects use attributes .x and .y directly
            p1 = (left_hand[INDEX_TIP].x * w, left_hand[INDEX_TIP].y * h)
            p2 = (left_hand[THUMB_TIP].x * w, left_hand[THUMB_TIP].y * h)
            p3 = (right_hand[INDEX_TIP].x * w, right_hand[INDEX_TIP].y * h)
            p4 = (right_hand[THUMB_TIP].x * w, right_hand[THUMB_TIP].y * h)

            width = portal_width(p1, p2, p3, p4)

            if closing_detector.update(width, w):
                filtro_index = (filtro_index + 1) % len(FILTROS)

            # Render active filter inside portal
            active_filter = FILTROS[filtro_index][0]
            # Note: Pass intensity as an optional keyword argument if supported
            try:
                frame = render_portal(frame, p1, p2, p3, p4, active_filter, intensity=intensity)
            except TypeError:
                # Fallback if geometry.py render_portal doesn't accept intensity keyword arg yet
                frame = render_portal(frame, p1, p2, p3, p4, active_filter)

        # Render HUD Overlay
        filter_name = FILTROS[filtro_index][0].__name__ if FILTROS else ""
        has_intensity = FILTROS[filtro_index][1] if FILTROS else ""
        frame = draw_hud(frame, intensity, active_filter_name=filter_name, has_intensity=has_intensity)

        # Display Window
        cv2.imshow("MediaPipe Portal Filters", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()