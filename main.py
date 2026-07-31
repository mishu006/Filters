import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from hand_tracking import INDEX_TIP, THUMB_TIP
from geometry import render_portal, portal_width, ClosingGestureDetector
from filters import FILTROS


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

    print("Connecting to Continuity Camera (iPhone)...")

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

    filtro_index = 0
    closing_detector = ClosingGestureDetector()
    start_time = time.time()

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Frame capture dropped, skipping...")
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Ensure timestamp is strictly increasing and integer-valued
        frame_timestamp_ms = int((time.time() - start_time) * 1000)

        # Call detection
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

            

            frame = render_portal(frame, p1, p2, p3, p4, FILTROS[filtro_index])

        cv2.imshow("MediaPipe Portal Filters", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()