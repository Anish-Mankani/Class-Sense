"""MediaPipe HandLandmarker (Tasks API): finds up to 2 hands per person."""
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


class HandTracker:
    def __init__(self, model_path="cv_modules/models/hand_landmarker.task"):
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
        self.lm = vision.HandLandmarker.create_from_options(opts)

    def detect_full(self, frame):
        """Find up to 2 hands in the whole frame. Each hand = 21 (x, y) points in pixels."""
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return [[(pt.x * w, pt.y * h) for pt in hand] for hand in res.hand_landmarks]

    def detect_in_box(self, frame, x1, y1, x2, y2):
        """Search the upper ~70% of a person box. Returns a list of hands,
        each a list of 21 (x, y) points in full-frame pixels."""
        h, w = frame.shape[:2]
        pad = 0.1 * (x2 - x1)
        x1, x2 = max(0, int(x1 - pad)), min(w, int(x2 + pad))
        y1, y2 = max(0, int(y1)), min(h, int(y1 + 0.7 * (y2 - y1)))
        if x2 - x1 < 60 or y2 - y1 < 60:
            return []
        crop = np.ascontiguousarray(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
        res = self.lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
        cw, ch = x2 - x1, y2 - y1
        return [[(x1 + p.x * cw, y1 + p.y * ch) for p in hand] for hand in res.hand_landmarks]
