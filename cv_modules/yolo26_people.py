"""YOLO26-pose: finds students' bodies and keypoints."""
import numpy as np
from ultralytics import YOLO


class PersonPose:
    def __init__(self, model="yolo26m-pose.pt", conf=0.35):
        self.model = YOLO(model)
        self.conf = conf
        try:
            import torch
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        except Exception:
            self.device = "cpu"
        print(f"YOLO26 model {model} on {self.device}")

    def detect(self, frame):
        r = self.model.predict(frame, conf=self.conf, device=self.device, verbose=False)[0]
        out = []
        if r.boxes is None or r.keypoints is None or len(r.boxes) == 0:
            return out
        boxes = r.boxes.xyxy.cpu().numpy()
        xy = r.keypoints.xy.cpu().numpy()
        kc = r.keypoints.conf
        kc = kc.cpu().numpy() if kc is not None else np.ones(xy.shape[:2])
        for b, k, c in zip(boxes, xy, kc):
            out.append({"box": b.tolist(), "kpts": k, "kconf": c})
        return out
