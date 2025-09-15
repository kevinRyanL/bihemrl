# core/perception/object_detector.py

import cv2
import torch
from ultralytics import YOLO
from core.vlm.vision_language_encoder import VisionLanguageEncoder

class ObjectDetectorWithGrounding:
    def __init__(self, yolo_model="yolov8n.pt", clip_device="cuda"):
        self.yolo = YOLO(yolo_model)
        self.clip_encoder = VisionLanguageEncoder(device=clip_device)
        self.object_cache = {}  # Cache detected objects per frame

    def detect_and_ground(self, image, target_description):
        """
        Detect objects and ground target_description to the most relevant bounding box.
        Returns: (best_bbox, best_score, annotated_image)
        """
        # Run YOLO detection
        results = self.yolo(image, verbose=False)
        detections = results[0].boxes  # Ultralytics Boxes object

        if len(detections) == 0:
            return None, 0.0, image

        # Encode target description
        text_emb = self.clip_encoder.encode_text(target_description)

        best_score = -1.0
        best_bbox = None
        annotated_image = image.copy()

        for i, box in enumerate(detections):
            # Get bounding box
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = box.conf[0].item()
            cls_id = int(box.cls[0].item())
            label = results[0].names[cls_id]

            # Crop object from image
            cropped_obj = image[y1:y2, x1:x2]
            if cropped_obj.size == 0:
                continue

            # Encode cropped object with CLIP
            try:
                obj_emb = self.clip_encoder.encode_image(
                    self.clip_encoder.preprocess(
                        cv2.cvtColor(cropped_obj, cv2.COLOR_BGR2RGB)
                    ).unsqueeze(0)
                )
                # Compute similarity with target description
                score = self.clip_encoder.similarity(obj_emb, text_emb).item() * conf  # Weight by confidence

                if score > best_score:
                    best_score = score
                    best_bbox = (x1, y1, x2, y2, label, score)

                # Draw all detections
                color = (0, 255, 0) if score == best_score else (255, 0, 0)
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated_image, f"{label}: {score:.2f}", (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            except Exception as e:
                continue

        return best_bbox, best_score, annotated_image