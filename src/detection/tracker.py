from ultralytics import YOLO

# Static background objects we don't want triggering frame indexing on their own
IGNORE_CLASSES = {
    "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "clock", "vase", "bench", "refrigerator"
}


class ObjectTracker:
    def __init__(self, model_name: str = "yolov8s.pt", conf_threshold: float = 0.25, imgsz: int = 960):
        self.model = YOLO(model_name)
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz

    def process_frame(self, frame_path: str, use_tracking: bool = False) -> dict:
        """
        Detects all COCO objects except static background furniture.
        Set use_tracking=True ONLY for consecutive frames from the same video.
        """
        if use_tracking:
            results = self.model.track(
                source=frame_path,
                persist=True,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False,
            )
        else:
            results = self.model.predict(
                source=frame_path,
                conf=self.conf_threshold,
                imgsz=self.imgsz,
                verbose=False,
            )

        detections = []
        result = results[0]

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                label = self.model.names[cls_id]

                if label in IGNORE_CLASSES:
                    continue

                conf = round(float(boxes.conf[i].item()), 3)
                track_id = int(boxes.id[i].item()) if boxes.id is not None else -1
                bbox = [round(x, 1) for x in boxes.xyxy[i].tolist()]

                detections.append(
                    {
                        "label": label,
                        "track_id": track_id,
                        "confidence": conf,
                        "bbox": bbox,
                    }
                )

        return {
            "has_objects": len(detections) > 0,
            "detected_labels": list({d["label"] for d in detections}),
            "detections": detections,
        }
