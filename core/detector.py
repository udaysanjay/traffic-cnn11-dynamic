from ultralytics import YOLO

class TrafficDetector:
    def __init__(self, model_variant: str = "yolov8n.pt"):
        """
        Initializes the YOLO architecture. 
        Ultralytics handles weights checking and down-loading automatically.
        """
        self.model = YOLO(model_variant)
        # Class map lookup string IDs for the COCO dataset
        self.target_classes = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

    def process_frame(self, frame):
        """
        Runs object detection on an inbound video frame.
        Returns a list of structured prediction dictionaries.
        """
        results = self.model(frame, verbose=False)[0]
        detections = []
        
        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            
            # Filter specifically for target traffic classes with a confidence threshold
            if cls_id in self.target_classes and conf > 0.25:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append({
                    "class": self.target_classes[cls_id],
                    "bbox": [x1, y1, x2, y2],
                    "confidence": conf
                })
        return detections