# src/detection/yolo.py
from ultralytics import YOLO

INTERESTING = {
    "person",
    "traffic light", "stop sign", "traffic sign",
    "car", "truck", "bus", "motorcycle", "bicycle",
}

class Detector:
    """
    Thin wrapper around YOLOv8. Returns a list of dicts:
      { 'xyxy': [x1,y1,x2,y2], 'cls': 'person/traffic light/stop sign/...', 'conf': 0.00 }
    """
    def __init__(self, model_name: str = "yolov8n.pt", imgsz: int = 640, conf: float = 0.30, iou: float = 0.45):
        self.model = YOLO(model_name)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.names = self.model.names  # id -> class name

    def __call__(self, frame):
        # BGR frame in, YOLO handles resizing
        res = self.model.predict(source=frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, verbose=False)[0]
        dets = []
        for b in res.boxes:
            cls_id = int(b.cls.item())
            name = self.names.get(cls_id, str(cls_id))
            if name in INTERESTING:
                dets.append({
                    "xyxy": b.xyxy.squeeze().tolist(),
                    "cls": name,
                    "conf": float(b.conf.item()),
                })
        return dets
