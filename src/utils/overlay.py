# src/utils/overlay.py
import cv2

def draw_boxes(frame, detections):
    """Draw bounding boxes and labels for YOLO detections."""
    for d in detections:
        x1, y1, x2, y2 = map(int, d["xyxy"])
        cls = d["cls"]
        conf = d["conf"]
        color = (0, 255, 255) if cls == "traffic light" else (0, 140, 255) if "sign" in cls else (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{cls} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

def draw_speed_bar(frame, v_kmh, v_max=40):
    """Draw a vertical speed bar on the right edge of the frame."""
    h, w = frame.shape[:2]
    bar_w, bar_h = 20, int(h * 0.6)
    x = w - bar_w - 10
    y = int(h * 0.2)
    cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (200, 200, 200), 2)
    filled = int((v_kmh / max(v_max, 1e-6)) * (bar_h - 4))
    filled = max(0, min(filled, bar_h - 4))
    cv2.rectangle(frame, (x + 2, y + bar_h - 2 - filled), (x + bar_w - 2, y + bar_h - 2), (0, 255, 0), -1)
    cv2.putText(frame, f"{v_kmh:.0f} km/h", (x - 70, y + bar_h + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

def draw_state(frame, state):
    """Draw the current driving state at the top."""
    color = (0, 255, 0) if state == "ADVANCE" else (0, 255, 255) if state == "WARNING" else (0, 0, 255)
    text = f"STATE: {state}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
