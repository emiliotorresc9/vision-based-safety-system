# run.py — Config-driven: YOLO + Persistence + TTC + console + overlays + CSV 
import time, os, csv, yaml
import cv2
import numpy as np
from math import isinf
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.console import Console

from src.detection.yolo import Detector
from src.utils.overlay import draw_boxes, draw_state   # sin barra de velocidad
from src.decision.risk import DistanceEstimator, ttc

console = Console()
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle"}

#tempral smoothing
def iou(boxA, boxB):
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    a = max(0, (ax2 - ax1)) * max(0, (ay2 - ay1))
    b = max(0, (bx2 - bx1)) * max(0, (by2 - by1))
    return inter / max(1e-6, a + b - inter)

class Persistence:
    def __init__(self, iou_thr=0.3, need=3, forget=3):
        self.iou_thr = iou_thr
        self.need = need
        self.forget = forget
        self.tracks = {}  # class_name -> list of {box, hits, misses}

    def update(self, cls_name, boxes):
        tracks = self.tracks.setdefault(cls_name, [])
        used = set()
        for box in boxes:
            best_i, best_iou = -1, 0.0
            for i, tr in enumerate(tracks):
                if i in used:
                    continue
                j = iou(tr["box"], box)
                if j > best_iou:
                    best_i, best_iou = i, j
            if best_i != -1 and best_iou >= self.iou_thr:
                tracks[best_i]["box"] = box
                tracks[best_i]["hits"] += 1
                tracks[best_i]["misses"] = 0
                used.add(best_i)
            else:
                tracks.append({"box": box, "hits": 1, "misses": 0})
        for i, tr in enumerate(tracks):
            if i not in used:
                tr["misses"] += 1
        self.tracks[cls_name] = [tr for tr in tracks if tr["misses"] < self.forget]

    def stable_boxes(self, cls_name):
        return [tr["box"] for tr in self.tracks.get(cls_name, []) if tr["hits"] >= self.need]

# ---------------------- UI (console) ----------------------
def status_table(frame_idx, fps, state, signs, peds, vehicles, tl_color, ttc_val):
    t = Table.grid(expand=True)
    t.add_row(f"[bold]Frame:[/bold] {frame_idx}", f"[bold]FPS:[/bold] {fps:.1f}")
    t.add_row(f"[bold]Status:[/bold] {state}", f"[bold]TTC:[/bold] {'∞' if isinf(ttc_val) else f'{ttc_val:.2f} s'}")
    t.add_row(f"[bold]Pedestrians:[/bold] {peds}", f"[bold]Vehicles:[/bold] {vehicles}")
    t.add_row(f"[bold]Traffic light:[/bold] {tl_color or '—'}")
    t.add_row(f"[bold]Signs:[/bold] {', '.join(signs) if signs else '—'}")
    return Panel(t, title="Vision-Based Safety & Decision", border_style="cyan")

# ---------------------- Traffic light color (HSV heuristic) ----------------------
def tl_color_hsv(frame, box):
    """Heurística simple: top=red, mid=yellow, bottom=green."""
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    h = hsv.shape[0]
    third = max(1, h // 3)
    top = hsv[0:third, :, :]
    mid = hsv[third:2*third, :, :]
    bot = hsv[2*third:, :, :]

    def pct(mask):  # percentage of real pixels 
        return int(np.mean(mask) * 100)

    H, S, V = None, None, None
    def split(part):
        nonlocal H, S, V
        H, S, V = cv2.split(part)
        return H, S, V

    H,S,V = split(top)
    red_top = pct(((H <= 10) | (H >= 170)) & (S > 80) & (V > 80))
    H,S,V = split(mid)
    yellow_mid = pct((H >= 20) & (H <= 35) & (S > 80) & (V > 80))
    H,S,V = split(bot)
    green_bot = pct((H >= 45) & (H <= 95) & (S > 80) & (V > 80))

    scores = {"Red": red_top, "Yellow": yellow_mid, "Green": green_bot}
    color, val = max(scores.items(), key=lambda kv: kv[1])
    return color if val >= 2 else None  # ≥2% pixeles activados

# ---------------------- Main ----------------------
def main(video_path=None, save_path=None, cfg_path="configs/base.yaml"):
    # 1) Cargar configuración
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    video_path = video_path or cfg["video_path"]
    save_path  = save_path  or cfg["save_path"]

    det_cfg = cfg.get("detector", {})
    dist_cfg = cfg.get("distance", {})
    ttc_cfg  = cfg.get("ttc", {})
    per_cfg  = cfg.get("persistence", {})

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        console.print(f"[red]Cannot open video: {video_path}[/red]")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    out = cv2.VideoWriter(save_path, fourcc, fps_in, (w, h))

    # Detector
    det = Detector(
        det_cfg.get("model", "yolov8n.pt"),
        imgsz=det_cfg.get("imgsz", 832),
        conf=det_cfg.get("conf", 0.20),
        iou=det_cfg.get("iou", 0.50),
    )

    # Estado
    state = "ADVANCE"
    fps_smooth = 0.0
    last = time.time()
    frame_idx = 0

    # Distancia + TTC
    dist = DistanceEstimator(
        k_ped=dist_cfg.get("k_ped", 6000.0),
        smooth=dist_cfg.get("smooth", 3),
    )
    T_WARN = ttc_cfg.get("warn", 3.0)
    T_STOP = ttc_cfg.get("stop", 1.2)
    EPS    = ttc_cfg.get("eps", 0.1)
    prev_z = None

    # persistence
    persist = Persistence(
        iou_thr=per_cfg.get("iou_thr", 0.30),
        need=per_cfg.get("need", 3),
        forget=per_cfg.get("forget", 3),
    )

    # CSV logging (no speed)
    csv_path = os.path.splitext(save_path)[0] + ".csv"
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame","time_s","fps","state",
        "peds_total","vehicles_total","tl_color","ttc_s","num_sign_boxes"
    ])
    t0 = time.time()

    with Live(refresh_per_second=8, console=console) as live:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            # dt/FPS (for TTC)
            now = time.time()
            dt = max(1e-6, now - last)
            last = now
            fps = 1.0 / dt
            fps_smooth = fps_smooth * 0.9 + fps * 0.1 if fps_smooth > 0 else fps

            # detections
            dets = det(frame)

            # counter
            peds_total = sum(1 for d in dets if d["cls"] == "person")
            vehicles_total = sum(1 for d in dets if d["cls"] in VEHICLE_CLASSES)

            # signals
            sign_boxes = []
            for d in dets:
                if d["cls"] in {"stop sign", "traffic sign"}:
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    sign_boxes.append([x1, y1, x2, y2])
            persist.update("sign", sign_boxes)
            stable_signs = persist.stable_boxes("sign")
            signs = ["stop/traffic sign"] if stable_signs else []

            # traffic lights
            light_boxes = []
            for d in dets:
                if d["cls"] == "traffic light":
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    light_boxes.append([x1, y1, x2, y2])
            persist.update("light", light_boxes)
            stable_lights = persist.stable_boxes("light")

            # colour of traffic light
            tl_color = None
            if stable_lights:
                biggest = max(stable_lights, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
                tl_color = tl_color_hsv(frame, biggest)

            # Pedestrians
            cx_mid = w // 2
            center_ped = None
            best_score = -1
            for d in dets:
                if d["cls"] != "person":
                    continue
                x1, y1, x2, y2 = [int(v) for v in d["xyxy"]]
                cx = (x1 + x2) // 2
                bbox_h = y2 - y1
                off_center = abs(cx - cx_mid) / max(1, w)
                score = bbox_h - 200 * off_center
                if score > best_score:
                    best_score = score
                    center_ped = (x1, y1, x2, y2, bbox_h)

            # distance and ttc
            ttc_val = float("inf")
            if center_ped is not None:
                _, _, _, _, bbox_h = center_ped
                z_now = dist.estimate("center_ped", bbox_h)  # meters aprox
                ttc_val = ttc(z_now, prev_z, dt, eps=EPS)
                prev_z = z_now
            else:
                prev_z = None

            # ------------------ FSM (sin velocidad) ------------------
            # STOP: red light or ped close
            if (tl_color == "Red") or (ttc_val < T_STOP):
                next_state = "STOP"
            # WARNING: any presence  
            elif (ttc_val < T_WARN) or (peds_total > 0) or (vehicles_total > 0) or stable_signs or stable_lights or (tl_color == "Yellow"):
                next_state = "WARNING"
            else: 
                # no relevance presence of other vehicles, pedestrians or objects. 
                next_state = "ADVANCE"

            state = next_state

            # draw
            dets_to_draw = []
            for d in dets:
                if d["cls"] == "person" or d["cls"] in VEHICLE_CLASSES:
                    dets_to_draw.append(d)
                elif d["cls"] in {"stop sign", "traffic sign"}:
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    if any(iou([x1, y1, x2, y2], b) >= 0.3 for b in stable_signs):
                        dets_to_draw.append(d)
                elif d["cls"] == "traffic light":
                    x1, y1, x2, y2 = map(int, d["xyxy"])
                    if any(iou([x1, y1, x2, y2], b) >= 0.3 for b in stable_lights):
                        dets_to_draw.append(d)

            draw_boxes(frame, dets_to_draw)
            draw_state(frame, state)

            out.write(frame)
            live.update(status_table(frame_idx, fps_smooth, state, signs, peds_total, vehicles_total, tl_color, ttc_val))

            # CSV row
            csv_writer.writerow([
                frame_idx,
                f"{time.time()-t0:.3f}",
                f"{fps_smooth:.2f}",
                state,
                peds_total,
                vehicles_total,
                tl_color or "",
                ("inf" if isinf(ttc_val) else f"{ttc_val:.3f}"),
                len(stable_signs),
            ])

    cap.release()
    out.release()
    csv_file.close()
    console.print(f"[green]Saved:[/green] {save_path}")
    console.print(f"[green]CSV:[/green]   {csv_path}")

if __name__ == "__main__":
    main()
