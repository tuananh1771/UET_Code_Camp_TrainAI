import argparse
import os
import time
from collections import deque
from typing import List, Tuple, Dict

import cv2
import numpy as np
from ultralytics import YOLO
from shapely.geometry import Point, Polygon

# ----------------------------
# Simple IOU-based tracker
# ----------------------------
def iou_xyxy(a, b):
    # a,b: [x1,y1,x2,y2]
    xA = max(a[0], b[0])
    yA = max(a[1], b[1])
    xB = min(a[2], b[2])
    yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    areaB = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = areaA + areaB - inter + 1e-6
    return inter / union

class SimpleTracker:
    def __init__(self, iou_thresh=0.3, max_lost=30):
        self.next_id = 1
        self.tracks = {}   # id -> {'bbox': [x1,y1,x2,y2], 'lost': 0, 'history': deque}
        self.iou_thresh = iou_thresh
        self.max_lost = max_lost

    def update(self, detections: List[List[float]]) -> Dict[int, List[float]]:
        """
        detections: list of [x1,y1,x2,y2,score]
        return: id -> [x1,y1,x2,y2,score]
        """
        updated = {}
        unmatched_dets = set(range(len(detections)))
        # first, try to match existing tracks
        for tid, t in list(self.tracks.items()):
            best_iou, best_j = 0.0, -1
            for j in unmatched_dets:
                iou = iou_xyxy(t['bbox'], detections[j][:4])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= self.iou_thresh:
                self.tracks[tid]['bbox'] = detections[best_j][:4]
                self.tracks[tid]['lost'] = 0
                updated[tid] = detections[best_j]
                unmatched_dets.remove(best_j)
            else:
                # lost track
                self.tracks[tid]['lost'] += 1
                if self.tracks[tid]['lost'] <= self.max_lost:
                    updated[tid] = [*self.tracks[tid]['bbox'], 0.0]
                else:
                    del self.tracks[tid]

        # create new tracks for unmatched detections
        for j in unmatched_dets:
            self.tracks[self.next_id] = {
                'bbox': detections[j][:4],
                'lost': 0,
                'history': deque(maxlen=8),
            }
            updated[self.next_id] = detections[j]
            self.next_id += 1

        # keep small history (centers)
        for tid, det in updated.items():
            x1, y1, x2, y2 = det[:4]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            self.tracks[tid]['history'].append((cx, cy))

        return updated

# ----------------------------
# ROI drawing helpers
# ----------------------------
drawing = False
roi_points = []

def mouse_draw(event, x, y, flags, param):
    global drawing, roi_points
    if event == cv2.EVENT_LBUTTONDOWN:
        roi_points.append((x, y))

def draw_roi_window(frame, current_pts):
    temp = frame.copy()
    if len(current_pts) > 0:
        for i, pt in enumerate(current_pts):
            cv2.circle(temp, pt, 4, (0, 255, 255), -1)
            if i > 0:
                cv2.line(temp, current_pts[i-1], pt, (0, 255, 255), 2)
    if len(current_pts) > 2:
        cv2.polylines(temp, [np.array(current_pts, dtype=np.int32)], True, (0, 255, 0), 2)
    cv2.putText(temp, "Click de tao da giac ROI (ENTER de luu, R de xoa, ESC de huy)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 220, 50), 2)
    return temp

def get_polygon_mask(frame_shape, polygon_pts):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    if polygon_pts is not None and len(polygon_pts) >= 3:
        cv2.fillPoly(mask, [np.array(polygon_pts, dtype=np.int32)], 255)
    return mask

# ----------------------------
# COUNTING LOGIC
# ----------------------------
class BasketCounter:
    def __init__(self, polygon_pts: List[Tuple[int,int]]):
        self.poly = Polygon(polygon_pts) if polygon_pts and len(polygon_pts) >= 3 else None
        self.ids_inside = set()

    def update_ids(self, tracked: Dict[int, List[float]]):
        """
        tracked: id -> [x1,y1,x2,y2,score]
        Rule: nếu center nằm trong polygon => tính là "đang trong giỏ".
        """
        current_inside = set()
        for tid, det in tracked.items():
            x1, y1, x2, y2 = det[:4]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if self.poly is not None and self.poly.contains(Point(cx, cy)):
                current_inside.add(tid)

        # cập nhật tập id đang ở trong
        self.ids_inside = current_inside

    @property
    def current_count(self):
        return len(self.ids_inside)

# ----------------------------
# TRAIN
# ----------------------------
def train(args):
    model = YOLO(args.base if args.base else "yolov8n.pt")  # có thể đổi sang yolov8s.pt nếu GPU tốt
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device
    )
    print("Training finished. Check runs/detect/train*/weights/best.pt")

# ----------------------------
# COUNT (REALTIME)
# ----------------------------
def count_realtime(args):
    # Load weights
    global roi_points 
    model = YOLO(args.weights if args.weights else "yolov8n.pt")

    # Video source
    src = args.source
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src)

    if not cap.isOpened():
        print("Khong mo duoc nguon video. Kiem tra --source")
        return

    # Load or draw ROI
    roi_file = args.roi if args.roi else "basket_roi.npy"
    polygon_pts = None
    if os.path.exists(roi_file):
        polygon_pts = [tuple(p) for p in np.load(roi_file).tolist()]
        print(f"Loaded ROI from {roi_file}: {polygon_pts}")

    tracker = SimpleTracker(iou_thresh=0.3, max_lost=30)
    basket = BasketCounter(polygon_pts)

    cv2.namedWindow("Basket Counter", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Basket Counter", mouse_draw)

    last_infer = 0
    infer_interval = max(1, int(args.fps_skip))  # số khung bỏ qua giữa các lần detect
    frame_idx = 0

    classes_filter = None
    if args.classes:
        # vd: --classes 0,39 (những id class theo dataset bạn dùng)
        classes_filter = [int(x) for x in args.classes.split(",")]

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        h, w = frame.shape[:2]

        # Vẽ ROI hiện có
        if basket.poly is None:
            view = draw_roi_window(frame, roi_points)
        else:
            view = frame.copy()

            cv2.polylines(view, [np.array(list(basket.poly.exterior.coords), dtype=np.int32)], True, (0, 255, 0), 2)

        detections = []
        # Chạy detect theo nhịp (giảm tải)
        if frame_idx % infer_interval == 0:
            results = model.predict(
                view,  # hoặc frame
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                verbose=False,
                device=args.device
            )

            # Lấy bbox ở định dạng xyxy
            for r in results:
                if r.boxes is None:
                    continue
                boxes = r.boxes.xyxy.cpu().numpy()
                scores = r.boxes.conf.cpu().numpy()
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                for box, sc, cid in zip(boxes, scores, cls_ids):
                    if classes_filter is not None and cid not in classes_filter:
                        continue
                    x1, y1, x2, y2 = box.tolist()
                    detections.append([x1, y1, x2, y2, float(sc)])

        # Update tracker
        tracked = tracker.update(detections)

        # Update basket membership
        if basket.poly is not None:
            basket.update_ids(tracked)

        # Draw tracked boxes & centers
        for tid, det in tracked.items():
            x1, y1, x2, y2 = map(int, det[:4])
            cx, cy = int((x1 + x2)/2), int((y1 + y2)/2)
            color = (0, 200, 0) if (basket.poly and basket.poly.contains(Point(cx, cy))) else (0, 0, 200)
            cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            cv2.circle(view, (cx, cy), 4, color, -1)
            cv2.putText(view, f"ID {tid}", (x1, max(0, y1-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # HUD
        cv2.rectangle(view, (0,0), (340, 90), (0,0,0), -1)
        cv2.putText(view, f"Count in basket: {basket.current_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(view, f"Press B: draw ROI | R: reset ROI | S: save ROI | Q: quit",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)

        cv2.imshow("Basket Counter", view)
        key = cv2.waitKey(1) & 0xFF

        # Shortcuts
        if key in [ord('q'), 27]:  # q or ESC
            break
        elif key in [ord('b')]:  # start/continue drawing ROI
            # Click để thêm điểm; ENTER để lưu
            pass
        elif key in [13]:  # ENTER -> save current drawn ROI as active
            if len(roi_points) >= 3:
                polygon_pts = roi_points.copy()
                np.save(roi_file, np.array(polygon_pts, dtype=np.int32))
                basket = BasketCounter(polygon_pts)
                roi_points = []
                print(f"ROI saved to {roi_file}")
        elif key in [ord('s')]:
            if basket.poly is not None:
                pts = np.array(list(basket.poly.exterior.coords), dtype=np.int32)[:-1]  # remove closing point
                np.save(roi_file, pts)
                print(f"ROI saved to {roi_file}")
        elif key in [ord('r')]:
            roi_points = []
            basket = BasketCounter(None)
            if os.path.exists(roi_file):
                os.remove(roi_file)
            print("ROI cleared. Press B and click to redraw.")

    cap.release()
    cv2.destroyAllWindows()

# ----------------------------
# MAIN
# ----------------------------
def main():
    parser = argparse.ArgumentParser("Basket Counter - Train & Count")
    parser.add_argument("--mode", choices=["train","count"], required=True, help="train: huan luyen; count: dem thuc te")
    # train
    parser.add_argument("--data", type=str, help="path toi data.yaml (Ultralytics format)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--base", type=str, default=None, help="weights base (vd: yolov8n.pt)")
    # common
    parser.add_argument("--device", type=str, default=None, help="cpu | 0 | 0,1 ...")
    # count
    parser.add_argument("--weights", type=str, help="duong dan weights .pt de suy dien (best.pt hoac yolov8n.pt)")
    parser.add_argument("--source", type=str, default="0", help="0 (webcam) hoac URL (vd: http://ip:8080/video)")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--fps_skip", type=int, default=2, help="nhay frame de giam tai, vd 2=detect moi 2 khung")
    parser.add_argument("--classes", type=str, default=None, help="loc theo class id, vd: 0,39")
    parser.add_argument("--roi", type=str, default=None, help="file npy luu ROI")
    args = parser.parse_args()

    if args.mode == "train":
        if not args.data:
            raise SystemExit("Can --data data.yaml khi --mode train")
        train(args)
    else:
        if not args.weights:
            print("Khong chi dinh --weights, se dung yolov8n.pt (pretrained COCO).")
        count_realtime(args)

if __name__ == "__main__":
    main()
