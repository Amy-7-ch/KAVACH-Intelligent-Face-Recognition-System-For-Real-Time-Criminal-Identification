import time
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO


class SuspiciousActivityDetector:
    """
    Suspicious-activity detector using YOLOv8 + simple motion / spatial heuristics.

    Detects:
      - Weapon-like objects       -> "Weapon"
      - Phone near head           -> "Phone Use"
      - Multiple phones / people  -> "Group Phone Use"
      - Loitering (staying long in same area)
      - Abnormal group behavior (tight crowd with motion)
      - Sudden running (large motion + big position shifts)

    Returns events with:
      {
        "type": "Weapon" / "Loitering" / ...,
        "bbox": [x1, y1, x2, y2],
        "score": suspicious_score (0–100),
        "risk_level": "Low" / "Medium" / "High",
        "details": { ... }
      }
    """

    def __init__(self, model_path: str = "yolov8n.pt", conf_thres: float = 0.4):
        self.model = YOLO(model_path)
        self.conf_thres = conf_thres

        # COCO class name mapping
        self.class_names = self.model.names

        # Class ID groups
        self.person_class_ids = [i for i, n in self.class_names.items() if n == "person"]
        self.phone_class_ids = [
            i for i, n in self.class_names.items()
            if n in ("cell phone", "mobile phone", "phone")
        ]
        # Approximate "weapon-like" classes (for demo – use a weapon-trained model in real systems)
        self.weapon_class_ids = [
            i for i, n in self.class_names.items()
            if n in ("knife", "sports ball", "baseball bat", "baseball bat")
        ]

        # State for motion and temporal analysis
        self.previous_gray = None
        self.previous_timestamp = None
        self.prev_person_centers = []

        # Grid-based loitering detection
        self.grid_rows = 3
        self.grid_cols = 3
        self.grid_times = defaultdict(float)        # cell_id -> accumulated seconds
        self.grid_last_seen = {}                    # cell_id -> last timestamp
        self.grid_last_alert = {}                   # cell_id -> last alert timestamp

        # Thresholds (heuristic)
        self.MOTION_BASELINE = 5.0          # minimal motion to consider "moving"
        self.MOTION_HIGH = 20.0            # strong motion for running / fight
        self.LOITER_THRESHOLD = 20.0       # seconds in same grid cell → loitering
        self.LOITER_RE_ALERT = 20.0        # seconds before new loiter alert in same cell
        self.RUN_DISTANCE_THRESHOLD = 60.0 # avg center shift in px -> running-like

        # Global threshold for reporting suspicious events
        self.MIN_SUSPICIOUS_SCORE = 30.0   # below this, event is ignored

    # ---------- internal helpers ----------

    @staticmethod
    def _risk_from_score(score: float) -> str:
        if score >= 70.0:
            return "High"
        elif score >= 40.0:
            return "Medium"
        else:
            return "Low"

    def _update_motion(self, gray, timestamp):
        motion_score = 0.0
        if self.previous_gray is not None:
            diff = cv2.absdiff(gray, self.previous_gray)
            motion_score = float(diff.mean())
        self.previous_gray = gray

        if self.previous_timestamp is None:
            dt = 0.1
        else:
            dt = max(0.01, float(timestamp - self.previous_timestamp))
        self.previous_timestamp = timestamp

        return motion_score, dt

    def _cell_id_for_point(self, x, y, width, height):
        col_width = width / self.grid_cols
        row_height = height / self.grid_rows

        col = int(x / col_width)
        row = int(y / row_height)

        col = max(0, min(self.grid_cols - 1, col))
        row = max(0, min(self.grid_rows - 1, row))

        return row * self.grid_cols + col

    # ---------- main API ----------

    def analyze_frame(self, frame_bgr, timestamp=None):
        """
        Analyze a BGR frame and return a list of suspicious events.
        """
        events = []

        if frame_bgr is None or frame_bgr.size == 0:
            return events

        if timestamp is None:
            timestamp = time.time()

        height, width = frame_bgr.shape[:2]

        # 1) Motion estimation
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        motion_score, dt = self._update_motion(gray, timestamp)

        # 2) YOLO object detection
        results = self.model(frame_bgr, verbose=False)[0]
        boxes = results.boxes

        if boxes is None or len(boxes) == 0:
            # Even if no detections, decay loitering timers
            self._decay_loitering(timestamp)
            self.prev_person_centers = []
            return events

        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        persons = []
        phones = []
        weapons = []

        for (x1, y1, x2, y2), cid, conf in zip(xyxy, cls_ids, confs):
            if conf < self.conf_thres:
                continue

            bbox = [int(x1), int(y1), int(x2), int(y2)]
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0

            if cid in self.person_class_ids:
                persons.append({"bbox": bbox, "conf": float(conf), "center": (cx, cy)})
            elif cid in self.phone_class_ids:
                phones.append({"bbox": bbox, "conf": float(conf), "center": (cx, cy)})
            elif cid in self.weapon_class_ids:
                weapons.append({"bbox": bbox, "conf": float(conf), "class_id": cid, "center": (cx, cy)})

        # 3) LOITERING: people staying in same grid cell for a long time
        loiter_events = self._detect_loitering(persons, width, height, dt, timestamp)
        events.extend(loiter_events)

        # 4) WEAPON suspicion
        for w in weapons:
            base = 80.0
            conf_bonus = w["conf"] * 20.0
            motion_bonus = min(20.0, (motion_score / self.MOTION_HIGH) * 20.0)
            score = min(100.0, base + conf_bonus + motion_bonus)

            risk = self._risk_from_score(score)
            if score >= self.MIN_SUSPICIOUS_SCORE:
                events.append(
                    {
                        "type": "Weapon",
                        "bbox": w["bbox"],
                        "score": score,
                        "risk_level": risk,
                        "details": {
                            "class_name": self.class_names.get(w["class_id"], "weapon-like"),
                            "motion_score": motion_score,
                        },
                    }
                )

        # 5) PHONE USE suspicion (phone near head/upper body)
        phone_events, phone_pairs = self._detect_phone_use(persons, phones)
        for ev in phone_events:
            # Score phone use: lower risk, but still interesting
            base = 25.0
            conf_bonus = ev["phone_conf"] * 30.0
            score = min(100.0, base + conf_bonus)
            risk = self._risk_from_score(score)

            if score >= self.MIN_SUSPICIOUS_SCORE:
                events.append(
                    {
                        "type": "Phone Use",
                        "bbox": ev["bbox"],
                        "score": score,
                        "risk_level": risk,
                        "details": {
                            "person_conf": ev["person_conf"],
                            "phone_conf": ev["phone_conf"],
                        },
                    }
                )

        # 6) GROUP PHONE USE: multiple people on phones at same time
        if len(phone_pairs) >= 2:
            # Union bounding box
            xs1 = [p["bbox"][0] for p in phone_pairs]
            ys1 = [p["bbox"][1] for p in phone_pairs]
            xs2 = [p["bbox"][2] for p in phone_pairs]
            ys2 = [p["bbox"][3] for p in phone_pairs]
            gx1, gy1, gx2, gy2 = int(min(xs1)), int(min(ys1)), int(max(xs2)), int(max(ys2))

            base = 45.0
            score = min(100.0, base + len(phone_pairs) * 5.0)
            risk = self._risk_from_score(score)

            if score >= self.MIN_SUSPICIOUS_SCORE:
                events.append(
                    {
                        "type": "Group Phone Use",
                        "bbox": [gx1, gy1, gx2, gy2],
                        "score": score,
                        "risk_level": risk,
                        "details": {
                            "num_phones": len(phone_pairs),
                        },
                    }
                )

        # 7) ABNORMAL GROUP BEHAVIOR (tight crowd + motion)
        group_events = self._detect_abnormal_group(persons, motion_score, width, height)
        events.extend(group_events)

        # 8) SUDDEN RUNNING (big motion + large center displacement)
        run_events = self._detect_running(persons, motion_score)
        events.extend(run_events)

        return events

    # ---------- specific detectors ----------

    def _decay_loitering(self, timestamp):
        # Optional decay/cleanup of loitering data for cells not seen recently
        to_reset = []
        for cell_id, last_seen in self.grid_last_seen.items():
            if timestamp - last_seen > 30.0:
                to_reset.append(cell_id)
        for cid in to_reset:
            self.grid_times[cid] = 0.0

    def _detect_loitering(self, persons, width, height, dt, timestamp):
        events = []
        if not persons:
            self._decay_loitering(timestamp)
            return events

        from collections import defaultdict as dd
        cell_to_indices = dd(list)

        for idx, p in enumerate(persons):
            cx, cy = p["center"]
            cell_id = self._cell_id_for_point(cx, cy, width, height)
            cell_to_indices[cell_id].append(idx)

        # Update timers and generate events when threshold exceeded
        for cell_id, idx_list in cell_to_indices.items():
            self.grid_times[cell_id] += dt
            self.grid_last_seen[cell_id] = timestamp
            dwell = self.grid_times[cell_id]

            if dwell >= self.LOITER_THRESHOLD:
                last_alert = self.grid_last_alert.get(cell_id, 0.0)
                if timestamp - last_alert >= self.LOITER_RE_ALERT:
                    # Build group bbox
                    xs1 = [persons[i]["bbox"][0] for i in idx_list]
                    ys1 = [persons[i]["bbox"][1] for i in idx_list]
                    xs2 = [persons[i]["bbox"][2] for i in idx_list]
                    ys2 = [persons[i]["bbox"][3] for i in idx_list]
                    gx1, gy1, gx2, gy2 = int(min(xs1)), int(min(ys1)), int(max(xs2)), int(max(ys2))

                    # Score loitering based on time
                    base = 50.0
                    extra = min(30.0, (dwell - self.LOITER_THRESHOLD) * 2.0)  # +2 score per extra second
                    score = min(100.0, base + extra)
                    risk = self._risk_from_score(score)

                    if score >= self.MIN_SUSPICIOUS_SCORE:
                        events.append(
                            {
                                "type": "Loitering",
                                "bbox": [gx1, gy1, gx2, gy2],
                                "score": score,
                                "risk_level": risk,
                                "details": {
                                    "dwell_seconds": dwell,
                                    "num_persons": len(idx_list),
                                },
                            }
                        )
                        self.grid_last_alert[cell_id] = timestamp

        return events

    def _detect_phone_use(self, persons, phones):
        """
        Link phones to nearest person's head/upper body area.
        Returns:
          - list of events (with bbox + conf)
          - list of "phone_pairs" (combined bbox) for group-phone detection
        """
        events = []
        phone_pairs = []

        for ph in phones:
            px1, py1, px2, py2 = ph["bbox"]
            phone_cx = (px1 + px2) / 2.0
            phone_cy = (py1 + py2) / 2.0

            best_idx = -1
            best_dist = float("inf")

            for i, person in enumerate(persons):
                x1, y1, x2, y2 = person["bbox"]
                pw = x2 - x1
                phgt = y2 - y1

                if not (x1 <= phone_cx <= x2):
                    continue

                # top 60% of body as "head / upper body" zone
                if not (y1 <= phone_cy <= y1 + 0.6 * phgt):
                    continue

                pcx = (x1 + x2) / 2.0
                pcy = (y1 + y2) / 2.0
                d = ((phone_cx - pcx) ** 2 + (phone_cy - pcy) ** 2) ** 0.5

                if d < best_dist:
                    best_dist = d
                    best_idx = i

            if best_idx != -1:
                person = persons[best_idx]
                # Combine person + phone into one bbox
                cx1 = int(min(person["bbox"][0], px1))
                cy1 = int(min(person["bbox"][1], py1))
                cx2 = int(max(person["bbox"][2], px2))
                cy2 = int(max(person["bbox"][3], py2))

                events.append(
                    {
                        "bbox": [cx1, cy1, cx2, cy2],
                        "person_conf": person["conf"],
                        "phone_conf": ph["conf"],
                    }
                )

                phone_pairs.append({"bbox": [cx1, cy1, cx2, cy2]})

        return events, phone_pairs

    def _detect_abnormal_group(self, persons, motion_score, width, height):
        events = []
        n = len(persons)
        if n < 3:
            return events

        centers = [p["center"] for p in persons]
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dx = centers[i][0] - centers[j][0]
                dy = centers[i][1] - centers[j][1]
                d = (dx ** 2 + dy ** 2) ** 0.5
                dists.append(d)

        if not dists:
            return events

        avg_dist = float(np.mean(dists))
        compact_threshold = 0.25 * min(width, height)

        if avg_dist < compact_threshold and motion_score > self.MOTION_BASELINE:
            xs1 = [p["bbox"][0] for p in persons]
            ys1 = [p["bbox"][1] for p in persons]
            xs2 = [p["bbox"][2] for p in persons]
            ys2 = [p["bbox"][3] for p in persons]
            gx1, gy1, gx2, gy2 = int(min(xs1)), int(min(ys1)), int(max(xs2)), int(max(ys2))

            base = 55.0
            group_bonus = min(15.0, n * 3.0)
            motion_bonus = min(20.0, (motion_score / self.MOTION_HIGH) * 20.0)
            score = min(100.0, base + group_bonus + motion_bonus)
            risk = self._risk_from_score(score)

            if score >= self.MIN_SUSPICIOUS_SCORE:
                events.append(
                    {
                        "type": "Abnormal Group Behavior",
                        "bbox": [gx1, gy1, gx2, gy2],
                        "score": score,
                        "risk_level": risk,
                        "details": {
                            "num_persons": n,
                            "avg_distance": avg_dist,
                            "motion_score": motion_score,
                        },
                    }
                )

        return events

    def _detect_running(self, persons, motion_score):
        events = []
        centers = [p["center"] for p in persons]

        if not centers:
            self.prev_person_centers = []
            return events

        avg_disp = 0.0
        if self.prev_person_centers:
            dists = []
            for cx, cy in centers:
                # distance to nearest previous center
                min_d = float("inf")
                for px, py in self.prev_person_centers:
                    d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                    if d < min_d:
                        min_d = d
                if min_d < float("inf"):
                    dists.append(min_d)
            if dists:
                avg_disp = float(np.mean(dists))

        self.prev_person_centers = centers

        if avg_disp > self.RUN_DISTANCE_THRESHOLD and motion_score > self.MOTION_HIGH:
            xs1 = [p["bbox"][0] for p in persons]
            ys1 = [p["bbox"][1] for p in persons]
            xs2 = [p["bbox"][2] for p in persons]
            ys2 = [p["bbox"][3] for p in persons]
            gx1, gy1, gx2, gy2 = int(min(xs1)), int(min(ys1)), int(max(xs2)), int(max(ys2))

            base = 60.0
            motion_bonus = min(25.0, (motion_score / (self.MOTION_HIGH * 2.0)) * 25.0)
            dist_bonus = min(15.0, (avg_disp / (self.RUN_DISTANCE_THRESHOLD * 2.0)) * 15.0)
            score = min(100.0, base + motion_bonus + dist_bonus)
            risk = self._risk_from_score(score)

            if score >= self.MIN_SUSPICIOUS_SCORE:
                events.append(
                    {
                        "type": "Sudden Running",
                        "bbox": [gx1, gy1, gx2, gy2],
                        "score": score,
                        "risk_level": risk,
                        "details": {
                            "avg_center_displacement": avg_disp,
                            "motion_score": motion_score,
                        },
                    }
                )

        return events