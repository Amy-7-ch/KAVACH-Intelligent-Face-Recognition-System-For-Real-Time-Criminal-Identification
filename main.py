import os
import sys
import time
import pickle
from collections import defaultdict
from datetime import datetime
from threading import Thread  # For non-blocking email sending

import cv2
import face_recognition
import numpy as np

# Enable OpenCV internal optimizations for smoother performance
cv2.setUseOptimized(True)

# Make src/ importable when running from the project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from excel_logger import ExcelLogger
from alert_system import AlertSystem
from face_quality import evaluate_face_quality, align_face
from email_notifier import EmailNotifier

# ----------------- PATHS & CONSTANTS -----------------

ENCODINGS_PATH = os.path.join(BASE_DIR, "encodings", "encodings.pickle")
EXCEL_LOG_PATH = os.path.join(BASE_DIR, "logs", "detection_log.xlsx")
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots", "detected_faces")
CAMERA_ID = "CAM_1"

# --------- ACCURACY + HALF-FACE OPTIMIZATION SETTINGS ---------
# HOG = fast, good enough; CNN is more accurate but much slower (and may feel like it hangs on CPU)
FACE_DETECTOR_MODEL = "hog"          # change to "cnn" if you want maximum robustness and accept slower FPS
FACE_UPSAMPLE = 1

ENCODE_NUM_JITTERS = 1

# Slightly looser threshold & confidence for partial faces
FACE_MATCH_THRESHOLD = 0.55
MIN_CONFIDENCE_PERCENT = 70.0

CONFIRMATION_FRAMES = 2
ALERT_COOLDOWN_SECONDS = 30

DOWNSCALE_FACTOR = 0.5
INV_DOWNSCALE = 1.0 / DOWNSCALE_FACTOR


# ----------------- HELPER FUNCTIONS -----------------

def face_distance_to_confidence(face_distance: float, face_match_threshold: float = FACE_MATCH_THRESHOLD) -> float:
    """
    Convert a face distance (0.0 = same, 1.0 = very different) into a confidence score [0, 1].
    """
    if face_distance > face_match_threshold:
        range_ = (1.0 - face_match_threshold)
        linear_val = (1.0 - face_distance) / (range_ * 2.0)
        return float(linear_val)
    else:
        range_ = face_match_threshold
        linear_val = 1.0 - (face_distance / (range_ * 2.0))
        return float(linear_val + ((1.0 - linear_val) * ((1.0 - face_distance) / (range_ * 2.0))))


def load_encodings(encodings_path: str):
    """
    Load face encodings from encodings/encodings.pickle
    """
    if not os.path.exists(encodings_path):
        print(f"[ERROR] Encodings file not found at: {encodings_path}")
        print("Run src/encode_faces.py first to generate encodings from dataset/.")
        return np.empty((0, 128)), [], {}

    with open(encodings_path, "rb") as f:
        data = pickle.load(f)

    enc_list = data.get("encodings", [])
    known_encodings = np.array(enc_list, dtype="float32") if enc_list else np.empty((0, 128))
    known_names = data.get("names", [])
    risk_levels_list = data.get("risk_levels", ["High"] * len(known_names))

    risk_levels = {}
    for name, risk in zip(known_names, risk_levels_list):
        risk_levels[name] = risk

    print(f"[INFO] Loaded encodings for {len(known_encodings)} criminals.")
    return known_encodings, known_names, risk_levels


def open_camera():
    """
    Try multiple camera indices and APIs to robustly open webcam.
    """
    preferred_indices = [0, 1, 2]
    backends = []

    if os.name == "nt":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]

    for idx in preferred_indices:
        for api in backends:
            print(f"[INFO] Trying camera index {idx} with API {api}...")
            cap = cv2.VideoCapture(idx, api)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                cap.set(cv2.CAP_PROP_FPS, 30)
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                test_ret, _ = cap.read()
                if test_ret:
                    print(
                        f"[INFO] Opened camera index {idx} successfully at "
                        f"~{cap.get(cv2.CAP_PROP_FRAME_WIDTH)}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT)}."
                    )
                    return cap
                cap.release()
    return None


def send_email_async(email_notifier, **kwargs):
    Thread(target=email_notifier.send_criminal_alert, kwargs=kwargs, daemon=True).start()


# ----------------- MAIN LOOP -----------------

def main():
    known_encodings, known_names, risk_levels = load_encodings(ENCODINGS_PATH)
    if known_encodings.shape[0] == 0:
        return

    excel_logger = ExcelLogger(EXCEL_LOG_PATH)
    alert_system = AlertSystem(SNAPSHOT_DIR, camera_id=CAMERA_ID)
    email_notifier = EmailNotifier()

    cap = open_camera()
    if cap is None:
        print("[ERROR] Could not open any webcam. Check camera permissions and connections.")
        return

    verification_counters = defaultdict(int)
    last_alert_times = {}

    total_detections = 0
    criminal_detections = 0
    unknown_detections = 0

    frame_count = 0
    start_time = time.time()
    alert_display_frames = 0
    last_criminal_name = ""

    window_title = "Criminal Recognition (Dataset Encodings, Half-Face Support)"

    print("[INFO] Starting video stream. Press 'q' to quit.")
    print(
        f"[INFO] Face detector: {FACE_DETECTOR_MODEL}, threshold: {FACE_MATCH_THRESHOLD}, "
        f"min confidence: {MIN_CONFIDENCE_PERCENT}%"
    )
    print(f"[INFO] Downscale factor: {DOWNSCALE_FACTOR}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[ERROR] Failed to read from camera. Stopping.")
                break

            frame_count += 1
            now_ts = time.time()
            now_dt = datetime.now()

            # Small denoise for stability
            frame = cv2.bilateralFilter(frame, d=5, sigmaColor=50, sigmaSpace=50)

            # Downscale for speed
            small_frame = cv2.resize(
                frame,
                (0, 0),
                fx=DOWNSCALE_FACTOR,
                fy=DOWNSCALE_FACTOR,
            )
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            # Face detection
            face_locations_small = face_recognition.face_locations(
                rgb_small,
                model=FACE_DETECTOR_MODEL,
                number_of_times_to_upsample=FACE_UPSAMPLE,
            )

            face_landmarks_small = []
            if face_locations_small:
                face_landmarks_small = face_recognition.face_landmarks(rgb_small, face_locations_small)

            for face_loc_small, landmarks_small in zip(face_locations_small, face_landmarks_small):
                top_s, right_s, bottom_s, left_s = face_loc_small

                # Scale back to full frame coords
                top = int(top_s * INV_DOWNSCALE)
                right = int(right_s * INV_DOWNSCALE)
                bottom = int(bottom_s * INV_DOWNSCALE)
                left = int(left_s * INV_DOWNSCALE)
                face_location_full = (top, right, bottom, left)

                # Evaluate face quality for info (but we *do not* block recognition on it)
                quality_info = evaluate_face_quality(small_frame, face_loc_small, landmarks_small)
                quality_label = quality_info["label"]

                name = "Unknown"
                identity_type = "Unknown"
                risk_level = "Low"
                confidence_percent = 0.0
                is_criminal = False
                box_color = (0, 255, 0)  # green default

                # ALWAYS try recognition (even if quality is "Poor") to help with half-faces
                aligned_face = align_face(rgb_small, face_loc_small, landmarks_small)

                face_encodings = face_recognition.face_encodings(
                    aligned_face,
                    num_jitters=ENCODE_NUM_JITTERS,
                )
                if len(face_encodings) > 0 and known_encodings.shape[0] > 0:
                    face_encoding = face_encodings[0]

                    distances = face_recognition.face_distance(known_encodings, face_encoding)
                    best_match_index = int(np.argmin(distances))
                    best_distance = float(distances[best_match_index])

                    confidence = face_distance_to_confidence(best_distance)
                    confidence_percent = round(confidence * 100.0, 2)

                    if best_distance <= FACE_MATCH_THRESHOLD and confidence_percent >= MIN_CONFIDENCE_PERCENT:
                        name = known_names[best_match_index]
                        identity_type = "Criminal"
                        risk_level = risk_levels.get(name, "High")
                        is_criminal = True
                        box_color = (0, 0, 255)  # red
                    else:
                        name = "Unknown"
                        identity_type = "Unknown"
                        risk_level = "Low"
                        is_criminal = False
                        box_color = (0, 255, 0)
                else:
                    name = "Unknown"
                    identity_type = "Unknown"
                    risk_level = "Low"
                    is_criminal = False

                # Multi-frame confirmation
                verified = False
                key = name if is_criminal else "Unknown"

                if confidence_percent >= MIN_CONFIDENCE_PERCENT or not is_criminal:
                    verification_counters[key] += 1
                else:
                    verification_counters[key] = 0

                if verification_counters[key] >= CONFIRMATION_FRAMES:
                    last_time = last_alert_times.get(key, 0.0)
                    if now_ts - last_time > ALERT_COOLDOWN_SECONDS:
                        verified = True
                        last_alert_times[key] = now_ts
                        verification_counters[key] = 0

                if verified:
                    total_detections += 1
                    if is_criminal:
                        criminal_detections += 1
                        alert_display_frames = 30
                        last_criminal_name = name
                    else:
                        unknown_detections += 1

                    date_str = now_dt.strftime("%Y-%m-%d")
                    time_str = now_dt.strftime("%H:%M:%S")

                    if is_criminal:
                        snapshot_path, alert_status = alert_system.handle_detection(
                            frame,
                            face_location_full,
                            name,
                            is_criminal=True,
                        )
                        send_email_async(
                            email_notifier,
                            person_name=name,
                            risk_level=risk_level,
                            confidence=confidence_percent,
                            camera_id=CAMERA_ID,
                            detection_time=now_dt,
                            snapshot_path=snapshot_path,
                        )
                        excel_logger.append_row(
                            date=date_str,
                            time_str=time_str,
                            person_name=name,
                            identity_type="Criminal",
                            confidence_score=confidence_percent,
                            camera_id=CAMERA_ID,
                            alert_status=alert_status,
                            snapshot_path=snapshot_path,
                            face_quality_status=quality_label,
                            risk_level=risk_level,
                        )
                    else:
                        snapshot_path = ""
                        alert_status = "Not Triggered"
                        excel_logger.append_row(
                            date=date_str,
                            time_str=time_str,
                            person_name="Unknown",
                            identity_type="Unknown",
                            confidence_score=confidence_percent,
                            camera_id=CAMERA_ID,
                            alert_status=alert_status,
                            snapshot_path=snapshot_path,
                            face_quality_status=quality_label,
                            risk_level="Low",
                        )

                # Draw overlays
                if is_criminal:
                    label_text = f"{name} {confidence_percent:.1f}%"
                else:
                    if quality_label == "Poor":
                        label_text = "Low Quality"
                    elif confidence_percent > 0:
                        label_text = f"Unknown ({confidence_percent:.1f}%)"
                    else:
                        label_text = "Unknown"

                cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)

                label_y = top - 10 if top - 10 > 10 else top + 20
                cv2.rectangle(
                    frame,
                    (left, label_y - 20),
                    (right, label_y),
                    (0, 0, 0),
                    cv2.FILLED,
                )
                cv2.putText(
                    frame,
                    label_text,
                    (left + 5, label_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

                info_text = f"Quality: {quality_label} | Risk: {risk_level}"
                info_y = bottom + 20 if bottom + 20 < frame.shape[0] - 10 else bottom - 10
                cv2.putText(
                    frame,
                    info_text,
                    (left, info_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Overlay bar & danger banner
            elapsed_time = time.time() - start_time
            fps = frame_count / elapsed_time if elapsed_time > 0 else 0.0

            cv2.rectangle(frame, (0, 0), (frame.shape[1], 40), (0, 0, 0), cv2.FILLED)
            dashboard_text = (
                f"Detections: {total_detections} | Criminals: {criminal_detections} | "
                f"Unknown: {unknown_detections} | FPS: {fps:.1f}"
            )
            cv2.putText(
                frame,
                dashboard_text,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

            if alert_display_frames > 0 and last_criminal_name:
                alert_display_frames -= 1
                alert_text = f"DANGER: {last_criminal_name} SPOTTED"
                text_size, _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
                text_w, text_h = text_size
                center_x = frame.shape[1] // 2
                center_y = 60

                cv2.rectangle(
                    frame,
                    (center_x - text_w // 2 - 10, center_y - text_h - 10),
                    (center_x + text_w // 2 + 10, center_y + 10),
                    (0, 0, 255),
                    cv2.FILLED,
                )
                cv2.putText(
                    frame,
                    alert_text,
                    (center_x - text_w // 2, center_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_title, frame)

            # Quit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        print("\n[INFO] KeyboardInterrupt received. Exiting cleanly...")
    except Exception as e:
        print(f"[ERROR] Unexpected error in main loop: {e}")
    finally:
        try:
            cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        print("[INFO] Video stream stopped.")


if __name__ == "__main__":
    main()