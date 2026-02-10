import cv2
import numpy as np


# Thresholds for basic face quality assessment
BLUR_THRESHOLD = 100.0          # higher = sharper image
MIN_BRIGHTNESS = 50.0           # too dark below this
MAX_BRIGHTNESS = 200.0          # too bright above this
MAX_ANGLE_DEG = 20.0            # maximum allowed tilt


def _calculate_face_angle(landmarks) -> float:
    """
    Estimate face roll angle (tilt) from eye positions in degrees.
    Positive angle = right eye lower than left eye.
    """
    left_eye = landmarks.get("left_eye")
    right_eye = landmarks.get("right_eye")

    if not left_eye or not right_eye:
        return 0.0

    left_eye_center = np.mean(left_eye, axis=0)   # (x, y)
    right_eye_center = np.mean(right_eye, axis=0)

    dy = right_eye_center[1] - left_eye_center[1]
    dx = right_eye_center[0] - left_eye_center[0]

    if dx == 0:
        return 0.0

    angle_rad = np.arctan2(dy, dx)
    angle_deg = np.degrees(angle_rad)
    return float(angle_deg)


def evaluate_face_quality(bgr_frame, face_location, landmarks):
    """
    Evaluate blur, lighting, and angle for a detected face.

    Returns a dict with:
      - label: "Good" or "Poor"
      - blur_score
      - brightness
      - angle
    """
    top, right, bottom, left = face_location
    height, width = bgr_frame.shape[:2]

    # Clamp to image bounds
    top = max(0, top)
    left = max(0, left)
    bottom = min(height, bottom)
    right = min(width, right)

    face_roi = bgr_frame[top:bottom, left:right]

    if face_roi.size == 0:
        return {
            "label": "Poor",
            "blur_score": 0.0,
            "brightness": 0.0,
            "angle": 0.0,
        }

    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)

    # Blur score using variance of Laplacian
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Average brightness
    brightness = float(np.mean(gray))

    # Face tilt angle
    angle = _calculate_face_angle(landmarks)

    is_blur_ok = blur_score > BLUR_THRESHOLD
    is_brightness_ok = MIN_BRIGHTNESS <= brightness <= MAX_BRIGHTNESS
    is_angle_ok = abs(angle) <= MAX_ANGLE_DEG

    label = "Good" if (is_blur_ok and is_brightness_ok and is_angle_ok) else "Poor"

    return {
        "label": label,
        "blur_score": blur_score,
        "brightness": brightness,
        "angle": angle,
    }


def align_face(rgb_frame, face_location, landmarks):
    """
    Align the face so that the eyes are horizontal.
    Works on the cropped face region and returns an aligned RGB image.
    """
    top, right, bottom, left = face_location
    height, width = rgb_frame.shape[:2]

    # Clamp to image bounds
    top = max(0, top)
    left = max(0, left)
    bottom = min(height, bottom)
    right = min(width, right)

    face_roi = rgb_frame[top:bottom, left:right]

    if face_roi.size == 0:
        return rgb_frame  # fallback

    left_eye = landmarks.get("left_eye")
    right_eye = landmarks.get("right_eye")

    if not left_eye or not right_eye:
        # If no eye landmarks, return original crop
        return face_roi

    # Convert eye coordinates to ROI-relative coordinates
    left_eye_center_full = np.mean(left_eye, axis=0)   # (x, y) in full image
    right_eye_center_full = np.mean(right_eye, axis=0)

    left_eye_center = (
        left_eye_center_full[0] - left,
        left_eye_center_full[1] - top,
    )
    right_eye_center = (
        right_eye_center_full[0] - left,
        right_eye_center_full[1] - top,
    )

    dy = right_eye_center[1] - left_eye_center[1]
    dx = right_eye_center[0] - left_eye_center[0]

    if dx == 0:
        return face_roi

    angle = np.degrees(np.arctan2(dy, dx))

    # Center of the two eyes
    eyes_center = (
        (left_eye_center[0] + right_eye_center[0]) / 2.0,
        (left_eye_center[1] + right_eye_center[1]) / 2.0,
    )

    # Get rotation matrix and rotate around eyes center
    M = cv2.getRotationMatrix2D(eyes_center, angle, 1.0)
    aligned_face = cv2.warpAffine(
        face_roi,
        M,
        (face_roi.shape[1], face_roi.shape[0]),
        flags=cv2.INTER_CUBIC,
    )

    return aligned_face