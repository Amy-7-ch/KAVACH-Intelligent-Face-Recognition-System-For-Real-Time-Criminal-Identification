import os
import time
from datetime import datetime
from threading import Thread

import cv2

# Loud beeping siren on Windows
try:
    import winsound

    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

# Optional text-to-speech for "NAME spotted"
try:
    import pyttsx3

    HAS_TTS = True
except ImportError:
    HAS_TTS = False


class AlertSystem:
    """
    Handles:
      - DANGER siren alert sound when a criminal is detected
      - Voice announcement: "[Criminal Name] spotted"
      - Snapshot saving of the detected face

    Designed to be loud and attention-grabbing: the siren pattern repeats
    for several seconds and runs in a background thread so it does not
    freeze the camera feed.
    """

    def __init__(self, snapshot_dir: str, camera_id: str = "CAM_1"):
        self.snapshot_dir = snapshot_dir
        self.camera_id = camera_id
        os.makedirs(self.snapshot_dir, exist_ok=True)

    # ---------- SIREN & VOICE ----------

    def _danger_siren(self) -> None:
        """
        Very loud, danger-type siren sound.

        On Windows (winsound available):
          - Alternates between two high frequencies repeatedly for several seconds.

        On non-Windows:
          - Uses terminal bell '\a' repeatedly (depends on OS settings/terminal).
        """
        # Around 6–8 seconds of intense siren-like sound
        if HAS_WINSOUND:
            try:
                # Repeat pattern for strong effect
                for _ in range(5):
                    # High-low-high-low pattern
                    winsound.Beep(2200, 300)  # freq (Hz), duration (ms)
                    winsound.Beep(1400, 300)
                    winsound.Beep(2200, 300)
                    winsound.Beep(1400, 300)
            except RuntimeError:
                # If sound device is busy, avoid crashing the app
                print("[ALERT SOUND ERROR] Could not play siren (winsound).")
        else:
            # Fallback: repeated terminal bell
            try:
                for _ in range(25):  # about 5 seconds with 0.2s interval
                    print("\a", end="", flush=True)
                    time.sleep(0.2)
            except Exception:
                print("[ALERT SOUND] DANGER! Criminal detected!")

    def _danger_siren_async(self) -> None:
        """
        Run siren in a background thread to keep UI smooth.
        """
        Thread(target=self._danger_siren, daemon=True).start()

    def _speak_name(self, person_name: str) -> None:
        """
        Text-to-speech: '[Name] spotted'.

        Runs in a background thread. Requires pyttsx3 to be installed.
        """
        if not HAS_TTS:
            print(f"[TTS] pyttsx3 not installed; cannot speak '{person_name}'.")
            return

        try:
            engine = pyttsx3.init()
            # Make the voice clear and strong
            engine.setProperty("rate", 170)
            engine.setProperty("volume", 1.0)
            phrase = f"{person_name} spotted"
            engine.say(phrase)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"[TTS ERROR] Failed to speak name '{person_name}': {e}")

    def _speak_name_async(self, person_name: str) -> None:
        """
        Run TTS in a separate thread so the main camera loop never blocks.
        """
        Thread(target=self._speak_name, args=(person_name,), daemon=True).start()

    # ---------- SNAPSHOT & ALERT HANDLING ----------

    def save_face_snapshot(self, frame, face_location, person_name: str) -> str:
        """
        Save cropped face region as an image and return the file path.
        """
        top, right, bottom, left = face_location

        # Ensure coordinates are within frame bounds
        height, width = frame.shape[:2]
        top = max(0, top)
        left = max(0, left)
        bottom = min(height, bottom)
        right = min(width, right)

        face_roi = frame[top:bottom, left:right]

        if face_roi.size == 0:
            # If something went wrong, save the full frame instead
            face_roi = frame

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_name = person_name.replace(" ", "_")
        filename = f"{self.camera_id}_{timestamp}_{safe_name}.jpg"

        filepath = os.path.join(self.snapshot_dir, filename)
        cv2.imwrite(filepath, face_roi)

        return filepath

    def handle_detection(
        self,
        frame,
        face_location,
        person_name: str,
        is_criminal: bool,
    ):
        """
        For each confirmed detection:
          - Always save snapshot of the face.
          - If is_criminal == True:
              * Play DANGER siren (very loud, attention-grabbing).
              * Announce "[Criminal Name] spotted" using TTS (if available).
              * Return alert_status = "Triggered".
          - If is_criminal == False:
              * No sound, no TTS. alert_status = "Not Triggered".

        Returns (snapshot_path, alert_status).
        """
        snapshot_path = self.save_face_snapshot(frame, face_location, person_name)

        if is_criminal:
            # VERY loud danger siren
            self._danger_siren_async()

            # Only announce real criminals (skip "Unknown")
            if person_name.lower() != "unknown":
                self._speak_name_async(person_name)

            alert_status = "Triggered"
        else:
            alert_status = "Not Triggered"

        return snapshot_path, alert_status