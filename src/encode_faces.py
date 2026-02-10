import os
import pickle
from glob import glob
from collections import defaultdict

import numpy as np
import face_recognition


def encode_faces(dataset_dir, encodings_path):
    """
    Read all images from dataset_dir, compute robust face encodings, and save to encodings_path.

    - Every image in dataset/ is treated as a CRIMINAL.
    - Filename (without extension) is used as the criminal name.
    - Risk level is inferred from filename:
        * contains "high"   -> High
        * contains "medium" -> Medium
        * contains "low"    -> Low
      If none present, defaults to High.

    Result is saved as a pickle with:
      {
        "encodings": [np.ndarray(128), ...],
        "names": ["Name1", "Name2", ...],
        "risk_levels": ["High", "Medium", ...]
      }
    """
    image_extensions = (".jpg", ".jpeg", ".png")
    image_paths = []

    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(dataset_dir, f"*{ext}")))

    if not image_paths:
        print(f"[ERROR] No images found in dataset folder: {dataset_dir}")
        print("Please add criminal images (JPG/PNG) and run this script again.")
        return

    name_to_encodings = defaultdict(list)
    name_to_risk_score = defaultdict(int)

    risk_to_score = {"Low": 1, "Medium": 2, "High": 3}
    score_to_risk = {1: "Low", 2: "Medium", 3: "High"}

    print(f"[INFO] Found {len(image_paths)} images. Starting encoding...")

    for image_path in image_paths:
        print(f"[INFO] Processing {os.path.basename(image_path)}")
        try:
            image = face_recognition.load_image_file(image_path)
            # Use HOG detector for offline encoding (fast)
            face_locations = face_recognition.face_locations(image, model="hog")

            if len(face_locations) == 0:
                print(f"[WARNING] No face found in {image_path}. Skipping.")
                continue

            # num_jitters=5 for stable encodings
            encodings = face_recognition.face_encodings(
                image,
                face_locations,
                num_jitters=5,
            )
            if len(encodings) == 0:
                print(f"[WARNING] Could not compute encoding for {image_path}. Skipping.")
                continue

            encoding = encodings[0]

            filename = os.path.basename(image_path)
            name_part, _ = os.path.splitext(filename)
            lowered = name_part.lower()

            # Infer risk from filename
            risk_level = "High"
            if "low" in lowered:
                risk_level = "Low"
            elif "medium" in lowered or "mid" in lowered:
                risk_level = "Medium"
            elif "high" in lowered:
                risk_level = "High"

            # Clean display name
            display_name = (
                name_part.replace("_high", "")
                .replace("_High", "")
                .replace("_HIGH", "")
                .replace("_low", "")
                .replace("_Low", "")
                .replace("_LOW", "")
                .replace("_medium", "")
                .replace("_Medium", "")
                .replace("_MEDIUM", "")
            )

            name_to_encodings[display_name].append(encoding)

            score = risk_to_score[risk_level]
            if score > name_to_risk_score[display_name]:
                name_to_risk_score[display_name] = score

        except Exception as e:
            print(f"[ERROR] Failed to process {image_path}: {e}")

    if not name_to_encodings:
        print("[ERROR] No encodings were generated. Check your dataset images.")
        return

    known_encodings = []
    known_names = []
    known_risks = []

    for name, enc_list in name_to_encodings.items():
        enc_array = np.vstack(enc_list)
        mean_encoding = enc_array.mean(axis=0)

        known_encodings.append(mean_encoding)
        known_names.append(name)

        risk_score = name_to_risk_score.get(name, 3)
        risk_level = score_to_risk.get(risk_score, "High")
        known_risks.append(risk_level)

        print(
            f"[INFO] Created template for '{name}' from {len(enc_list)} image(s), "
            f"Risk: {risk_level}"
        )

    data = {
        "encodings": known_encodings,
        "names": known_names,
        "risk_levels": known_risks,
    }

    encodings_dir = os.path.dirname(encodings_path)
    os.makedirs(encodings_dir, exist_ok=True)

    with open(encodings_path, "wb") as f:
        pickle.dump(data, f)

    print(f"[INFO] Saved encodings for {len(known_encodings)} criminals to {encodings_path}")


if __name__ == "__main__":
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

    DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
    ENCODINGS_PATH = os.path.join(PROJECT_ROOT, "encodings", "encodings.pickle")

    if not os.path.isdir(DATASET_DIR):
        print(f"[ERROR] Dataset folder not found at: {DATASET_DIR}")
        print("Create the folder and add criminal images before running.")
    else:
        encode_faces(DATASET_DIR, ENCODINGS_PATH)