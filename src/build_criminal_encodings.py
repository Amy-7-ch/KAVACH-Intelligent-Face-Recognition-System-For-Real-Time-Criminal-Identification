import os
import sys

import numpy as np
import pandas as pd
import face_recognition

# Make paths relative to project root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

CRIMINAL_DB_PATH = os.path.join(PROJECT_ROOT, "config", "criminal_database.xlsx")
ENCODINGS_OUTPUT_PATH = os.path.join(PROJECT_ROOT, "config", "criminal_encodings.xlsx")


def build_encodings():
    if not os.path.exists(CRIMINAL_DB_PATH):
        print(f"[ERROR] criminal_database.xlsx not found at: {CRIMINAL_DB_PATH}")
        print("Create it with columns: Person Name, Crime Type, Risk Level, Image Path")
        return

    try:
        df = pd.read_excel(CRIMINAL_DB_PATH, engine="openpyxl")
    except Exception as e:
        print(f"[ERROR] Could not read Excel: {e}")
        return

    required_cols = ["Person Name", "Crime Type", "Risk Level", "Image Path"]
    for col in required_cols:
        if col not in df.columns:
            print(f"[ERROR] Required column '{col}' missing in criminal_database.xlsx")
            return

    df["Person Name"] = df["Person Name"].fillna("Unknown").astype(str)
    df["Crime Type"] = df["Crime Type"].fillna("Unknown").astype(str)
    df["Risk Level"] = df["Risk Level"].fillna("High").astype(str)
    df["Image Path"] = df["Image Path"].fillna("").astype(str)

    enc_rows = []
    # IMPORTANT: paths are relative to the Excel folder (config/)
    db_dir = os.path.dirname(CRIMINAL_DB_PATH)

    print(f"[INFO] Building encodings from {CRIMINAL_DB_PATH}")
    for idx, row in df.iterrows():
        name = row["Person Name"].strip()
        crime_type = row["Crime Type"].strip()
        risk_level = row["Risk Level"].strip().capitalize()
        img_path = row["Image Path"].strip()

        if not img_path:
            print(f"[WARNING] Empty Image Path for '{name}' (row {idx+2}). Skipping.")
            continue

        # Resolve relative to Excel folder (config/)
        if not os.path.isabs(img_path):
            abs_path = os.path.normpath(os.path.join(db_dir, img_path))
        else:
            abs_path = img_path

        if not os.path.exists(abs_path):
            print(f"[WARNING] Image not found for '{name}': {abs_path}. Skipping.")
            continue

        try:
            image = face_recognition.load_image_file(abs_path)
            face_locations = face_recognition.face_locations(image, model="hog")

            if len(face_locations) == 0:
                print(f"[WARNING] No face found for '{name}' in {abs_path}. Skipping.")
                continue

            encs = face_recognition.face_encodings(image, face_locations, num_jitters=5)
            if len(encs) == 0:
                print(f"[WARNING] Could not compute encoding for '{name}' in {abs_path}. Skipping.")
                continue

            encoding = encs[0]  # 128-D vector

            row_dict = {
                "Person Name": name,
                "Crime Type": crime_type,
                "Risk Level": risk_level,
            }
            for i, val in enumerate(encoding):
                row_dict[f"Enc_{i}"] = float(val)

            enc_rows.append(row_dict)
            print(f"[INFO] Encoded '{name}' | Crime: {crime_type} | Risk: {risk_level}")

        except Exception as e:
            print(f"[ERROR] Failed to process image for '{name}' ({abs_path}): {e}")

    if not enc_rows:
        print("[ERROR] No encodings generated. Check your images and Excel file.")
        return

    enc_df = pd.DataFrame(enc_rows)
    enc_df.to_excel(ENCODINGS_OUTPUT_PATH, index=False, engine="openpyxl")
    print(f"[INFO] Saved encodings for {len(enc_rows)} criminals to {ENCODINGS_OUTPUT_PATH}")


if __name__ == "__main__":
    build_encodings()