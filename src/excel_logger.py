import os
from typing import List

import pandas as pd


class ExcelLogger:
    """
    Simple Excel logger that appends one row per detection.
    Uses openpyxl engine explicitly to avoid 'engine cannot be determined' errors.
    """

    def __init__(self, excel_path: str):
        self.excel_path = excel_path
        self.columns: List[str] = [
            "Date",
            "Time",
            "Person Name",
            "Identity Type",
            "Confidence Score (%)",
            "Camera ID",
            "Alert Status",
            "Snapshot File Path",
            "Face Quality Status",
            "Risk Level",
        ]

        excel_dir = os.path.dirname(self.excel_path)
        if excel_dir and not os.path.exists(excel_dir):
            os.makedirs(excel_dir, exist_ok=True)

        # Create file with headers if it does not exist
        if not os.path.exists(self.excel_path):
            df = pd.DataFrame(columns=self.columns)
            # Explicitly specify engine to avoid engine detection issues
            df.to_excel(self.excel_path, index=False, engine="openpyxl")

    def append_row(
        self,
        date: str,
        time_str: str,
        person_name: str,
        identity_type: str,
        confidence_score: float,
        camera_id: str,
        alert_status: str,
        snapshot_path: str,
        face_quality_status: str,
        risk_level: str,
    ) -> None:
        """
        Append a single detection row to the Excel file.
        Handles cases where the Excel file exists but is corrupted or unreadable.
        """
        new_row = {
            "Date": date,
            "Time": time_str,
            "Person Name": person_name,
            "Identity Type": identity_type,
            "Confidence Score (%)": float(confidence_score),
            "Camera ID": camera_id,
            "Alert Status": alert_status,
            "Snapshot File Path": snapshot_path,
            "Face Quality Status": face_quality_status,
            "Risk Level": risk_level,
        }

        # Try to read the existing Excel file; if it fails, recreate it in memory
        if os.path.exists(self.excel_path):
            try:
                df = pd.read_excel(self.excel_path, engine="openpyxl")
            except Exception as e:
                print(f"[WARNING] Could not read Excel file '{self.excel_path}' ({e}). Recreating file in memory.")
                df = pd.DataFrame(columns=self.columns)
        else:
            df = pd.DataFrame(columns=self.columns)

        # Append the new row and save back
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_excel(self.excel_path, index=False, engine="openpyxl")