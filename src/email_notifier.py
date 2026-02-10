import os
import smtplib
import ssl
import mimetypes
from email.message import EmailMessage
from datetime import datetime

"""
Configure these values for your email account.

For Gmail, you typically need:
- SMTP_SERVER = "smtp.gmail.com"
- SMTP_PORT = 465  (SSL)
- SMTP_USERNAME = your full Gmail address
- SMTP_PASSWORD = an 'App Password' (not your main Gmail password)

Make sure:
- 2‑step verification is enabled on your Google account.
- You created a Gmail App Password and use it as SMTP_PASSWORD.
"""

# ================== CONFIGURE THESE ==================

SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 465

# Sender account used to log in and send emails
SMTP_USERNAME = "nasareishwari@gmail.com"            # <-- change this
SMTP_PASSWORD = "tdny blqc cpas ypqt"          # <-- change this (Gmail App Password)

# Single person who should receive the alert emails
ALERT_RECIPIENT = "er.engineer77@gmail.com"     # <-- change this

# Human-readable location name of the camera
LOCATION_NAME = "Main Entrance"

# =====================================================

# Explicitly export these for "from email_notifier import EmailNotifier, LOCATION_NAME"
__all__ = ["EmailNotifier", "LOCATION_NAME"]


class EmailNotifier:
    """
    Sends email alerts when a criminal is detected.
    """

    def __init__(
        self,
        smtp_server: str = SMTP_SERVER,
        smtp_port: int = SMTP_PORT,
        username: str = SMTP_USERNAME,
        password: str = SMTP_PASSWORD,
        sender: str = SMTP_USERNAME,
        recipient: str = ALERT_RECIPIENT,
        location_name: str = LOCATION_NAME,
    ):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
        self.sender = sender
        self.recipient = recipient
        self.location_name = location_name

    def send_criminal_alert(
        self,
        person_name: str,
        risk_level: str,
        confidence: float,
        camera_id: str,
        detection_time: datetime,
        snapshot_path: str,
    ) -> None:
        """
        Send an email alert with details and attached snapshot image.
        Errors are printed but do NOT crash the main app.
        """
        try:
            date_str = detection_time.strftime("%Y-%m-%d")
            time_str = detection_time.strftime("%H:%M:%S")

            subject = f"[CRIMINAL ALERT] {person_name} detected at {self.location_name}"

            body = (
                "Criminal detected by Intelligent Face Recognition System.\n\n"
                f"Name: {person_name}\n"
                f"Risk Level: {risk_level}\n"
                f"Confidence: {confidence:.2f}%\n"
                f"Camera ID: {camera_id}\n"
                f"Location: {self.location_name}\n"
                f"Date: {date_str}\n"
                f"Time: {time_str}\n"
                f"Snapshot path on system: {snapshot_path}\n"
            )

            msg = EmailMessage()
            msg["From"] = self.sender
            msg["To"] = self.recipient           # always this single person
            msg["Subject"] = subject
            msg.set_content(body)

            # Attach snapshot file if it exists
            if snapshot_path and os.path.exists(snapshot_path):
                ctype, encoding = mimetypes.guess_type(snapshot_path)
                if ctype is None or encoding is not None:
                    ctype = "application/octet-stream"
                maintype, subtype = ctype.split("/", 1)

                with open(snapshot_path, "rb") as f:
                    file_data = f.read()
                    filename = os.path.basename(snapshot_path)

                msg.add_attachment(
                    file_data,
                    maintype=maintype,
                    subtype=subtype,
                    filename=filename,
                )

            # Send email via SMTP over SSL
            context = ssl.create_default_context()
            with smtplib.SMTP_SSL(self.smtp_server, self.smtp_port, context=context) as server:
                server.login(self.username, self.password)
                server.send_message(msg)

            print(f"[EMAIL] Alert email sent for {person_name} to {self.recipient}.")

        except Exception as e:
            print(f"[EMAIL ERROR] Failed to send alert email: {e}")