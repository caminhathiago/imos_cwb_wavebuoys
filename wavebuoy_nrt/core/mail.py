"""Plain SMTP sender (Gmail SSL, same account/transport as the MATLAB alerts and
wavebuoy_nrt.alerts.email): EMAIL_FROM / EMAIL_FROM_APP_PASSWORD from .env."""

from __future__ import annotations

import logging
import os
import smtplib
from email.header import Header
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 465


def send_email(
    to: list[str],
    subject: str,
    body: str,
    attachments: list[Path] | None = None,
    timeout: int = 30,
) -> None:
    """Send one plain-text email to all recipients. Raises on failure."""
    sender = os.getenv("EMAIL_FROM")
    password = os.getenv("EMAIL_FROM_APP_PASSWORD")

    if not sender or not password:
        raise EnvironmentError(
            "EMAIL_FROM / EMAIL_FROM_APP_PASSWORD are not set (see .env)"
        )

    if not to:
        raise ValueError("no recipients")

    msg = MIMEMultipart()
    msg["Subject"] = Header(subject, "utf-8")  # e.g. the '≥' in the system alerts
    msg["From"] = sender
    msg["To"] = ", ".join(to)
    msg.attach(MIMEText(body, "plain", "utf-8"))

    for path in attachments or []:
        path = Path(path)

        if path.exists():
            part = MIMEApplication(path.read_bytes(), Name=path.name)
            part["Content-Disposition"] = f'attachment; filename="{path.name}"'
            msg.attach(part)

    with smtplib.SMTP_SSL(SMTP_HOST, SMTP_PORT, timeout=timeout) as server:
        server.login(sender, password)
        server.sendmail(sender, to, msg.as_string())

    logger.debug("email sent to %s: %s", to, subject)
