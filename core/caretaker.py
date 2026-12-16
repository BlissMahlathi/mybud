import os
import shutil
import smtplib
import subprocess
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from core.survival import DB_PATH, connect


def ensure_caretaker_table(db_path: Path | str = DB_PATH) -> None:
    with connect(db_path) as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS caretaker_profile (
                id INTEGER PRIMARY KEY CHECK(id = 1),
                github TEXT NOT NULL DEFAULT '',
                email TEXT NOT NULL DEFAULT '',
                phone TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            )
            """
        )


def set_caretaker(
    github: str = "",
    email: str = "",
    phone: str = "",
    db_path: Path | str = DB_PATH,
) -> dict[str, str]:
    ensure_caretaker_table(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    cleaned_github = github.strip()
    cleaned_email = email.strip()
    cleaned_phone = phone.strip()

    with connect(db_path) as db:
        existing = db.execute("SELECT * FROM caretaker_profile WHERE id = 1").fetchone()
        if existing is not None:
            cleaned_github = cleaned_github or existing["github"]
            cleaned_email = cleaned_email or existing["email"]
            cleaned_phone = cleaned_phone or existing["phone"]
        db.execute(
            """
            INSERT INTO caretaker_profile (id, github, email, phone, updated_at)
            VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                github = excluded.github,
                email = excluded.email,
                phone = excluded.phone,
                updated_at = excluded.updated_at
            """,
            (cleaned_github, cleaned_email, cleaned_phone, now_iso),
        )
        row = db.execute("SELECT * FROM caretaker_profile WHERE id = 1").fetchone()
    return dict(row)


def get_caretaker(db_path: Path | str = DB_PATH) -> dict[str, str] | None:
    with connect(db_path) as db:
        table_exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'caretaker_profile'"
        ).fetchone()
        if table_exists is None:
            return None
        row = db.execute("SELECT * FROM caretaker_profile WHERE id = 1").fetchone()
    return dict(row) if row else None


def send_caretaker_alert(
    subject: str,
    body: str,
    urgency: str = "normal",
    db_path: Path | str = DB_PATH,
) -> dict[str, Any]:
    """Notify caretaker via desktop notify-send and optional SMTP if configured."""
    result: dict[str, Any] = {"desktop_sent": False, "email_sent": False, "email_reason": None}

    notify_bin = shutil.which("notify-send")
    if notify_bin:
        try:
            completed = subprocess.run(
                [notify_bin, "-u", urgency if urgency in {"low", "normal", "critical"} else "normal", subject, body[:400]],
                capture_output=True,
                timeout=5,
                check=False,
            )
            result["desktop_sent"] = completed.returncode == 0
        except (OSError, subprocess.SubprocessError):
            pass

    profile = get_caretaker(db_path)
    recipient = profile.get("email", "").strip() if profile else ""
    smtp_host = os.environ.get("MYBUD_SMTP_HOST", "").strip()
    smtp_user = os.environ.get("MYBUD_SMTP_USER", "").strip()
    smtp_pass = os.environ.get("MYBUD_SMTP_PASS", "").strip()
    smtp_port = int(os.environ.get("MYBUD_SMTP_PORT", "587"))

    if not recipient:
        result["email_reason"] = "no caretaker email configured"
        return result
    if not (smtp_host and smtp_user and smtp_pass):
        result["email_reason"] = "SMTP env vars (MYBUD_SMTP_HOST/USER/PASS) not configured"
        return result

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = smtp_user
    msg["To"] = recipient
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=15) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        result["email_sent"] = True
    except Exception as error:
        result["email_reason"] = f"{type(error).__name__}: {error}"
    return result
