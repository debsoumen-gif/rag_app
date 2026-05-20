# Usage examples:
# Normal incremental run: python ingest_all.py
# Force full rebuild with backup: python ingest_all.py --force
# Skip audio: python ingest_all.py --skip-audio
# Dry run (no actions): python ingest_all.py --dry-run


import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import logging
from flask import Flask, send_from_directory

# Optional cloud SDKs
import boto3
from azure.storage.blob import BlobServiceClient
from google.cloud import storage

# ----------------------------
# Paths
# ----------------------------

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
AUDIO_DIR = DATA_DIR / "audio"
PDF_DIR = DATA_DIR / "pdf"
TRANSCRIPTS_AUDIO_DIR = DATA_DIR / "transcripts_audio"
TRANSCRIPTS_PDF_DIR = DATA_DIR / "transcripts_pdf"
QUARANTINE_AUDIO_DIR = DATA_DIR / "quarantine_audio"
LOGS_DIR = BASE / "logs"
DASHBOARD_HTML = BASE / "ingest_dashboard.html"

for d in [
    DATA_DIR,
    AUDIO_DIR,
    PDF_DIR,
    TRANSCRIPTS_AUDIO_DIR,
    TRANSCRIPTS_PDF_DIR,
    QUARANTINE_AUDIO_DIR,
    LOGS_DIR,
]:
    d.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "ingest_all.log"

# ----------------------------
# Logging
# ----------------------------

logger = logging.getLogger("ingest_all")
logger.setLevel(logging.INFO)

fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
ch = logging.StreamHandler()

fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
fh.setFormatter(fmt)
ch.setFormatter(fmt)

logger.handlers.clear()
logger.addHandler(fh)
logger.addHandler(ch)

# ----------------------------
# Cleanup helpers
# ----------------------------

def normalize_audio_transcripts():
    renamed = 0
    deleted = 0

    for f in TRANSCRIPTS_AUDIO_DIR.glob("*.mp3.json"):
        clean = f.with_suffix("").with_suffix(".json")
        if clean.exists():
            logger.info(f"[AUDIO CLEANUP] Duplicate exists → deleting {f.name}")
            f.unlink()
            deleted += 1
        else:
            logger.info(f"[AUDIO CLEANUP] Renaming {f.name} → {clean.name}")
            f.rename(clean)
            renamed += 1

    logger.info(f"[AUDIO CLEANUP] Renamed: {renamed}, Deleted: {deleted}")


def normalize_pdf_transcripts():
    renamed = 0
    deleted = 0

    for f in TRANSCRIPTS_PDF_DIR.glob("*.pdf.json"):
        clean = f.with_suffix("").with_suffix(".json")
        if clean.exists():
            logger.info(f"[PDF CLEANUP] Duplicate exists → deleting {f.name}")
            f.unlink()
            deleted += 1
        else:
            logger.info(f"[PDF CLEANUP] Renaming {f.name} → {clean.name}")
            f.rename(clean)
            renamed += 1

    logger.info(f"[PDF CLEANUP] Renamed: {renamed}, Deleted: {deleted}")


def folder_integrity_check():
    audio_files = {p.stem for p in AUDIO_DIR.glob("*.mp3")}
    audio_transcripts = {p.stem for p in TRANSCRIPTS_AUDIO_DIR.glob("*.json")}

    pdf_files = {p.stem for p in PDF_DIR.glob("*.pdf")}
    pdf_transcripts = {p.stem for p in TRANSCRIPTS_PDF_DIR.glob("*.json")}

    missing_audio = audio_files - audio_transcripts
    orphan_audio = audio_transcripts - audio_files

    missing_pdf = pdf_files - pdf_transcripts
    orphan_pdf = pdf_transcripts - pdf_files

    if missing_audio:
        logger.warning(f"[INTEGRITY] Missing audio transcripts: {sorted(missing_audio)}")
    if orphan_audio:
        logger.warning(f"[INTEGRITY] Orphan audio transcripts: {sorted(orphan_audio)}")

    if missing_pdf:
        logger.warning(f"[INTEGRITY] Missing PDF transcripts: {sorted(missing_pdf)}")
    if orphan_pdf:
        logger.warning(f"[INTEGRITY] Orphan PDF transcripts: {sorted(orphan_pdf)}")


def global_startup_cleanup():
    logger.info("========== GLOBAL STARTUP CLEANUP ==========")
    normalize_audio_transcripts()
    normalize_pdf_transcripts()
    folder_integrity_check()
    logger.info("============================================")

# ----------------------------
# Slack / Discord alerts
# ----------------------------

def send_slack_alert(webhook_url: str, message: str):
    if not webhook_url:
        return
    try:
        subprocess.run(
            [
                "curl",
                "-X",
                "POST",
                "-H",
                "Content-type: application/json",
                "--data",
                json.dumps({"text": message}),
                webhook_url,
            ],
            check=False,
        )
    except Exception as e:
        logger.error(f"[ALERT] Slack alert failed: {e}")


def send_discord_alert(webhook_url: str, message: str):
    if not webhook_url:
        return
    try:
        subprocess.run(
            [
                "curl",
                "-X",
                "POST",
                "-H",
                "Content-Type: application/json",
                "-d",
                json.dumps({"content": message}),
                webhook_url,
            ],
            check=False,
        )
    except Exception as e:
        logger.error(f"[ALERT] Discord alert failed: {e}")


def parse_quarantine_count():
    """Parse transcribe_mp3s.log for quarantined count."""
    log_path = LOGS_DIR / "transcribe_mp3s.log"
    if not log_path.exists():
        return 0

    count = 0
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if "[QUARANTINE]" in line:
            count += 1
    return count


def notify_quarantine():
    count = parse_quarantine_count()
    if count <= 0:
        return

    msg = f"RAG Ingest: {count} audio file(s) were quarantined. Check {QUARANTINE_AUDIO_DIR}"

    slack_webhook = os.getenv("SLACK_WEBHOOK_URL", "")
    discord_webhook = os.getenv("DISCORD_WEBHOOK_URL", "")

    send_slack_alert(slack_webhook, msg)
    send_discord_alert(discord_webhook, msg)

# ----------------------------
# Cloud sync
# ----------------------------

def cloud_sync():
    logger.info("[CLOUD SYNC] Starting cloud sync...")

    # S3
    if os.getenv("AWS_BUCKET"):
        s3 = boto3.client("s3")
        bucket = os.getenv("AWS_BUCKET")
        for f in TRANSCRIPTS_AUDIO_DIR.glob("*.json"):
            s3.upload_file(str(f), bucket, f"transcripts_audio/{f.name}")
        for f in TRANSCRIPTS_PDF_DIR.glob("*.json"):
            s3.upload_file(str(f), bucket, f"transcripts_pdf/{f.name}")
        logger.info("[CLOUD SYNC] Uploaded to S3")

    # Azure Blob
    if os.getenv("AZURE_CONNECTION_STRING"):
        blob_service = BlobServiceClient.from_connection_string(
            os.getenv("AZURE_CONNECTION_STRING")
        )
        container = os.getenv("AZURE_CONTAINER", "rag-data")
        container_client = blob_service.get_container_client(container)
        for f in TRANSCRIPTS_AUDIO_DIR.glob("*.json"):
            container_client.upload_blob(
                f"transcripts_audio/{f.name}", f.read_bytes(), overwrite=True
            )
        for f in TRANSCRIPTS_PDF_DIR.glob("*.json"):
            container_client.upload_blob(
                f"transcripts_pdf/{f.name}", f.read_bytes(), overwrite=True
            )
        logger.info("[CLOUD SYNC] Uploaded to Azure Blob")

    # GCS
    if os.getenv("GCS_BUCKET"):
        client = storage.Client()
        bucket = client.bucket(os.getenv("GCS_BUCKET"))
        for f in TRANSCRIPTS_AUDIO_DIR.glob("*.json"):
            blob = bucket.blob(f"transcripts_audio/{f.name}")
            blob.upload_from_filename(str(f))
        for f in TRANSCRIPTS_PDF_DIR.glob("*.json"):
            blob = bucket.blob(f"transcripts_pdf/{f.name}")
            blob.upload_from_filename(str(f))
        logger.info("[CLOUD SYNC] Uploaded to GCS")

    logger.info("[CLOUD SYNC] Completed.")

# ----------------------------
# Flask dashboard
# ----------------------------

app = Flask(__name__)

@app.route("/")
def dashboard():
    return send_from_directory(BASE, "ingest_dashboard.html")

def build_dashboard():
    audio_count = len(list(AUDIO_DIR.glob("*.mp3")))
    audio_transcripts = len(list(TRANSCRIPTS_AUDIO_DIR.glob("*.json")))
    pdf_count = len(list(PDF_DIR.glob("*.pdf")))
    pdf_transcripts = len(list(TRANSCRIPTS_PDF_DIR.glob("*.json")))
    quarantined_audio = len(list(QUARANTINE_AUDIO_DIR.glob("*")))

    html = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>RAG Ingestion Dashboard</title>
  <style>
    body {{ font-family: Arial; margin: 20px; }}
    .card {{ border: 1px solid #ccc; padding: 15px; margin-bottom: 10px; border-radius: 6px; }}
    .warn {{ color: #b30000; }}
  </style>
</head>
<body>
  <h1>RAG Ingestion Dashboard</h1>
  <p>Last updated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>

  <div class="card">
    <h2>Audio</h2>
    <p>Total audio files: {audio_count}</p>
    <p>Audio transcripts: {audio_transcripts}</p>
  </div>

  <div class="card">
    <h2>PDF</h2>
    <p>Total PDF files: {pdf_count}</p>
    <p>PDF transcripts: {pdf_transcripts}</p>
  </div>

  <div class="card">
    <h2>Quarantine</h2>
    <p class="warn">Quarantined audio files: {quarantined_audio}</p>
  </div>
</body>
</html>
"""
    DASHBOARD_HTML.write_text(html, encoding="utf-8")
    logger.info(f"[DASHBOARD] Updated: {DASHBOARD_HTML}")

# ----------------------------
# Orchestration
# ----------------------------

def run_audio_ingest():
    logger.info("========== STEP 1: AUDIO TRANSCRIPTION ==========")
    subprocess.run(["python", "transcribe_mp3s.py"], cwd=BASE)
    logger.info("===============================================")


def run_pdf_ingest():
    logger.info("========== STEP 2: PDF EXTRACTION ==========")
    subprocess.run(["python", "extract_pdfs_advanced.py"], cwd=BASE)
    logger.info("============================================")


def run_index_build():
    logger.info("========== STEP 3: INDEX BUILD ==========")
    subprocess.run(["python", "build_index.py"], cwd=BASE)
    logger.info("=========================================")

# ----------------------------
# File-watcher mode
# ----------------------------

def snapshot_state():
    audio = {p.name for p in AUDIO_DIR.glob("*.mp3")}
    pdf = {p.name for p in PDF_DIR.glob("*.pdf")}
    return audio, pdf


def watch_and_ingest(poll_interval: int = 30):
    logger.info(f"[WATCH] Watching for new files every {poll_interval}s.")
    prev_audio, prev_pdf = snapshot_state()

    while True:
        time.sleep(poll_interval)
        curr_audio, curr_pdf = snapshot_state()

        new_audio = curr_audio - prev_audio
        new_pdf = curr_pdf - prev_pdf

        if new_audio or new_pdf:
            logger.info(f"[WATCH] New files detected. Audio: {new_audio}, PDF: {new_pdf}")
            run_full_ingest()
            prev_audio, prev_pdf = snapshot_state()
        else:
            logger.info("[WATCH] No new files.")


def run_full_ingest():
    global_startup_cleanup()
    run_audio_ingest()
    run_pdf_ingest()
    run_index_build()
    build_dashboard()
    notify_quarantine()
    cloud_sync()

# ----------------------------
# CLI
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="RAG Ingestion Orchestrator")
    parser.add_argument("--watch", action="store_true", help="Enable file-watcher mode.")
    parser.add_argument("--dashboard", action="store_true", help="Run Flask dashboard server.")
    args = parser.parse_args()

    if args.dashboard:
        build_dashboard()
        app.run(host="0.0.0.0", port=5001)
        return

    if args.watch:
        watch_and_ingest()
    else:
        run_full_ingest()


if __name__ == "__main__":
    main()
