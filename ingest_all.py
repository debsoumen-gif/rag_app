import argparse
import logging
import os
from datetime import datetime
from pathlib import Path

from flask import Flask, request, redirect, url_for, render_template_string
from redis import Redis
from rq import Queue

import tasks

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
AUDIO_DIR = DATA_DIR / "audio"
PDF_DIR = DATA_DIR / "pdf"
LOGS_DIR = BASE / "logs"

for d in [DATA_DIR, AUDIO_DIR, PDF_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "ingest_all.log"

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

redis_conn = Redis()
rq_queue = Queue("rag_queue", connection=redis_conn)

app = Flask(__name__)

UPLOAD_HTML = """
<!DOCTYPE html>
<html>
<body>
  <h1>RAG Ingestion Upload</h1>
  <p>Time: {{ now }}</p>
  <form action="/upload" method="post" enctype="multipart/form-data">
    <p>Type:
      <select name="kind">
        <option value="audio">Audio (MP3)</option>
        <option value="pdf">PDF</option>
      </select>
    </p>
    <p><input type="file" name="file"></p>
    <p><input type="submit" value="Upload & Queue Ingest"></p>
  </form>
</body>
</html>
"""


@app.route("/")
def home():
    return redirect(url_for("upload"))


@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "GET":
        return render_template_string(
            UPLOAD_HTML, now=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

    kind = request.form.get("kind")
    f = request.files.get("file")
    if not f or not kind:
        return "Missing file or kind", 400

    dest = (AUDIO_DIR if kind == "audio" else PDF_DIR) / f.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    f.save(dest)

    rq_queue.enqueue(tasks.run_audio_ingest)
    rq_queue.enqueue(tasks.run_pdf_ingest)
    rq_queue.enqueue(tasks.run_index_build)

    return redirect(url_for("upload"))


def run_full_ingest():
    rq_queue.enqueue(tasks.run_audio_ingest)
    rq_queue.enqueue(tasks.run_pdf_ingest)
    rq_queue.enqueue(tasks.run_index_build)


def main():
    parser = argparse.ArgumentParser(description="RAG Ingestion Orchestrator")
    parser.add_argument("--web", action="store_true", help="Run upload web UI (Flask).")
    parser.add_argument("--once", action="store_true", help="Queue a single full ingest.")
    args = parser.parse_args()

    if args.web:
        app.run(host="0.0.0.0", port=5001, debug=False)
    elif args.once:
        run_full_ingest()
    else:
        run_full_ingest()


if __name__ == "__main__":
    main()