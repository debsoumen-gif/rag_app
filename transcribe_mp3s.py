import json
import logging
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import torch
import whisper
from pydub import AudioSegment
from tqdm import tqdm

BASE = Path(__file__).resolve().parent
AUDIO_DIR = BASE / "data" / "audio"
TRANSCRIPTS_DIR = BASE / "data" / "transcripts_audio"
QUARANTINE_DIR = BASE / "data" / "quarantine_audio"
TEMP_DIR = BASE / "data" / "temp_audio"
LOGS_DIR = BASE / "logs"

for d in [AUDIO_DIR, TRANSCRIPTS_DIR, QUARANTINE_DIR, TEMP_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "transcribe_mp3s.log"

logger = logging.getLogger("transcribe_mp3s")
logger.setLevel(logging.INFO)
fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
ch = logging.StreamHandler()
fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
fh.setFormatter(fmt)
ch.setFormatter(fmt)
logger.handlers.clear()
logger.addHandler(fh)
logger.addHandler(ch)

FAILED_LOG = LOGS_DIR / "failed_audio.json"


def normalize_old_transcripts():
    for f in TRANSCRIPTS_DIR.glob("*.mp3.json"):
        clean = f.with_suffix("").with_suffix(".json")
        if clean.exists():
            f.unlink()
        else:
            f.rename(clean)


def is_valid_audio(path: Path) -> bool:
    try:
        audio = AudioSegment.from_file(path)
        return len(audio) >= 1000
    except:
        return False


def has_min_volume(path: Path, threshold=-45.0) -> bool:
    try:
        audio = AudioSegment.from_file(path)
        return audio.dBFS >= threshold
    except:
        return False


def repair_ffmpeg(input_path: Path, output_path: Path) -> bool:
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(input_path), "-c:a", "copy", str(output_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except:
        return False


def normalize_and_convert(input_path: Path, output_path: Path) -> bool:
    try:
        audio = AudioSegment.from_file(input_path)
        gain = -20.0 - audio.dBFS
        audio = audio.apply_gain(gain)
        audio = audio.set_frame_rate(16000).set_channels(1)
        audio.export(output_path, format="wav")
        return True
    except:
        return False


def transcript_exists(mp3: Path) -> bool:
    return (TRANSCRIPTS_DIR / f"{mp3.stem}.json").exists()


def save_transcript(mp3: Path, data: dict):
    out = TRANSCRIPTS_DIR / f"{mp3.stem}.json"
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def quarantine(path: Path, reason: str):
    dest = QUARANTINE_DIR / path.name
    shutil.move(str(path), str(dest))
    record_failure(path, reason)


def record_failure(mp3: Path, reason: str):
    existing = []
    if FAILED_LOG.exists():
        existing = json.loads(FAILED_LOG.read_text(encoding="utf-8"))
    existing.append({"file": str(mp3), "reason": reason, "time": datetime.now().isoformat()})
    FAILED_LOG.write_text(json.dumps(existing, indent=2), encoding="utf-8")


def main():
    normalize_old_transcripts()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    model = whisper.load_model("base", device=device)

    audio_files = sorted(AUDIO_DIR.glob("*.mp3"))

    for mp3 in tqdm(audio_files, desc="Processing", unit="file"):
        if transcript_exists(mp3):
            continue

        if not is_valid_audio(mp3):
            quarantine(mp3, "invalid_audio")
            continue

        if not has_min_volume(mp3):
            quarantine(mp3, "too_quiet")
            continue

        repaired = TEMP_DIR / f"repaired_{mp3.name}"
        working = repaired if repair_ffmpeg(mp3, repaired) else mp3

        wav = TEMP_DIR / f"{mp3.stem}_16k.wav"
        if not normalize_and_convert(working, wav):
            quarantine(mp3, "normalize_failed")
            continue

        try:
            result = model.transcribe(str(wav), fp16=(device == "cuda"))
            save_transcript(mp3, result)
        except:
            quarantine(mp3, "transcription_failed")

        if wav.exists():
            wav.unlink()
        if repaired.exists():
            repaired.unlink()


if __name__ == "__main__":
    main()
