from openai import OpenAI

client = OpenAI()

def ingest_mp3_web(file_path: str) -> str:
    """
    Simple ingestion for FastAPI.
    Uses OpenAI Whisper API.
    No ffmpeg, no normalization, no batch logic.
    """
    with open(file_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )
    return transcript.text
