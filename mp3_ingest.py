from openai import OpenAI
from config import USE_LOCAL_WHISPER

client = OpenAI()

def ingest_mp3_openai(file_path: str) -> str:
    with open(file_path, "rb") as f:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=f
        )
    return transcript.text

def ingest_mp3_local(file_path: str) -> str:
    # We will fill this later when you want local Whisper
    raise NotImplementedError("Local Whisper not implemented yet")

def ingest_mp3(file_path: str) -> str:
    if USE_LOCAL_WHISPER:
        return ingest_mp3_local(file_path)
    else:
        return ingest_mp3_openai(file_path)
