# llm_client.py

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3"   # You can change this to any model you pulled in Ollama

def call_llm(prompt: str) -> str:
    """
    Sends a prompt to a local Ollama model and returns the generated text.
    """

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        }
    )

    data = response.json()

    # Ollama returns the text under "response"
    return data.get("response", "")
