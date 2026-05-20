# llm_client.py — Non-streaming, stable LLM wrapper for Ollama

import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
PRIMARY_MODEL = "qwen2.5:0.5b"


def _raw_call_ollama(prompt: str, model: str) -> str:
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        data = resp.json()
        return (data.get("response") or "").strip()
    except Exception:
        return ""


def call_llm(prompt: str, model: str = None) -> str:
    return _raw_call_ollama(prompt, model or PRIMARY_MODEL)


def call_llm_with_retry(prompt: str) -> str:
    # 1) Try full prompt
    resp = call_llm(prompt)
    if resp:
        return resp

    # 2) Try compact prompt
    compact = prompt[-1500:]
    resp = call_llm(compact)
    if resp:
        return resp

    return "The model could not generate a reliable answer."
