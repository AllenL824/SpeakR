"""Deepgram transcription with a disk cache."""
import hashlib
import json
import mimetypes
import os
from dataclasses import dataclass

from . import config


@dataclass
class Word:
    text: str  # original token incl. punctuation ("s-", "sun,", "be...")
    start: float
    end: float


def normalize(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalnum() or c == "'")


def _cache_path(data: bytes):
    digest = hashlib.sha256(data + config.DEEPGRAM_MODEL.encode()).hexdigest()
    return config.CACHE_DIR / f"asr_{digest}.json"


def parse_words(response: dict) -> list[Word]:
    raw = response["results"]["channels"][0]["alternatives"][0]["words"]
    return [Word(w.get("punctuated_word") or w["word"], float(w["start"]), float(w["end"])) for w in raw]


def transcribe(path) -> list[Word]:
    data = open(path, "rb").read()
    cache = _cache_path(data)
    if cache.exists():
        return [Word(**w) for w in json.loads(cache.read_text())]

    key = os.environ.get("DEEPGRAM_API_KEY")
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not set in .env")

    import requests

    url = (
        "https://api.deepgram.com/v1/listen"
        f"?model={config.DEEPGRAM_MODEL}&filler_words=true&punctuate=true&smart_format=false&language=en"
    )
    content_type = mimetypes.guess_type(str(path))[0] or "audio/wav"
    r = requests.post(url, headers={"Authorization": f"Token {key}", "Content-Type": content_type}, data=data, timeout=60)
    r.raise_for_status()
    words = parse_words(r.json())
    cache.write_text(json.dumps([w.__dict__ for w in words]))
    return words
