"""AI-written practice text aimed at the user's problem sound, checked by code before use."""
import re
from typing import Literal

from pydantic import BaseModel

from . import config
from .coaching import leading_sound, tongue_twister
from .llm import generate_structured

Kind = Literal["twister", "passage"]

PRACTICE_PROMPT = (
    "You write short read-aloud practice texts for a speech practice app. Write natural, friendly English that is "
    "easy to read aloud. Pack it with words that START with the target sound. No numbers or digits, no names of "
    "real people, no medical or diagnostic language. Return only the text."
)
SHAPES = {  # kind -> (description for the model, min words, max words, min share of target-sound words)
    "twister": ("a one-sentence tongue twister of 7-12 words", 5, 16, config.PRACTICE_TWISTER_DENSITY),
    "passage": ("a practice passage of 3 sentences and 30-45 words in total", 18, 60, config.PRACTICE_PASSAGE_DENSITY),
}
FALLBACK_PASSAGES = {"s": "sea_shore", "p": "pebble_path"}


class PracticeText(BaseModel):
    text: str


def sound_density(text: str, sound: str) -> tuple[int, int]:
    """(words starting with the target sound, total words)."""
    words = [w for w in re.findall(r"[A-Za-z']+", text)]
    return sum(leading_sound(w) == sound for w in words), len(words)


def check(text: str, sound: str, kind: Kind) -> str | None:
    """None if the text is usable, otherwise the reason it isn't."""
    _, lo, hi, density = SHAPES[kind]
    hits, total = sound_density(text, sound)
    if re.search(r"\d", text):
        return "it contains digits"
    if not lo <= total <= hi:
        return f"it has {total} words; it needs {lo}-{hi}"
    if hits < density * total:
        return f"only {hits} of {total} words start with '{sound}'; it needs at least {round(density * total)}"
    return None


def fallback(sound: str, kind: Kind) -> str:
    if kind == "passage" and sound in FALLBACK_PASSAGES:
        return (config.PASSAGES_DIR / f"{FALLBACK_PASSAGES[sound]}.txt").read_text().strip()
    return tongue_twister(sound)


def generate_practice(sound: str, kind: Kind = "twister", avoid: list[str] | None = None) -> dict:
    """Ask the LLM for a new text dense in `sound`; retry once with the reason it failed; else a built-in text."""
    shape = SHAPES[kind][0]
    user = f"Target sound: '{sound}' (at the start of words). Write {shape}."
    if avoid:
        user += " Make it different from these: " + " | ".join(avoid[-5:])
    for _ in range(2):
        try:
            text = generate_structured(PRACTICE_PROMPT, user, PracticeText).text.strip()
        except Exception:
            continue  # e.g. a 503 from an overloaded model; one more try before the built-in text
        problem = check(text, sound, kind)
        if problem is None:
            hits, total = sound_density(text, sound)
            return {"sound": sound, "kind": kind, "text": text, "sound_words": hits, "total_words": total,
                    "ai_generated": True}
        user += f" Your previous attempt was rejected because {problem}. Try again."
    text = fallback(sound, kind)
    hits, total = sound_density(text, sound)
    return {"sound": sound, "kind": kind, "text": text, "sound_words": hits, "total_words": total,
            "ai_generated": False}
