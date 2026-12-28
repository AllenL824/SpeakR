"""Deterministic coaching helpers: problem sound and tongue twister."""
from collections import Counter

from .transcribe import normalize

TWISTERS = {
    "s": "She sells seashells by the seashore.",
    "th": "The thirty-three thankful thinkers thought it through.",
    "p": "Peter Piper picked a peck of pickled peppers.",
    "b": "Betty bought a bit of better butter.",
    "t": "Ten tame tigers took tea together.",
    "k": "How many cookies could a good cook cook?",
    "c": "Crisp crackers crackle and crunch.",
    "w": "Which wristwatch is a Swiss wristwatch?",
    "r": "Round the rugged rocks the ragged rascal ran.",
    "f": "Four fine fresh fish fried fast for Fred.",
}
DEFAULT_TWISTER = "Red leather, yellow leather, red leather, yellow leather."
STUMBLE_TYPES = {"block", "prolongation", "sound_repetition", "word_repetition"}


def leading_sound(word: str) -> str | None:
    w = normalize(word)
    if not w or w[0] in "aeiou":
        return None
    for digraph in ("th", "sh", "ch", "wh"):
        if w.startswith(digraph):
            return digraph
    return w[0]


def problem_sound(events) -> tuple[str | None, int]:
    sounds = [leading_sound(e.word) for e in events if e.type in STUMBLE_TYPES]
    counts = Counter(s for s in sounds if s)
    if not counts:
        return None, 0
    sound, count = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return sound, count


def tongue_twister(sound: str | None) -> str:
    return TWISTERS.get(sound, DEFAULT_TWISTER)
