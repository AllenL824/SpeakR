"""Measurement: audio decoding, voice activity, alignment, rule flags and metrics."""
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from . import config
from .transcribe import Word, normalize


@dataclass
class AlignedWord:
    status: str  # matched | substituted | inserted | skipped
    passage_word: str | None
    word: Word | None


@dataclass
class Flag:
    kind: str  # repetition | filler | stretched_word | mid_phrase_silence | unexplained_sound
    start: float
    end: float
    word_index: int | None  # None for VAD-region flags
    detail: str


# ---------- audio ----------

def load_audio(path) -> np.ndarray:
    from pydub import AudioSegment

    seg = AudioSegment.from_file(path).set_channels(1).set_frame_rate(config.SAMPLE_RATE).set_sample_width(2)
    return np.frombuffer(seg.raw_data, np.int16).astype(np.float32) / 32768


def regions_from_samples(samples: np.ndarray, sr: int = config.SAMPLE_RATE) -> list[tuple[float, float]]:
    frame = int(sr * config.VAD_FRAME_MS / 1000)
    hop = int(sr * config.VAD_HOP_MS / 1000)
    if len(samples) < frame:
        return []
    n = 1 + (len(samples) - frame) // hop
    rms = np.array([np.sqrt(np.mean(samples[i * hop: i * hop + frame] ** 2)) for i in range(n)])
    ref = np.percentile(rms, 95)
    if ref <= 0:
        return []
    speech = rms > config.VAD_THRESHOLD_RATIO * ref

    regions = []
    start = None
    for i, s in enumerate(speech):
        if s and start is None:
            start = i
        elif not s and start is not None:
            regions.append([start * hop / sr, ((i - 1) * hop + frame) / sr])
            start = None
    if start is not None:
        regions.append([start * hop / sr, ((n - 1) * hop + frame) / sr])

    merged = []
    for r in regions:
        if merged and r[0] - merged[-1][1] < config.VAD_MIN_SILENCE:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [(round(s, 3), round(e, 3)) for s, e in merged if e - s >= config.VAD_MIN_SPEECH]


def speech_regions(path) -> list[tuple[float, float]]:
    return regions_from_samples(load_audio(path))


# ---------- alignment ----------

def align(words: list[Word], passage: str) -> list[AlignedWord]:
    passage_words = passage.split()
    a = [normalize(w.text) for w in words]
    b = [normalize(p) for p in passage_words]
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(a=a, b=b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [AlignedWord("matched", passage_words[j1 + k], words[i1 + k]) for k in range(i2 - i1)]
        elif op == "replace":
            n = min(i2 - i1, j2 - j1)
            out += [AlignedWord("substituted", passage_words[j1 + k], words[i1 + k]) for k in range(n)]
            out += [AlignedWord("inserted", None, words[i]) for i in range(i1 + n, i2)]
            out += [AlignedWord("skipped", passage_words[j], None) for j in range(j1 + n, j2)]
        elif op == "delete":
            out += [AlignedWord("inserted", None, words[i]) for i in range(i1, i2)]
        elif op == "insert":
            out += [AlignedWord("skipped", passage_words[j], None) for j in range(j1, j2)]
    return out


# ---------- flags ----------

def syllable_count(word: str) -> int:
    return max(1, len(re.findall(r"[aeiouy]+", normalize(word))))


def expected_duration(word: str) -> float:
    return max(syllable_count(word) * config.SECONDS_PER_SYLLABLE, config.MIN_EXPECTED_DURATION)


def _ends_sentence(raw: str) -> bool:
    return bool(raw) and raw[-1] in config.SENTENCE_END and not raw.endswith("...")


def _is_prefix(a: str, b: str) -> bool:
    return bool(a) and len(b) > len(a) and b.startswith(a)


def find_flags(words: list[Word], regions: list[tuple[float, float]]) -> list[Flag]:
    flags: list[Flag] = []
    flagged: set[int] = set()
    tokens = [(i, normalize(w.text)) for i, w in enumerate(words) if normalize(w.text)]

    # 1. repetition runs (whole words, or cut-off fragments like "be... Be... Beyond")
    k = 0
    while k < len(tokens):
        j = k
        while j + 1 < len(tokens) and tokens[j + 1][1] == tokens[k][1]:
            j += 1
        if j > k:
            first, last, tok, count = tokens[k][0], tokens[j][0], tokens[k][1], j - k + 1
            nxt = tokens[j + 1][1] if j + 1 < len(tokens) else ""
            if _is_prefix(tok, nxt):
                detail = f"cut-off fragment '{tok}' x{count} before '{nxt}'"
            else:
                detail = f"'{tok}' repeated {count}x"
            flags.append(Flag("repetition", words[first].start, words[last].end, first, detail))
            flagged.update(t[0] for t in tokens[k: j + 1])
        k = j + 1

    # 2. single cut-off fragments ("s- sun", "be... beyond")
    for pos, (i, tok) in enumerate(tokens):
        if i in flagged:
            continue
        raw = words[i].text
        nxt = tokens[pos + 1][1] if pos + 1 < len(tokens) else ""
        if ("-" in raw and any(c.isalpha() for c in raw)) or (raw.endswith("...") and _is_prefix(tok, nxt)):
            flags.append(Flag("repetition", words[i].start, words[i].end, i, "cut-off fragment"))
            flagged.add(i)

    # 3. fillers
    for i, tok in tokens:
        if tok in config.FILLERS and i not in flagged:
            flags.append(Flag("filler", words[i].start, words[i].end, i, f"filler '{tok}'"))
            flagged.add(i)

    # 4. stretched words
    for i, w in enumerate(words):
        if i in flagged or not normalize(w.text):
            continue
        dur, exp = w.end - w.start, expected_duration(w.text)
        if dur > config.STRETCH_RATIO * exp:
            flags.append(Flag("stretched_word", w.start, w.end, i, f"dur={dur:.2f} vs expected={exp:.2f}"))

    # 5. mid-phrase silences
    for i in range(1, len(words)):
        gap = words[i].start - words[i - 1].end
        if gap > config.GAP_THRESHOLD and not _ends_sentence(words[i - 1].text):
            flags.append(Flag("mid_phrase_silence", words[i - 1].end, words[i].start, i, f"gap={gap:.2f}s"))

    # 6. sound regions no word explains
    for s, e in regions:
        if not any(min(e, w.end) - max(s, w.start) >= config.REGION_WORD_OVERLAP for w in words):
            flags.append(Flag("unexplained_sound", s, e, None, f"sound {s:.2f}-{e:.2f}s with no word"))

    return sorted(flags, key=lambda f: f.start)


def voiced_fraction(word: Word, regions: list[tuple[float, float]]) -> float:
    dur = word.end - word.start
    if dur <= 0:
        return 1.0
    overlap = sum(max(0.0, min(e, word.end) - max(s, word.start)) for s, e in regions)
    return min(1.0, max(0.0, overlap / dur))


# ---------- LLM input + metrics ----------

def build_enriched(words, aligned, flags, passage, regions) -> str:
    status = {id(a.word): a.status for a in aligned if a.word is not None}
    lines = [f"PASSAGE: {passage}", "",
             "TRANSCRIPT (one word per line; voiced_frac = share of the word's span with actual voice):"]
    for i, w in enumerate(words):
        dur = w.end - w.start
        gap = w.start - words[i - 1].end if i else 0.0
        kinds = [f"{f.kind}({f.detail})" for f in flags if f.word_index == i]
        lines.append(
            f"[{i}] word={w.text!r} start={w.start:.2f} end={w.end:.2f} dur={dur:.2f} "
            f"expected={expected_duration(w.text):.2f} voiced_frac={voiced_fraction(w, regions):.2f} "
            f"gap_before={gap:.2f} status={status.get(id(w), 'inserted')} flags={','.join(kinds) or 'none'}"
        )
    skipped = [a.passage_word for a in aligned if a.status == "skipped"]
    if skipped:
        lines.append("SKIPPED PASSAGE WORDS: " + " ".join(skipped))
    unexplained = [f"{f.start:.2f}-{f.end:.2f}s" for f in flags if f.kind == "unexplained_sound"]
    if unexplained:
        lines.append("UNEXPLAINED SOUND REGIONS: " + ", ".join(unexplained))
    return "\n".join(lines)


def compute_metrics(words, aligned, regions, flags) -> dict:
    speech = sum(e - s for s, e in regions)
    total = words[-1].end - words[0].start if words else 0
    matched = sum(a.status == "matched" for a in aligned)
    passage_len = sum(a.status != "inserted" for a in aligned)
    return {
        "speaking_wpm": round(len(words) / total * 60) if total else 0,
        "articulation_wpm": round(len(words) / speech * 60) if speech else 0,
        "accuracy_pct": round(100 * matched / passage_len) if passage_len else 0,
        "long_pauses": sum(f.kind == "mid_phrase_silence" for f in flags),
        "fillers": sum(f.kind == "filler" for f in flags),
        "total_seconds": round(total, 1),
    }
