"""The single LLM call: classify flagged moments and write grounded coaching."""
import hashlib
import json
import os
import re
import time
from typing import Literal

from pydantic import BaseModel

from . import config

EventType = Literal["sound_repetition", "word_repetition", "prolongation", "block", "filler", "false_alarm"]


class Event(BaseModel):
    word_index: int | None
    word: str
    start: float
    end: float
    type: EventType
    confidence: float
    evidence: str


class Analysis(BaseModel):
    events: list[Event]
    exercise: Literal["pacing_drill", "easy_onset", "pausing_practice", "repeat_passage"]
    feedback: str


SYSTEM_PROMPT = """You are a supportive read-aloud practice coach and a careful annotator. You are NOT a clinician: never diagnose or name any condition.
INPUT: a passage, an enriched transcript (per-word timing, voiced_frac, alignment status, rule flags), and METRICS.
TASK 1 — events: return one event for EACH flagged word or region:
- sound_repetition: a sound/syllable or cut-off fragment repeated (k-k-cat, "s- sun")
- word_repetition: a whole word repeated
- prolongation: a sound held/stretched
- block: a silent stuck moment mid-phrase
- filler: um/uh/er
- false_alarm: explainable (transcription error, natural pause, reading style)
Rules: every 'repetition' flag -> word_repetition or sound_repetition (never false_alarm). Every 'filler' flag -> filler.
'stretched_word': voiced_frac < 0.5 -> block; voiced_frac > 0.8 and much longer than expected -> prolongation; only mildly long -> false_alarm.
'mid_phrase_silence' -> block unless at a natural phrase boundary.
Copy word_index, word, start, end from the transcript. evidence must quote the numbers you used (e.g. "dur=1.40 vs expected=0.22, voiced_frac=0.18").
TASK 2 — coaching: choose ONE exercise (pacing_drill, easy_onset, pausing_practice, repeat_passage) and write 2-3 warm, specific sentences.
Any number you mention MUST appear in METRICS. Do not invent counts."""

FALLBACK_FEEDBACK = "Nice work getting a take down. Read the passage once more at an easy, steady pace."
RETRY_NOTE = "\n\nYour previous feedback used numbers not in METRICS. Use only METRICS numbers."


_failed_at: dict[str, float] = {}  # model -> time it last failed


def provider_of(model: str) -> str:
    """The provider is picked per model by name, so LLM_MODEL and LLM_BACKUP_MODEL can use different providers."""
    return "anthropic" if model.startswith("claude") else "gemini"


def model_key(model: str) -> str:
    return os.environ.get(config.LLM_KEY_ENV[provider_of(model)], "")


def llm_models() -> list[str]:
    """Configured models that have a key, in order, skipping ones that failed recently (unless that leaves none)."""
    if config.LLM_PROVIDER == "none":
        return []
    models = [m for m in (config.LLM_MODEL, config.LLM_BACKUP_MODEL) if m and model_key(m)]
    fresh = [m for m in models if time.time() - _failed_at.get(m, 0) > config.LLM_SKIP_FAILED_S]
    return fresh or models


def mark_failed(model: str):
    _failed_at[model] = time.time()


def gemini_client(key: str):
    """One attempt per model with a timeout, so an overloaded model fails fast and the backup takes over."""
    from google import genai
    from google.genai import types

    return genai.Client(api_key=key, http_options=types.HttpOptions(
        timeout=config.LLM_TIMEOUT_S * 1000, retry_options=types.HttpRetryOptions(attempts=1)))


def anthropic_client(key: str):
    import anthropic

    return anthropic.Anthropic(api_key=key, timeout=config.CLAUDE_TIMEOUT_S, max_retries=1)


def _call_model(system: str, user: str) -> Analysis:
    return generate_structured(system, user, Analysis)


def _structured_once(model: str, system: str, user: str, schema):
    if provider_of(model) == "anthropic":
        r = anthropic_client(model_key(model)).messages.parse(
            model=model, max_tokens=16000, system=system,
            messages=[{"role": "user", "content": user}],
            output_format=schema, output_config={"effort": config.CLAUDE_EFFORT},
        )
        if r.stop_reason == "refusal":
            raise RuntimeError(f"{model} declined the request")
        if r.parsed_output is None:
            raise RuntimeError(f"{model} returned no parsable output")
        return r.parsed_output
    client = gemini_client(model_key(model))  # keep a reference: the SDK closes the client when it is garbage-collected
    r = client.models.generate_content(
        model=model, contents=user,
        config={"system_instruction": system, "response_mime_type": "application/json", "response_schema": schema},
    )
    if r.parsed is None:
        raise RuntimeError(f"{model} returned no parsable output")
    return r.parsed


def generate_structured(system: str, user: str, schema):
    """One structured-output call. Tries LLM_MODEL, then LLM_BACKUP_MODEL (which may be another provider)."""
    models = llm_models()
    if not models:
        raise RuntimeError("no LLM configured")
    for n, model in enumerate(models):
        try:
            return _structured_once(model, system, user, schema)
        except Exception:
            mark_failed(model)
            if n == len(models) - 1:
                raise


def allowed_numbers(metrics: dict) -> set[str]:
    allowed = set()
    for v in metrics.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed |= {str(v), str(int(v)), f"{v:.1f}"}
    return allowed


def grounded(feedback: str, metrics: dict) -> bool:
    allowed = allowed_numbers(metrics)
    return all(n in allowed for n in re.findall(r"\d+(?:\.\d+)?", feedback))


def _cache_path(user: str):
    key = config.LLM_PROVIDER + config.LLM_MODEL + SYSTEM_PROMPT + user
    return config.CACHE_DIR / f"llm_{hashlib.sha256(key.encode()).hexdigest()}.json"


def analyze(enriched: str, metrics: dict) -> Analysis:
    user = enriched + "\n\nMETRICS: " + json.dumps(metrics)
    cache = _cache_path(user)
    if cache.exists():
        return Analysis.model_validate_json(cache.read_text())

    result = _call_model(SYSTEM_PROMPT, user)
    if not grounded(result.feedback, metrics):
        retry = _call_model(SYSTEM_PROMPT, user + RETRY_NOTE)
        result = retry if grounded(retry.feedback, metrics) else result.model_copy(update={"feedback": FALLBACK_FEEDBACK})
    result = result.model_copy(update={"events": [e for e in result.events if e.type != "false_alarm"]})
    cache.write_text(result.model_dump_json())
    return result


RULE_TYPES = {"filler": "filler", "unexplained_sound": "filler", "stretched_word": "prolongation",
              "mid_phrase_silence": "block"}


def rules_events(flags, words) -> list[Event]:
    events = []
    for f in flags:
        if f.kind == "repetition":
            etype = "sound_repetition" if "fragment" in f.detail else "word_repetition"
        else:
            etype = RULE_TYPES[f.kind]
        word = words[f.word_index].text if f.word_index is not None else "(sound)"
        events.append(Event(word_index=f.word_index, word=word, start=f.start, end=f.end, type=etype,
                            confidence=0.5, evidence=f"rule: {f.kind}"))
    return events


def analyze_with_fallback(enriched: str, metrics: dict, flags, words) -> dict:
    try:
        a = analyze(enriched, metrics)
        return {"events": a.events, "exercise": a.exercise, "feedback": a.feedback, "used_fallback": False}
    except Exception:
        return {"events": rules_events(flags, words), "exercise": "repeat_passage",
                "feedback": FALLBACK_FEEDBACK, "used_fallback": True}
