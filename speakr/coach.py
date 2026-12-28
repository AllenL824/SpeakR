"""'Ask your coach': a tool-using chat about ONE analyzed recording, with number grounding."""
import hashlib
import json
import re

from . import config
from .llm import allowed_numbers, anthropic_client, gemini_client, llm_models, mark_failed, model_key, provider_of
from .practice import generate_practice

COACH_PROMPT = (
    "You are a warm read-aloud practice coach answering questions about ONE recording. Always call tools to look "
    "up facts about the reading before answering; never guess facts. Only mention measurements (seconds, rates, "
    "percentages, counts of stumbles) that appear in tool results. Never diagnose or name any condition. Keep answers to 2–4 sentences (up to 6 short lines when "
    "giving an exercise). If asked something unrelated to this reading or to speaking practice, gently steer back.\n"
    "When asked for exercises or practice: call get_practice_words and get_drill, then build a fresh, concrete "
    "exercise around the user's OWN stumble words (for example, practice phrases from their passage that contain "
    "those words). Pick a different drill variation than any you already gave earlier in this chat; never repeat "
    "an exercise. You may invent new practice phrases and use small counts in instructions (\"repeat it 3 "
    "times\"), but never invent a measurement about the reading.\n"
    "Whenever your answer includes a tongue twister or a practice passage, you MUST get it by calling "
    "make_practice_text (kind 'twister' or 'passage') and quote its text exactly; never write one yourself. It is "
    "freshly written for the user's problem sound and checked by code. Don't mention tools or corrections to the user."
)
NO_ANALYSIS = "Analyze a reading first, then ask me about it."
NO_LLM = "The coach needs an LLM connection right now. Your full analysis is above."
UNGROUNDED = "I can only quote numbers I measured; check the evidence table above for the details."
RETRY_NOTE = "\n\n(Use only numbers from tool results.)"

DRILLS = {
    "pacing_drill": [
        "Read one sentence at a time at a slow, even pace, tapping a finger once per word to keep rhythm.",
        "Read a sentence at half speed, then at normal speed, then at half speed again, keeping every word the same length.",
        "Read with a metronome app at a slow, comfortable beat, one word per click, then speed it up slightly.",
        "Underline the longest words in a sentence and give them the same easy rhythm as the short words around them.",
    ],
    "easy_onset": [
        "Start each word with a soft, breathy beginning, letting the first sound glide out instead of pushing it.",
        "Sigh gently into the first sound of a tricky word ('hhh-strikes'), then let the rest of the word follow.",
        "Touch the first consonant lightly, as if barely tapping it, and slide straight into the vowel.",
        "Hum for a moment before a tricky word, then let the word ride out on that steady flow of air.",
    ],
    "pausing_practice": [
        "Mark the commas and periods, then pause only there: breathe in at each mark and keep the phrase between marks flowing.",
        "Split a sentence into short chunks of 3–5 words, breathe before each chunk, and link the words inside it smoothly.",
        "Read a sentence and deliberately pause before a tricky word, take an easy breath, then say it softly.",
        "Read a phrase on one breath, stop, breathe calmly, and start the next phrase only when you feel settled.",
    ],
    "repeat_passage": [
        "Read the whole passage again at an easy, steady pace, then compare your new take with this one.",
        "Read only the sentence where you stumbled most, three times in a row, a little smoother each time.",
        "Read the passage aloud while lightly emphasizing the first word of each phrase, then read it again naturally.",
        "Whisper-read the passage once, then read it aloud at a normal volume with the same relaxed flow.",
    ],
}
DRILL_FOR_STUMBLE = {"block": "easy_onset", "prolongation": "easy_onset", "sound_repetition": "pacing_drill",
                     "word_repetition": "pacing_drill", "filler": "pausing_practice"}


def make_tools(result: dict):
    """Build the four read-only tools as closures over one pipeline result. Returns (tools, seen)."""
    seen: list[str] = []
    words, events, enriched = result["words"], result["events"], result["enriched"].splitlines()

    def out(obj) -> str:
        s = json.dumps(obj)
        seen.append(s)
        return s

    def get_metrics() -> str:
        """Get the reading's measured metrics: speaking rate, accuracy, long pauses, fillers and total time."""
        return out(result["metrics"])

    def get_events() -> str:
        """List every flagged stumble with its word, type, time span, confidence and measured evidence."""
        return out([{"index": e.word_index, "word": e.word, "type": e.type, "start": e.start, "end": e.end,
                     "confidence": e.confidence, "evidence": e.evidence} for e in events])

    def get_word_context(word_index: int) -> str:
        """Get the measured timing line for one transcript word, the 3 words on each side, and any events on it."""
        if not isinstance(word_index, int) or not 0 <= word_index < len(words):
            return out({"error": "no such word"})
        line = next((l for l in enriched if l.startswith(f"[{word_index}] ")), "")
        lo, hi = max(0, word_index - 3), min(len(words), word_index + 4)
        return out({"line": line, "context": " ".join(w.text for w in words[lo:hi]),
                    "events": [e.model_dump() for e in events if e.word_index == word_index]})

    def get_drill(exercise: str) -> str:
        """Get several variations of a practice exercise: pacing_drill, easy_onset, pausing_practice or repeat_passage."""
        return out({"exercise": exercise, "variations": DRILLS.get(exercise, DRILLS["repeat_passage"])})

    made: list[str] = []

    def make_practice_text(kind: str) -> str:
        """Write a NEW practice text packed with the user's problem sound: kind 'twister' (one sentence) or 'passage' (2-3 sentences)."""
        practice = generate_practice(result["problem_sound"][0] or "s", "passage" if kind == "passage" else "twister",
                                     avoid=made)
        made.append(practice["text"])
        return out(practice)

    def get_practice_words() -> str:
        """Get the words the user stumbled on, each with its stumble type, the suggested exercise, and the surrounding phrase from their reading."""
        items = []
        for e in events:
            if e.word_index is None or not 0 <= e.word_index < len(words):
                continue
            lo, hi = max(0, e.word_index - 4), min(len(words), e.word_index + 5)
            items.append({"word": e.word.strip(".,;:!?"), "type": e.type,
                          "suggested_exercise": DRILL_FOR_STUMBLE.get(e.type, "repeat_passage"),
                          "phrase": " ".join(w.text for w in words[lo:hi])})
        return out(items or [{"note": "no stumbles flagged; suggest pacing or repeat_passage practice"}])

    return [get_metrics, get_events, get_word_context, get_drill, get_practice_words, make_practice_text], seen


# A "measurement" is a decimal, or a number followed by a unit or a counted thing. Plain counts in
# instructions ("repeat it 3 times") are not measurements and are not checked.
MEASUREMENT = re.compile(
    r"(?<![\d.])\d+\.\d+|(?<![\d.])\d+(?![\d.])(?=\s*(?:s\b|sec|second|%|percent|wpm|words? per minute|long pause|pause|filler|moment"
    r"|stumble|block|repetition|prolongation))", re.IGNORECASE)


def answer_grounded(answer: str, seen: list[str], metrics: dict) -> bool:
    allowed = {float(n) for n in allowed_numbers(metrics)}
    for s in seen:
        allowed |= {float(n) for n in re.findall(r"\d+(?:\.\d+)?", s)}
    return all(float(n) in allowed for n in MEASUREMENT.findall(answer))


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    if isinstance(content, dict):
        return content.get("text", "")
    return str(content)


def _ask_claude(model: str, question: str, history: list, tools) -> str:
    from anthropic import beta_tool

    messages = [{"role": "assistant" if m["role"] == "assistant" else "user", "content": _text(m["content"])}
                for m in history]
    messages.append({"role": "user", "content": question})
    runner = anthropic_client(model_key(model)).beta.messages.tool_runner(
        model=model, max_tokens=16000, system=COACH_PROMPT, tools=[beta_tool(t) for t in tools],
        messages=messages, output_config={"effort": config.CLAUDE_EFFORT},
    )
    last = None
    for last in runner:
        pass
    if last is None or last.stop_reason == "refusal":
        raise RuntimeError(f"{model} gave no answer")
    text = "\n".join(b.text for b in last.content if b.type == "text").strip()
    if not text:
        raise RuntimeError(f"{model} returned no text")
    return text


def _ask_gemini(model: str, question: str, history: list, tools) -> str:
    from google.genai import types

    contents = [types.Content(role="model" if m["role"] == "assistant" else "user",
                              parts=[types.Part(text=_text(m["content"]))]) for m in history]
    contents.append(types.Content(role="user", parts=[types.Part(text=question)]))
    cfg = types.GenerateContentConfig(
        system_instruction=COACH_PROMPT, tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=6))
    client = gemini_client(model_key(model))  # keep a reference: the SDK closes the client when it is garbage-collected
    r = client.models.generate_content(model=model, contents=contents, config=cfg)
    if not r.text:
        raise RuntimeError(f"{model} returned no text")
    return r.text.strip()


def _ask(question: str, history: list, tools) -> str:
    models = llm_models()
    if not models:
        raise RuntimeError("no LLM configured")
    for n, model in enumerate(models):
        try:
            ask = _ask_claude if provider_of(model) == "anthropic" else _ask_gemini
            return ask(model, question, history, tools)
        except Exception:
            mark_failed(model)
            if n == len(models) - 1:
                raise


def _cache_path(question: str, history: list, result: dict):
    convo = json.dumps([[m["role"], _text(m["content"])] for m in history])
    key = "|".join([config.LLM_MODEL, COACH_PROMPT, result["enriched"], convo, question.strip().lower()])
    return config.CACHE_DIR / f"coach_{hashlib.sha256(key.encode()).hexdigest()}.txt"


def ask_coach(question: str, history: list, result: dict | None) -> str:
    """Answer a question about one analysis. Good answers are cached, so a repeated question replays instantly."""
    if not result:
        return NO_ANALYSIS
    cache = _cache_path(question, history, result)
    if cache.exists():
        return cache.read_text()
    try:
        tools, seen = make_tools(result)
        answer = _ask(question, history, tools)
        if not answer_grounded(answer, seen, result["metrics"]):
            answer = _ask(question + RETRY_NOTE, history, tools)
            if not answer_grounded(answer, seen, result["metrics"]):
                return UNGROUNDED
        cache.write_text(answer)
        return answer
    except Exception:
        return NO_LLM
