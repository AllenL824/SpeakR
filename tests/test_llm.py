import weakref
from types import SimpleNamespace

import pytest

from speakr import config, llm
from speakr.analysis import Flag
from speakr.llm import Analysis, Event
from speakr.transcribe import Word

METRICS = {"speaking_wpm": 120, "articulation_wpm": 188, "accuracy_pct": 98, "long_pauses": 2,
           "fillers": 0, "total_seconds": 26.4}


def event(etype, i=0):
    return Event(word_index=i, word="cat", start=0, end=1, type=etype, confidence=0.9, evidence="dur=1.00")


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)


@pytest.mark.parametrize("text, ok", [
    ("You read at 120 words per minute with 2 long pauses over 26.4 seconds.", True),
    ("You had 5 long pauses.", False),
])
def test_grounded(text, ok):
    assert llm.grounded(text, METRICS) == ok


def test_false_alarms_dropped(monkeypatch):
    monkeypatch.setattr(llm, "_call_model", lambda s, u: Analysis(
        events=[event("block"), event("false_alarm", 1)], exercise="easy_onset", feedback="Steady at 120 wpm."))
    a = llm.analyze("ENRICHED", METRICS)
    assert [e.type for e in a.events] == ["block"]


def test_ungrounded_feedback_retried_then_replaced(monkeypatch):
    calls = []

    def fake(system, user):
        calls.append(user)
        return Analysis(events=[], exercise="pacing_drill", feedback="You paused 7 times.")

    monkeypatch.setattr(llm, "_call_model", fake)
    a = llm.analyze("ENRICHED", METRICS)
    assert len(calls) == 2 and "Use only METRICS numbers" in calls[1]
    assert a.feedback == llm.FALLBACK_FEEDBACK


def test_rules_fallback_when_model_raises(monkeypatch):
    def boom(system, user):
        raise RuntimeError("503")

    monkeypatch.setattr(llm, "_call_model", boom)
    words = [Word("be...", 0, .2), Word("beyond", .3, .8)]
    flags = [Flag("repetition", 0, .2, 0, "cut-off fragment"), Flag("mid_phrase_silence", .2, 1.3, 1, "gap=1.10s")]
    r = llm.analyze_with_fallback("ENRICHED", METRICS, flags, words)
    assert r["used_fallback"] and r["feedback"] == llm.FALLBACK_FEEDBACK
    assert [e.type for e in r["events"]] == ["sound_repetition", "block"]


# ---------- coach ----------

def coach_result():
    from speakr.analysis import build_enriched
    words = [Word("the", 0, .2), Word("cat", .3, 1.5), Word("sat", 1.6, 1.8)]
    events = [Event(word_index=1, word="cat", start=.3, end=1.5, type="prolongation", confidence=0.9,
                    evidence="dur=1.20 vs expected=0.22")]
    return {"words": words, "events": events, "enriched": build_enriched(words, [], [], "the cat sat", []),
            "metrics": METRICS, "problem_sound": ("c", 1)}


def test_word_context_out_of_range():
    from speakr.coach import make_tools
    tools, seen = make_tools(coach_result())
    get_word_context = tools[2]
    assert '"error"' in get_word_context(99)
    assert "dur=1.20" in get_word_context(1)


@pytest.mark.parametrize("answer, ok", [
    ("'cat' lasted 1.2s against an expected 0.22s, at 120 wpm.", True),
    ("'cat' lasted 3.7 seconds.", False),
])
def test_coach_answer_grounding(answer, ok):
    from speakr.coach import answer_grounded, make_tools
    tools, seen = make_tools(coach_result())
    tools[2](1)
    assert answer_grounded(answer, seen, METRICS) == ok


def test_coach_without_analysis():
    from speakr.coach import ask_coach, NO_ANALYSIS
    assert ask_coach("hi", [], None) == NO_ANALYSIS


def test_instruction_counts_are_not_measurements():
    from speakr.coach import answer_grounded
    assert answer_grounded("Repeat 'strikes' 3 times, then rest for a breath.", [], METRICS)
    assert not answer_grounded("You had 7 long pauses.", [], METRICS)


class ClosingClient:
    """Like the real Gemini client, it closes when nothing refers to it any more."""

    def __init__(self):
        self.models = SimpleNamespace(generate_content=self._generate(state := {"open": True}))
        self._finalizer = weakref.finalize(self, state.update, open=False)

    @staticmethod
    def _generate(state):
        def generate_content(**kwargs):
            assert state["open"], "client was closed before the request"
            return SimpleNamespace(parsed="parsed", text="answer")
        return generate_content


def test_gemini_client_stays_open_during_request(monkeypatch):
    from speakr import coach
    monkeypatch.setattr(llm, "gemini_client", lambda key: ClosingClient())
    monkeypatch.setattr(coach, "gemini_client", lambda key: ClosingClient())
    assert llm._structured_once("gemini-x", "system", "user", None) == "parsed"
    assert coach._ask_gemini("gemini-x", "question", [], []) == "answer"
