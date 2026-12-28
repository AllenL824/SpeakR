import pytest

from speakr import practice
from speakr.practice import PracticeText


def test_sound_density_uses_leading_sound():
    # "she" leads with "sh", not "s"
    assert practice.sound_density("Sam sells she shells", "s") == (2, 4)


@pytest.mark.parametrize("text, ok", [
    ("Silly Sam sold six salty snacks", True),
    ("The cat sat on the mat today", False),          # too few s-words
    ("Sam sold 6 snacks", False),                     # digits
])
def test_check_twister(text, ok):
    assert (practice.check(text, "s", "twister") is None) == ok


def test_rejected_text_retries_then_falls_back(monkeypatch):
    calls = []

    def fake(system, user, schema):
        calls.append(user)
        return PracticeText(text="The cat sat on the mat today")

    monkeypatch.setattr(practice, "generate_structured", fake)
    out = practice.generate_practice("s", "twister")
    assert len(calls) == 2 and "rejected because" in calls[1]
    assert out["ai_generated"] is False and out["text"] == "She sells seashells by the seashore."


def test_good_text_is_used(monkeypatch):
    monkeypatch.setattr(practice, "generate_structured", lambda s, u, schema: PracticeText(text="Silly Sam sold six salty snacks"))
    out = practice.generate_practice("s", "twister")
    assert out["ai_generated"] and out["sound_words"] == 6
