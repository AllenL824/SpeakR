import pytest

from speakr.analysis import align, compute_metrics, find_flags, voiced_fraction, AlignedWord, Flag
from speakr.transcribe import Word


def seq(*items):
    """Build words from (text, start, end) tuples."""
    return [Word(t, s, e) for t, s, e in items]


def kinds(flags):
    return [f.kind for f in flags]


def test_align_skip_insert_substitute():
    words = seq(("the", 0, .2), ("big", .2, .4), ("dog", .4, .6), ("ran", .6, .8), ("um", .8, 1.0), ("home", 1.0, 1.2))
    statuses = [(a.status, a.passage_word) for a in align(words, "the big cat sat ran home")]
    assert ("substituted", "cat") in statuses
    assert ("skipped", "sat") in statuses
    assert ("inserted", None) in statuses
    assert statuses.count(("matched", "the")) == 1


@pytest.mark.parametrize("words, expected_kind, detail_has", [
    (seq(("the", 0, .2), ("the", .3, .5), ("cat", .6, .8)), "repetition", "repeated 2x"),
    (seq(("s-", 0, .1), ("sun", .2, .5)), "repetition", "fragment"),
    (seq(("um", 0, .3), ("cat", .4, .6)), "filler", "um"),
    (seq(("cat", 0, 1.5)), "stretched_word", "dur=1.50"),
])
def test_single_flag(words, expected_kind, detail_has):
    flags = find_flags(words, [])
    assert kinds(flags) == [expected_kind]
    assert detail_has in flags[0].detail


def test_repeated_word_not_also_stretched():
    flags = find_flags(seq(("the", 0, 1.5), ("the", 1.6, 1.8), ("cat", 1.9, 2.1)), [])
    assert kinds(flags) == ["repetition"]


def test_ellipsis_fragment_run_and_block_after_it():
    words = seq(("be...", 0, .2), ("Be...", .4, .6), ("Beyond", 1.6, 2.0))
    flags = find_flags(words, [])
    reps = [f for f in flags if f.kind == "repetition"]
    assert len(reps) == 1 and "fragment" in reps[0].detail
    assert "mid_phrase_silence" in kinds(flags)  # 1.0 s gap after "be..." is not a sentence end


@pytest.mark.parametrize("prev, flagged", [("cat,", True), ("cat.", False)])
def test_gap_after_comma_vs_period(prev, flagged):
    flags = find_flags(seq((prev, 0, .3), ("sat", 1.3, 1.5)), [])
    assert ("mid_phrase_silence" in kinds(flags)) == flagged


def test_unexplained_sound_region():
    flags = find_flags(seq(("cat", 0, .3)), [(0, .3), (2.0, 2.5)])
    assert kinds(flags) == ["unexplained_sound"]


@pytest.mark.parametrize("regions, expected", [([(0, 1)], 1.0), ([(0, .5)], 0.5)])
def test_voiced_fraction(regions, expected):
    assert voiced_fraction(Word("cat", 0, 1), regions) == pytest.approx(expected)


def test_compute_metrics():
    words = seq(("the", 0, .5), ("cat", .5, 1.0), ("um", 1.0, 1.5), ("sat", 1.5, 2.0))
    aligned = [AlignedWord("matched", "the", words[0]), AlignedWord("matched", "cat", words[1]),
               AlignedWord("inserted", None, words[2]), AlignedWord("substituted", "sits", words[3])]
    flags = [Flag("filler", 1.0, 1.5, 2, "")]
    m = compute_metrics(words, aligned, [(0, 1.0)], flags)
    assert m == {"speaking_wpm": 120, "articulation_wpm": 240, "accuracy_pct": 67,
                 "long_pauses": 0, "fillers": 1, "total_seconds": 2.0}
