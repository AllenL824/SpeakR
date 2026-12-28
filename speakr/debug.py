"""Tuning tool: python -m speakr.debug <audio_path> <passage_id> [--no-llm]"""
import argparse
import json

from . import config
from .analysis import align, build_enriched, compute_metrics, find_flags, speech_regions
from .transcribe import transcribe


def section(title):
    print(f"\n=== {title} ===")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio")
    p.add_argument("passage_id")
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args()

    passage = (config.PASSAGES_DIR / f"{args.passage_id}.txt").read_text().strip()
    words = transcribe(args.audio)
    regions = speech_regions(args.audio)
    aligned = align(words, passage)
    flags = find_flags(words, regions)
    enriched = build_enriched(words, aligned, flags, passage, regions)
    metrics = compute_metrics(words, aligned, regions, flags)

    section(f"WORDS ({len(words)})")
    for i, w in enumerate(words):
        print(f"[{i}] {w.text!r} {w.start:.2f}-{w.end:.2f}")
    section(f"VAD REGIONS ({len(regions)})")
    print(", ".join(f"{s:.2f}-{e:.2f}" for s, e in regions))
    section(f"FLAGS ({len(flags)})")
    for f in flags:
        print(f"{f.kind:20} {f.start:6.2f}-{f.end:6.2f}  word={f.word_index}  {f.detail}")
    section("ENRICHED TRANSCRIPT")
    print(enriched)
    section("METRICS")
    print(json.dumps(metrics))

    if args.no_llm:
        return
    from .llm import analyze_with_fallback

    result = analyze_with_fallback(enriched, metrics, flags, words)
    section("EVENTS" + (" (rules-only fallback)" if result["used_fallback"] else ""))
    for e in result["events"]:
        print(f"{e.type:17} [{e.word_index}] {e.word!r} {e.start:.2f}-{e.end:.2f} conf={e.confidence:.2f}  {e.evidence}")
    section(f"FEEDBACK ({result['exercise']})")
    print(result["feedback"])


if __name__ == "__main__":
    main()
