"""End to end: audio + passage -> everything the UI shows."""
from .analysis import align, build_enriched, compute_metrics, find_flags, speech_regions
from .coaching import problem_sound, tongue_twister
from .llm import analyze_with_fallback
from .transcribe import transcribe


def run_pipeline(audio_path, passage: str) -> dict:
    words = transcribe(audio_path)
    regions = speech_regions(audio_path)
    aligned = align(words, passage)
    flags = find_flags(words, regions)
    enriched = build_enriched(words, aligned, flags, passage, regions)
    metrics = compute_metrics(words, aligned, regions, flags)
    llm = analyze_with_fallback(enriched, metrics, flags, words)
    sound = problem_sound(llm["events"])
    return {
        "words": words, "aligned": aligned, "regions": regions, "flags": flags,
        "enriched": enriched, "metrics": metrics, **llm,
        "problem_sound": sound, "tongue_twister": tongue_twister(sound[0]),
    }
