"""Every tuning knob, model id and path lives here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PASSAGES_DIR = ROOT / "data" / "passages"
SAMPLES_DIR = ROOT / "data" / "samples"
CACHE_DIR = ROOT / "cache"
CACHE_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 16000
DEEPGRAM_MODEL = "nova-3"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")  # "none" | "anthropic" | "openai" | "gemini"
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_BACKUP_MODEL = os.getenv("LLM_BACKUP_MODEL", "")  # tried if LLM_MODEL errors
LLM_TIMEOUT_S = 20  # Gemini per-request timeout before falling back
CLAUDE_TIMEOUT_S = 60  # Claude per-request timeout before falling back
CLAUDE_EFFORT = "low"  # low | medium | high: speed vs depth for every Claude call
LLM_SKIP_FAILED_S = 300  # after a model fails, skip it for this long
LLM_KEY_ENV ={"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}

# Flagging thresholds
SECONDS_PER_SYLLABLE = 0.22
MIN_EXPECTED_DURATION = 0.15
STRETCH_RATIO = 2.0
GAP_THRESHOLD = 0.8
REGION_WORD_OVERLAP = 0.05
SENTENCE_END = ".!?;:"
FILLERS = {"um", "uh", "er", "ah", "erm", "hmm", "uhm", "mm"}

# AI practice text: minimum share of words that must start with the target sound
PRACTICE_TWISTER_DENSITY = 0.5
PRACTICE_PASSAGE_DENSITY = 0.25

# Voice activity detection
VAD_FRAME_MS, VAD_HOP_MS = 30, 10
VAD_THRESHOLD_RATIO = 0.1  # speech if frame RMS > ratio * 95th-percentile RMS
VAD_MIN_SPEECH = 0.10
VAD_MIN_SILENCE = 0.15
