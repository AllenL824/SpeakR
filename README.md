# 🎙️ SpeakR

**A read-aloud practice companion that shows where you stumbled, the measurements behind each flag, and what to practice next.**

Speech-to-text tells you what you said, not how you said it. SpeakR measures the timing of every word, uses Claude to interpret what it finds, and turns the result into one focused drill.

> SpeakR is a practice tool, not a diagnostic one. It points out moments to practice; it does not assess or diagnose anything.

## What it does

1. **Pick a passage** or type your own, then record or upload a reading.
2. **See your stumbles.** Repetitions, blocks, prolongations and fillers are color-coded in the transcript and shaded on the waveform.
3. **Check the evidence.** Each flag comes with its evidence, such as `dur=1.40 vs expected=0.22, voiced_frac=0.18`.
4. **Get a practice plan** with one exercise and a tongue twister for the sound that tripped you up.
5. **Ask the coach** questions about your reading in a chat.

## How it works

**The code measures. The AI interprets.**

```
audio → Deepgram transcript → align to passage → measure timing and voicing → flag moments
      → Claude classifies each flag and picks an exercise → checked feedback → UI + coach chat
```

| Step | How | Where |
|---|---|---|
| Transcribe | Deepgram `nova-3`, keeping filler words | `speakr/transcribe.py` |
| Align | `difflib` match against the passage | `speakr/analysis.py` |
| Measure | Voice activity detection in NumPy, word durations, pauses | `speakr/analysis.py` |
| Flag | Rules for repetitions, stretched words, silences and fillers | `speakr/analysis.py` |
| Interpret | Claude with structured output | `speakr/llm.py` |
| Coach | Claude agent with tools over your measurements | `speakr/coach.py` |

### Keeping the AI honest

- **Feedback numbers are checked.** If the written feedback contains a number that isn't in the metrics, SpeakR retries once, then falls back to a safe message.
- **The coach looks things up.** It answers using tools that read your results, and code checks the measurements it quotes against what those tools returned.
- **Practice text is checked too.** New tongue twisters must use enough words that start with your target sound, or a built-in one is used instead.
- **It degrades gracefully.** If Claude fails, a Gemini backup takes over if you've set one up. If no model is available, the rules alone still produce an analysis.

## Run it

You need Python 3.13, [ffmpeg](https://ffmpeg.org/) and a [Deepgram](https://deepgram.com/) API key. An Anthropic key enables the full analysis and the coach.

```bash
brew install ffmpeg
git clone https://github.com/AllenL824/SpeakR.git
cd SpeakR
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env        # then add your keys
.venv/bin/python app.py
```

| Key in `.env` | Needed for |
|---|---|
| `DEEPGRAM_API_KEY` | Transcription (required) |
| `ANTHROPIC_API_KEY` | Analysis and coach chat |
| `GEMINI_API_KEY` | Optional backup model |

Run the tests, which need no API keys:

```bash
.venv/bin/python -m pytest -q
```

Print every measurement for one of your own recordings of the rainbow passage (uses Deepgram the first time):

```bash
.venv/bin/python -m speakr.debug path/to/reading.m4a rainbow --no-llm
```

## Privacy

- Recordings are sent to **Deepgram** for transcription.
- The transcript, passage, measurements and your coach questions are sent to **Anthropic**, or to **Google** if the backup model is used. The audio itself is not.
- Transcripts and AI responses are saved in the local `cache/` folder. Deleting it removes those local copies, not anything the providers keep.
- The app runs on your own computer and has no login or usage limits, so add both before hosting it publicly.

This repo includes no voice recordings. To add demo clips to the app, put audio files in `data/samples/` named `<passage>__<label>`, such as `rainbow__demo.m4a`.

## Limitations

- Thresholds are general rules, not tuned to a person, so naturally slow words can be flagged.
- If the transcriber cleans up a stutter, later steps may not recover it.
- English only.
- This version has been checked with unit tests and a few test readings, not with a formal accuracy evaluation.

## Background

SpeakR began at SteelHacks 2026. This version is a rebuild with a new transcription service, a lighter audio pipeline and the coach agent. I built it with Claude Code, working from the plan in [BUILD_SPEC.md](BUILD_SPEC.md), which is lightly edited here to remove details of private test recordings.
