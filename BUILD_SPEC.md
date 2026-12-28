# BUILD SPEC — SpeakR v2 (1-hour build)

> **Claude Code: this file is your complete spec. Read all of it, then build it in the stages in §8 (Stages 1–4 are the core; Stage 5 is a stretch goal).**
> **Context: a 1.5–2 hour hackathon. Target: about 60 minutes to a working, demo-ready app**, leaving the human time to debug, tune and rehearse.
> Optimize for a convincing live demo to judges, not production hardening. Prefer simple, working code over completeness.
> At each checkpoint, run the tests or command yourself, fix failures, then continue straight to the next stage without waiting for the human. Only pause for the human before Stage 5 if time is short (see Stage 5), or if you're blocked (a key fails, or an API keeps erroring after one retry). If a stage runs long, cut polish, not the checkpoint.
> Build only what this file lists. The "After the hour" items (§10) are not part of your job.
> Write all code from scratch. Don't tune thresholds; the human will tune them afterwards.
> **Git: do not stage, commit or push anything.** The human manages git.
> The environment already exists: `.venv/` (Python 3.13, packages installed), `.env`, `.env.example`, `.gitignore`, system `ffmpeg`. Run Python as `.venv/bin/python`.

---

## 1. What we're building

A local Gradio app for **read-aloud speech practice**. The user picks or types a passage and records or uploads audio. The app then shows:
- metrics (speaking rate, accuracy, pauses, fillers),
- a color-coded transcript of the moments where they stumbled (repetitions, blocks, prolongations, fillers),
- a table of those moments with the measured evidence,
- a waveform of the recording with each stumble shaded by type,
- short, grounded coaching from an LLM with a matching tongue twister.

**Demo story for judges:** "Read a passage, and in seconds you see exactly where you stumbled, the measured evidence, and one drill to fix it. Every number is measured by code; the AI is never allowed to invent one."

**Framing (mandatory):** this is a *practice companion, not a diagnostic tool*. Show a disclaimer. Make sure no text, from the UI or from the LLM, diagnoses anything or names a condition.

**Core rule: the code measures, the LLM interprets.** All numbers come from Python. The LLM only classifies the flagged moments and writes coaching that uses the numbers it was given.

---

## 2. Stack

| Concern | Choice |
|---|---|
| Language | Python 3.11+ |
| UI | Gradio `gr.Blocks` |
| Transcription | Deepgram REST API, `nova-3`, `filler_words=true` |
| Speech/silence | RMS-energy VAD in numpy (no torch) |
| Audio decode | `pydub` + system `ffmpeg` → 16 kHz mono float32 |
| Alignment | `difflib.SequenceMatcher` |
| LLM | **Provider-agnostic, chosen by `config.LLM_PROVIDER`** (not decided yet). **One call per analysis.** See §5 llm.py |
| Plot | `matplotlib` (Agg backend) → `gr.Plot` |
| Validation | `pydantic` v2 |

`requirements.txt` (one per line): `gradio pydantic python-dotenv pydub audioop-lts numpy requests matplotlib pytest google-genai`. The provider is Gemini (`LLM_PROVIDER=gemini` in `.env`); `google-genai` is already installed. `audioop-lts` is required because Python 3.13 removed `audioop`, which pydub imports. Install any missing package into `.venv`.
`.env` (gitignored) and `.env.example` hold `DEEPGRAM_API_KEY=` plus the LLM provider's key (see §5 llm.py).

**LLM provider:** all provider-specific code lives in ONE function, `_call_model(system, user) -> Analysis`, in `llm.py`. If the provider is `"none"` or its key is missing, `_call_model` raises immediately and the rules fallback runs, so the app works end to end without any LLM key. If the provider is `"anthropic"`, load the `claude-api` skill first and use `client.messages.parse(..., output_format=Analysis, output_config={"effort": "low"})` → `response.parsed_output`, checking for a `refusal` stop reason. For any other provider, follow its live docs for pydantic structured output.

---

## 3. Files (keep it to these)

```
app.py               Gradio UI + pure formatting helpers + waveform plot
speakr/
  __init__.py
  config.py          every threshold/model id/path (the tuning knobs)
  transcribe.py      Word, normalize(), Deepgram call + disk cache
  analysis.py        load_audio, speech_regions, align, find_flags, voiced_fraction,
                     build_enriched, compute_metrics
  llm.py             Event/Analysis models, _call_model() (only provider-specific code), analyze(), grounded(), cache, rules fallback
  coaching.py        leading_sound, problem_sound, tongue twister lookup
  pipeline.py        run_pipeline(audio_path, passage) -> dict
  coach.py           Stage 5: make_tools(result), ask_coach() (tool-using chat), answer grounding
  debug.py           CLI: python -m speakr.debug <audio> <passage_id>
data/passages/*.txt  4 passages (§7)
data/samples/        demo recordings, named <passage_id>__<label>.<ext> (already provided by the human)
tests/test_analysis.py, tests/test_llm.py
conftest.py          empty
.gitignore           already exists; don't overwrite
```

---

## 4. Data models

```python
@dataclass
class Word:          # transcribe.py
    text: str        # ORIGINAL token incl. punctuation/hyphens ("s-", "sun,")
    start: float
    end: float

def normalize(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalnum() or c == "'")

@dataclass
class AlignedWord:   # analysis.py
    status: str              # matched | substituted | inserted | skipped
    passage_word: str | None
    word: Word | None

@dataclass
class Flag:          # analysis.py
    kind: str                # repetition | filler | stretched_word | mid_phrase_silence | unexplained_sound
    start: float
    end: float
    word_index: int | None   # None for VAD-region flags
    detail: str

# llm.py (pydantic)
EventType = Literal["sound_repetition","word_repetition","prolongation","block","filler","false_alarm"]
class Event(BaseModel):
    word_index: int | None
    word: str
    start: float
    end: float
    type: EventType
    confidence: float
    evidence: str            # quotes the numbers used
class Analysis(BaseModel):   # the single LLM response
    events: list[Event]
    exercise: Literal["pacing_drill","easy_onset","pausing_practice","repeat_passage"]
    feedback: str            # 2-3 sentences
```

`run_pipeline` returns `{words, aligned, regions, flags, enriched, metrics, events, exercise, feedback, problem_sound, tongue_twister, used_fallback}`.

---

## 5. Algorithms

### config.py
```python
import os
from pathlib import Path
from dotenv import load_dotenv
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
PASSAGES_DIR = ROOT / "data" / "passages"
SAMPLES_DIR = ROOT / "data" / "samples"
CACHE_DIR = ROOT / "cache"; CACHE_DIR.mkdir(exist_ok=True)
SAMPLE_RATE = 16000
DEEPGRAM_MODEL = "nova-3"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none")   # "none" | "anthropic" | "openai" | "gemini" | ...
LLM_MODEL = os.getenv("LLM_MODEL", "")             # currently "gemini-3.8-flash"
LLM_BACKUP_MODEL = os.getenv("LLM_BACKUP_MODEL", "")  # currently "gemini-3.5-flash-lite"; tried if LLM_MODEL errors
LLM_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
SECONDS_PER_SYLLABLE = 0.22
MIN_EXPECTED_DURATION = 0.15
STRETCH_RATIO = 2.0
GAP_THRESHOLD = 0.8
REGION_WORD_OVERLAP = 0.05
SENTENCE_END = ".!?;:"
FILLERS = {"um","uh","er","ah","erm","hmm","uhm","mm"}
VAD_FRAME_MS, VAD_HOP_MS = 30, 10
VAD_THRESHOLD_RATIO = 0.1     # speech if frame RMS > ratio * 95th-percentile RMS
VAD_MIN_SPEECH = 0.10
VAD_MIN_SILENCE = 0.15
```

### transcribe.py (Deepgram)
- Cache file: `cache/asr_<sha256(file bytes + model)>.json`. Return the cached words if it exists.
- `POST https://api.deepgram.com/v1/listen?model=nova-3&filler_words=true&punctuate=true&smart_format=false&language=en`, with headers `Authorization: Token <key>` and `Content-Type: <mimetypes.guess_type or audio/wav>`, body = file bytes, `timeout=60`.
- Parse `results.channels[0].alternatives[0].words[]` → `Word(w.get("punctuated_word") or w["word"], w["start"], w["end"])`.
- **Verified against the real API:** each word has the keys `confidence, end, punctuated_word, start, word`. `mimetypes` guesses `audio/mp4a-latm` for `.m4a`, and Deepgram accepts it (HTTP 200).
- **What Deepgram does with stumbles (from test readings):** whole-word repeats come through ("the the the"); cut-off sounds come through as `be... Be... Beyond` (ellipsis, not hyphen); held sounds show up as long word durations (several times the expected length); stuck silences show up as gaps between words.

### analysis.py
- **load_audio(path)**: `AudioSegment.from_file(path).set_channels(1).set_frame_rate(16000).set_sample_width(2)` → `np.frombuffer(raw, np.int16).astype(np.float32)/32768`. This must handle webm, m4a, mp3 and wav.
- **speech_regions(path)**: compute RMS over 30 ms frames with a 10 ms hop. A frame is speech if `rms > VAD_THRESHOLD_RATIO * np.percentile(rms, 95)`. Turn runs of speech frames into `(start, end)` seconds. Merge regions with gaps under `VAD_MIN_SILENCE`, then drop regions shorter than `VAD_MIN_SPEECH`.
- **align(words, passage)**: compare `normalize`d tokens with `SequenceMatcher(a=transcript, b=passage.split(), autojunk=False).get_opcodes()`.
  - `equal` → matched.
  - `replace` → pair words up as substituted; leftover transcript words become inserted, leftover passage words become skipped.
  - `delete` → inserted.
  - `insert` → skipped.
- **syllable_count(word)**: count vowel groups (`aeiouy`) in `normalize(word)`, minimum 1.
- **expected_duration(word)**: `max(syllables * SECONDS_PER_SYLLABLE, MIN_EXPECTED_DURATION)`.
- **find_flags(words, regions)** → sorted by start:
  1. **repetition (a)**: over the words with non-empty `normalize(text)`, each run of ≥2 identical consecutive tokens gives ONE flag. It spans the first word to the last, uses the first word's index, and has detail `"'the' repeated 3x"`.
     **Fragment runs:** if the run's token is a strict prefix of the next word's normalized token (Deepgram writes "be... Be... Beyond", normalized `be be beyond`), the detail is `"cut-off fragment 'be' x2 before 'beyond'"` instead. Any detail containing "fragment" means a sound repetition.
  2. **repetition (b)**: a single token, not already in a run from (a), gives a flag with detail `"cut-off fragment"` if either its raw text contains `-` and has letters (`s-`, `s-s-sun`), or its raw text ends in `...` and its normalized form is a strict prefix of the next word's (`be... beyond`). Deepgram marks cut-offs with `...`, not `-`, so the `...` case is the one real recordings hit.
  3. **filler**: `normalize(text) in FILLERS`.
  4. **stretched_word**: for words not already flagged above, `dur > STRETCH_RATIO * expected_duration`.
  5. **mid_phrase_silence**: for i ≥ 1, `gap = words[i].start - words[i-1].end`. Flag if `gap > GAP_THRESHOLD` and the previous raw token doesn't end a sentence. A token ends a sentence if it ends in a `SENTENCE_END` character **and does not end in `...`**: Deepgram's `...` marks a cut-off, not a sentence end, so a silence after "be..." is a block. The flag spans the gap and uses `word_index=i`.
  6. **unexplained_sound**: a region that no word overlaps by ≥ `REGION_WORD_OVERLAP`. Use `word_index=None`.
- **voiced_fraction(word, regions)**: overlapped speech time / word duration, clamped to 0–1. Return 1.0 if the duration ≤ 0. *(A long word that is mostly silence is a **block**, not a prolongation.)*
- **build_enriched(words, aligned, flags, passage, regions)** → text:
  ```
  PASSAGE: <passage>

  TRANSCRIPT (one word per line; voiced_frac = share of the word's span with actual voice):
  [i] word='the' start=1.23 end=1.40 dur=0.17 expected=0.22 voiced_frac=0.95 gap_before=0.05 status=matched flags=none
  ...
  SKIPPED PASSAGE WORDS: ...                       (only if any)
  UNEXPLAINED SOUND REGIONS: 3.10-3.40s, ...       (only if any)
  ```
  Map each word to its status via `id(word)`.
- **compute_metrics(words, aligned, regions, flags)**:
  ```python
  speech = sum(e - s for s, e in regions)
  total  = words[-1].end - words[0].start if words else 0
  matched = #status=="matched"; passage_len = #status!="inserted"
  {"speaking_wpm": round(len(words)/total*60) if total else 0,
   "articulation_wpm": round(len(words)/speech*60) if speech else 0,
   "accuracy_pct": round(100*matched/passage_len) if passage_len else 0,
   "long_pauses": #flags kind=="mid_phrase_silence",
   "fillers": #flags kind=="filler",
   "total_seconds": round(total, 1)}
  ```

### llm.py (ONE LLM call)
- `_call_model(system, user) -> Analysis` is the ONLY provider-specific code. Read the key from `os.environ[LLM_KEY_ENV[LLM_PROVIDER]]`. If `LLM_PROVIDER == "none"` or the key is missing, raise `RuntimeError("no LLM configured")`. Import the provider SDK inside the function so modules import without it. Implement only the provider that is set; for any other value, raise `RuntimeError`. Try `LLM_MODEL` first; on any API error (e.g. 503 "high demand"), try `LLM_BACKUP_MODEL` once if set, then re-raise.
- **Gemini (the configured provider):** `from google import genai`; `client = genai.Client(api_key=key)`; `r = client.models.generate_content(model=m, contents=user, config={"system_instruction": system, "response_mime_type": "application/json", "response_schema": Analysis})`; return `r.parsed` (raise if it's None). This call shape was verified against the installed `google-genai` SDK.
- `analyze(enriched, metrics) -> Analysis`. The user message is `enriched + "\n\nMETRICS: " + json.dumps(metrics)`. Call `_call_model(SYSTEM_PROMPT, user)`.
- Drop `false_alarm` events before returning.
- **Grounding check**: `grounded(feedback, metrics)`. Allowed strings come from each numeric metric value v: `str(v)`, `str(int(v))`, `f"{v:.1f}"`. Every `\d+(?:\.\d+)?` in the feedback must be allowed.
  - If the check fails, retry once and append to the user message: "Your previous feedback used numbers not in METRICS. Use only METRICS numbers."
  - If it still fails, keep the events and replace the feedback with "Nice work getting a take down. Read the passage once more at an easy, steady pace."
- **Cache**: `cache/llm_<sha256(provider + model + system + user)>.json` stores `Analysis.model_dump_json()`. Never cache failures or fallback results.
- **Fallback**: on any error (no provider, missing key, API error), run `rules_events(flags, words)` and set `used_fallback=True`, with exercise `repeat_passage` and the fallback feedback. The rules map repetition → word_repetition (sound_repetition if it's a fragment), filler → filler, unexplained_sound → filler, stretched_word → prolongation and mid_phrase_silence → block, with confidence 0.5 and evidence `rule: <kind>`.
- **System prompt** (use it as written):
```
You are a supportive read-aloud practice coach and a careful annotator. You are NOT a clinician: never diagnose or name any condition.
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
Any number you mention MUST appear in METRICS. Do not invent counts.
```

### coaching.py (deterministic)
- `leading_sound(word)`: take `normalize(word)`. Return None if it's empty or starts with a vowel. Return a digraph (`th, sh, ch, wh`) if it starts with one; otherwise return the first letter.
- `problem_sound(events)`: the most common leading sound across events of type block, prolongation, sound_repetition or word_repetition. Break ties alphabetically. Returns `(sound, count)` or `(None, 0)`.
- TWISTERS: `{"s": "She sells seashells by the seashore.", "th": "The thirty-three thankful thinkers thought it through.", "p": "Peter Piper picked a peck of pickled peppers.", "b": "Betty bought a bit of better butter.", "t": "Ten tame tigers took tea together.", "k": "How many cookies could a good cook cook?", "c": "Crisp crackers crackle and crunch.", "w": "Which wristwatch is a Swiss wristwatch?", "r": "Round the rugged rocks the ragged rascal ran.", "f": "Four fine fresh fish fried fast for Fred."}`. Default: "Red leather, yellow leather, red leather, yellow leather."

### debug.py (the human's tuning tool)
`python -m speakr.debug <audio_path> <passage_id> [--no-llm]` prints, in order:
1. the raw words with start/end,
2. the VAD regions,
3. every flag,
4. the full enriched transcript,
5. the metrics,
6. the events and feedback (skipped with `--no-llm`).

---

## 6. UI (app.py)

- Header "🎙️ SpeakR", subtitle "Read-aloud practice companion", small disclaimer.
- Row:
  - **left**: Dropdown of passage ids plus "✏️ Create your own…", and an 8-line Textbox. A preset fills the box; "Create your own" clears it.
  - **right**: `gr.Audio(sources=["microphone","upload"], type="filepath")`.
- **Demo samples** (above the row): a Dropdown "▶️ Try a demo recording" listing the files in `SAMPLES_DIR` (hidden if the folder has no audio). Picking `rainbow__stumbles.wav` sets the passage dropdown to `rainbow`, fills the textbox and loads the file into the Audio component. Because ASR and LLM results are cached, a sample analyzed once before the demo replays instantly and works offline.
- Primary button **Analyze reading**.
- Outputs, top to bottom:
  1. Metrics Markdown in one bold line: `**X WPM** · Y% matched · N long pauses · F fillers · Ts`.
  2. `gr.HighlightedText` with `(word + " ", event.type if event.word_index == i else None)`, `color_map=EVENT_COLORS`, legend shown.
  3. **Waveform** `gr.Plot`: `waveform_figure(audio_path, events)` in app.py. Use `load_audio`, downsample to about 4000 points for speed, and draw a min/max envelope in grey. Shade each event's `start`–`end` with `axvspan` in its `EVENT_COLORS` color (alpha 0.35, min width 0.08 s so short events stay visible). x-axis in seconds, no y ticks, a legend of only the types present, figsize about (10, 2.2), `plt.close(fig)` after building. Use the `Agg` backend.
  4. `gr.Dataframe` with columns word, type, time (`"1.2–1.9s"`), confidence, evidence.
  5. Practice plan Markdown with "What tripped you up: *s*-sounds (3 moments)", "Try — easy onset: <feedback>", "Tongue twister: …", and "(rules-only fallback)" if `used_fallback`.
- If there are no events, the practice plan opens with "✨ Clean read, no stumbles flagged." instead of an empty table.
- `EVENT_COLORS = {"sound_repetition":"#e07b39","word_repetition":"#d94f4f","prolongation":"#7b5ce0","block":"#3980e0","filler":"#39b0a8"}`.
- The handler is a **generator**. It first yields "⏳ Analyzing…" with empty outputs, then the results. If audio or passage is missing, it yields a ⚠️ message. It catches all exceptions and shows a friendly ⚠️ with the exception type. It never crashes.
- `demo.launch(theme=gr.themes.Soft(primary_hue="indigo"))`.

---

## 7. Passages (`data/passages/<id>.txt`)

- `rainbow`: When the sunlight strikes raindrops in the air, they act as a prism and form a rainbow. The rainbow is a division of white light into many beautiful colors. These take the shape of a long round arch, with its path high above, and its two ends apparently beyond the horizon.
- `north_wind`: The North Wind and the Sun were disputing which was the stronger, when a traveler came along wrapped in a warm cloak. They agreed that the one who first succeeded in making the traveler take his cloak off should be considered stronger than the other.
- `sea_shore`: Simon strolled slowly across the sunny seashore, searching for smooth stones and silver shells. The soft sea spray settled on his sleeves as the surf slid across the sand. He sensed that this serene, silent spot was the sweetest secret of the whole summer season.
- `pebble_path`: Patient Paula packed a picnic and set off up the pebbled path past the poplar trees. She paused to pick a pair of plump purple plums and popped them proudly into her pack. The peaceful path spilled out upon a plateau painted with poppies and a pale pink sky.

---

## 8. Build stages (≈60 min core + ≈20 min Stage 5)

Keep tests few and fast: they exist to catch regressions while the human tunes, not for coverage. Write them as small parametrized cases.

**Stage 1 — analysis core (≈18 min).** Write `config.py`, `transcribe.py` (`Word` and `normalize` only for now), `analysis.py`, `coaching.py`, the missing passages (`rainbow` and `north_wind` already exist in `data/passages/`; don't overwrite them, only add `sea_shore` and `pebble_path`) and `tests/test_analysis.py`. `data/samples/` already holds the human's recordings: `rainbow__clean.m4a`, `rainbow__stumbles.m4a`, `north_wind__clean.m4a`, `north_wind__stutter.m4a`. The tests to write (one test each):
- align: one skipped, one inserted and one substituted word.
- flags: "the the cat" gives one repetition and "the" is not also stretched; "s- sun" gives a fragment; "be... Be... Beyond" gives ONE flag whose detail contains "fragment", and a 1.0 s gap after "be..." still gives mid_phrase_silence; "um" gives a filler; a 1.5 s "cat" gives stretched_word; a 1.0 s gap after "cat," gives mid_phrase_silence while the same gap after "cat." doesn't.
- voiced_fraction: full coverage gives 1.0, half gives 0.5.
- compute_metrics on a hand-made case.

✅ `.venv/bin/python -m pytest -q` passes.

**Stage 2 — Deepgram + debug CLI (≈10 min).** Finish `transcribe.py` and `debug.py` (with `--no-llm`). Run `.venv/bin/python -m speakr.debug data/samples/rainbow__stumbles.m4a rainbow --no-llm`, then the same for `rainbow__clean.m4a`. The take with stumbles should produce noticeably more flags than the clean take.
✅ Words, regions, flags and metrics print, and a second run uses the ASR cache.

**Stage 3 — LLM + pipeline (≈12 min).** Write `llm.py` and `pipeline.py`, plus `tests/test_llm.py` with `_call_model` monkeypatched (no SDK, no network). Test grounded() pass/fail, false_alarm filtering, and the rules fallback when `_call_model` raises. If `LLM_PROVIDER` is set in `.env`, implement that provider in `_call_model` and run the debug CLI without `--no-llm`; otherwise confirm the fallback path prints events.
✅ The tests pass, and the debug CLI prints events plus feedback (LLM or fallback).

**Stage 4 — UI + demo polish (≈20 min).** Write `app.py` as described in §6, including the waveform and the demo-samples dropdown. Run `.venv/bin/python app.py`, analyze a clip, and check the waveform shading lines up with the highlighted words.
✅ It works end to end, a re-analysis of the same file is instant (cached), and a missing LLM key still gives a full result with "(rules-only fallback)".

**Stage 5 — "Ask your coach" chat (≈20 min). Only start this if Stage 4's checkpoint passed.** If you're past about 65 minutes total, stop after Stage 4 and say so; the human decides whether to continue.
Write `speakr/coach.py` and the chat panel in `app.py`:
- **Tools** are plain functions built by `make_tools(result)` as closures over the last `run_pipeline` result. Each returns a JSON string and appends it to a `seen` list:
  - `get_metrics()` → the metrics dict.
  - `get_events()` → a list of `{index, word, type, start, end, confidence, evidence}`.
  - `get_word_context(word_index: int)` → that word's line from the enriched transcript, plus the 3 words before and after it, plus any events on it. Out-of-range input returns `{"error": "no such word"}`.
  - `get_drill(exercise: str)` → a short fixed description of `pacing_drill`, `easy_onset`, `pausing_practice` or `repeat_passage` (write 1–2 sentences each), plus the tongue twister for the problem sound.
  Give every tool a one-line docstring and type hints; Gemini reads both.
- **`ask_coach(question, history, result) -> str`**: one Gemini call with automatic function calling, using the verified shape:
  `client.models.generate_content(model=m, contents=<history + question as types.Content list>, config=types.GenerateContentConfig(system_instruction=COACH_PROMPT, tools=[...the 4 functions], automatic_function_calling=types.AutomaticFunctionCallingConfig(maximum_remote_calls=4)))` → `r.text`. Use the same `LLM_MODEL` then `LLM_BACKUP_MODEL` order as `_call_model`. An SDK warning recommending `Chat.send_message` is harmless; ignore it. Map Gradio history roles `user`/`assistant` to Gemini `user`/`model`.
- **COACH_PROMPT**: "You are a warm read-aloud practice coach answering questions about ONE recording. Always call tools to look up facts before answering; never guess. Only mention numbers that appear in tool results. Never diagnose or name any condition. Keep answers to 2–4 sentences. If asked something unrelated to this reading or to speaking practice, gently steer back."
- **Grounding**: allowed numbers are every `\d+(?:\.\d+)?` found in the `seen` tool outputs plus the metric values (same rule as `grounded()`). If the answer uses a number outside that set, retry once with "Use only numbers from tool results." If it still fails, return "I can only quote numbers I measured; check the evidence table above for the details."
- **No LLM / API error**: return "The coach needs an LLM connection right now. Your full analysis is above." Never raise.
- **UI**: below the practice plan, add an "💬 Ask your coach" section: a `gr.Chatbot(height=300)` (Gradio 6.32 is installed: Chatbot has no `type` parameter and uses the messages format, a list of `{"role", "content"}` dicts, by default), a Textbox and three example buttons that send their own text: "Why was my worst moment flagged?", "What should I practice first?", "How was my pace?". Store the last pipeline result in a `gr.State`; before any analysis, the coach replies "Analyze a reading first, then ask me about it." A new analysis clears the chat.
- **Tests** (add to `tests/test_llm.py`, no network): `get_word_context` out of range returns the error; a grounded answer passes and an answer with an invented number fails.

✅ Tests pass. In the app, analyze `rainbow__stumbles.m4a` and ask all three example questions; each answer cites real numbers from the evidence table.

Then stop and summarize what's built, what's untested, the commands to run, and the exact steps to switch on an LLM provider.

---

## 9. Pitfalls

- Keep the raw token text in `Word.text` and normalize only for comparisons.
- Cache the ASR output, because timing jitter would otherwise break the LLM cache. Never cache failed LLM calls.
- Decode audio with pydub/ffmpeg, because browser recordings are webm or m4a.
- Highlight by `word_index`, not by time matching.
- Keep `app.py` free of analysis logic, and make every module import without network access.
- If Deepgram's response or the provider SDK differs from this spec, follow the live docs (and the claude-api skill for Anthropic), and note the difference.
- No provider SDK may be imported at module top level; the app must start with only `DEEPGRAM_API_KEY` set.

---

## 10. After the hour (NOT part of the build; the human picks these during tuning)

**Tuning knobs**, all in `config.py`. Use `speakr/debug.py` to see their effect.

| Symptom | Knob |
|---|---|
| Too many prolongations | Raise `STRETCH_RATIO` (2.0 → 2.5) or `SECONDS_PER_SYLLABLE` |
| Natural pauses counted as blocks | Raise `GAP_THRESHOLD` (0.8 → 1.0) |
| Blocks missed / everything looks "voiced" | Raise `VAD_THRESHOLD_RATIO` (0.1 → 0.15–0.2) |
| Quiet speech treated as silence | Lower `VAD_THRESHOLD_RATIO` (→ 0.05) |
| Stutters missing from the transcript | Check the raw Deepgram words in debug output; this is an ASR limitation |
| Slow LLM call | Use the provider's fastest/lowest-effort setting; cached clips are instant |

**Switching on an LLM provider later (~5 min):** set `LLM_PROVIDER`, `LLM_MODEL` and that provider's key in `.env`, `pip install` its SDK into `.venv`, implement that branch of `_call_model`, then re-run the debug CLI on a sample.

**Demo prep (do this before judging):**
1. Record 2–3 takes into `data/samples/`: a clean read, and a take with deliberate stumbles (a repeated word, a held "Sssimon", an "um", a long mid-sentence pause).
2. Analyze each one in the app once so it's cached; the live demo then replays instantly, even offline.
3. Pitch in this order: the problem → a live recording → highlighted transcript and waveform → the evidence table ("every number is measured, the AI can't invent one") → the tongue twister.

**Optional extras, in order of value:**
1. Adaptive practice loop: the LLM writes a new passage dense in the user's problem sound, checked by code before use.
2. Session history (`cache/history.jsonl`) and a "your progress" chart across takes.
3. Text-to-speech of the coaching.

---

## 11. Definition of done

- `.venv/bin/python -m pytest -q` passes offline.
- `.venv/bin/python -m speakr.debug <file> <passage>` prints the full trace.
- `.venv/bin/python app.py`: record or pick a demo sample, Analyze, and see metrics, the highlighted transcript, the shaded waveform, the evidence table and a practice plan.
- The app works with only `DEEPGRAM_API_KEY` set (rules fallback) and uses the LLM once a provider is configured.
- If Stage 5 ran: the coach answers questions about the current reading using tools, and quotes only measured numbers.
- The disclaimer is visible, and no output diagnoses.
- Nothing has been staged or committed.
