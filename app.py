"""SpeakR — read-aloud practice companion (Gradio UI)."""
import matplotlib

matplotlib.use("Agg")
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from speakr import config
from speakr.analysis import load_audio
from speakr.coach import ask_coach
from speakr.pipeline import run_pipeline

EVENT_COLORS = {"sound_repetition": "#e07b39", "word_repetition": "#d94f4f", "prolongation": "#7b5ce0",
                "block": "#3980e0", "filler": "#39b0a8"}
CUSTOM = "✏️ Create your own…"
AUDIO_EXTS = {".m4a", ".wav", ".mp3", ".webm", ".ogg", ".flac", ".aiff"}
EXERCISE_NAMES = {"pacing_drill": "pacing drill", "easy_onset": "easy onset",
                  "pausing_practice": "pausing practice", "repeat_passage": "repeat the passage"}

# Larger text so the transcript, table and chat stay readable in a screen recording.
VIDEO_CSS = """
.gradio-container { font-size: 17px; }
.gradio-container .textspan, .gradio-container table, .gradio-container .message { font-size: 17px !important; }
"""

PASSAGES = {p.stem: p.read_text().strip() for p in sorted(config.PASSAGES_DIR.glob("*.txt"))}
SAMPLES = sorted(p.name for p in config.SAMPLES_DIR.glob("*") if p.suffix.lower() in AUDIO_EXTS)


# ---------- pure formatting helpers ----------

def format_metrics(m: dict, n_events: int) -> str:
    headline = "✨ 0 stumbles" if n_events == 0 else f"{n_events} stumble{'s' if n_events != 1 else ''}"
    return (f"## {headline} · {m['speaking_wpm']} WPM · {m['accuracy_pct']}% matched\n"
            f"{m['long_pauses']} long pauses · {m['fillers']} fillers · {m['total_seconds']}s")


def highlighted(result: dict) -> list[tuple[str, str | None]]:
    by_index = {e.word_index: e.type for e in result["events"] if e.word_index is not None}
    return [(w.text + " ", by_index.get(i)) for i, w in enumerate(result["words"])]


def events_table(events) -> list[list]:
    return [[e.word, e.type.replace("_", " "), f"{e.start:.1f}–{e.end:.1f}s", round(e.confidence, 2), e.evidence]
            for e in events]


def practice_plan(result: dict) -> str:
    lines = []
    if not result["events"]:
        lines.append("✨ **Clean read, no stumbles flagged.**")
    sound, count = result["problem_sound"]
    if sound:
        lines.append(f"**What tripped you up:** *{sound}*-sounds ({count} moment{'s' if count != 1 else ''})")
    lines.append(f"**Try — {EXERCISE_NAMES[result['exercise']]}:** {result['feedback']}")
    lines.append(f"**Tongue twister:** {result['tongue_twister']}")
    if result["used_fallback"]:
        lines.append("*(rules-only fallback)*")
    return "\n\n".join(lines)


def waveform_figure(audio_path, events):
    samples = load_audio(audio_path)
    duration = len(samples) / config.SAMPLE_RATE
    bins = 2000
    usable = len(samples) // bins * bins
    chunks = samples[:usable].reshape(bins, -1) if usable else samples.reshape(1, -1)
    t = np.linspace(0, duration, len(chunks))

    fig, ax = plt.subplots(figsize=(10, 2.2))
    ax.fill_between(t, chunks.min(axis=1), chunks.max(axis=1), color="#9aa0a6", linewidth=0)
    present = []
    for e in events:
        color = EVENT_COLORS.get(e.type)
        if not color:
            continue
        end = max(e.end, e.start + 0.08)
        ax.axvspan(e.start, end, color=color, alpha=0.35, linewidth=0)
        if e.type not in present:
            present.append(e.type)
    ax.set_xlim(0, duration)
    ax.set_yticks([])
    ax.set_xlabel("seconds")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    if present:
        ax.legend(handles=[Patch(color=EVENT_COLORS[k], alpha=0.5, label=k.replace("_", " ")) for k in present],
                  loc="upper right", fontsize=8, ncol=len(present), frameon=False)
    fig.tight_layout()
    plt.close(fig)
    return fig


# ---------- handlers ----------

EMPTY = ("", [], None, [], "")


def analyze(audio_path, passage):
    if not audio_path:
        yield ("⚠️ Record or upload a reading first.",) + EMPTY[1:] + (None,)
        return
    if not (passage or "").strip():
        yield ("⚠️ Pick a passage or type your own text first.",) + EMPTY[1:] + (None,)
        return
    yield ("⏳ Analyzing…",) + EMPTY[1:] + (None,)
    try:
        result = run_pipeline(audio_path, passage.strip())
        yield (format_metrics(result["metrics"], len(result["events"])), highlighted(result), waveform_figure(audio_path, result["events"]),
               events_table(result["events"]), practice_plan(result), result)
    except Exception as e:
        yield (f"⚠️ Something went wrong ({type(e).__name__}). Try again or pick another recording.",) + EMPTY[1:] + (None,)


COACH_EXAMPLES = ["Why was my worst moment flagged?", "What should I practice first?", "How was my pace?"]


def chat(question, history, result):
    question = (question or "").strip()
    if not question:
        return "", history
    history = list(history or [])
    answer = ask_coach(question, history, result)
    return "", history + [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


def pick_passage(choice):
    return "" if choice == CUSTOM else PASSAGES.get(choice, "")


def pick_sample(name):
    if not name:
        return gr.update(), gr.update(), gr.update()
    passage_id = name.split("__")[0]
    path = str(config.SAMPLES_DIR / name)
    if passage_id in PASSAGES:
        return passage_id, PASSAGES[passage_id], path
    return gr.update(), gr.update(), path


# ---------- layout ----------

with gr.Blocks(title="SpeakR") as demo:
    gr.Markdown("# 🎙️ SpeakR\n### Read-aloud practice companion\n"
                "**🎤 Deepgram transcribes → 📏 code measures every word → 🧠 Claude Opus 5.5 interprets & coaches**\n\n"
                "<small>A practice tool, not a diagnostic. It points out moments to practice; it does not assess "
                "or diagnose anything.</small>")
    sample = gr.Dropdown(choices=SAMPLES, value=None, label="▶️ Try a demo recording", visible=bool(SAMPLES))
    with gr.Row():
        with gr.Column():
            first = next(iter(PASSAGES), None)
            passage_choice = gr.Dropdown(choices=list(PASSAGES) + [CUSTOM], value=first, label="Passage")
            passage_text = gr.Textbox(value=PASSAGES.get(first, ""), lines=8, label="Text to read aloud")
        with gr.Column():
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Your reading")
    run = gr.Button("Analyze reading", variant="primary")

    metrics_md = gr.Markdown()
    transcript = gr.HighlightedText(label="Your reading", color_map=EVENT_COLORS, show_legend=True)
    waveform = gr.Plot(label="Waveform")
    table = gr.Dataframe(headers=["word", "type", "time", "confidence", "evidence"], interactive=False, wrap=True,
                         label="Evidence")
    plan = gr.Markdown()
    last_result = gr.State(None)

    gr.Markdown("### 💬 Ask your coach <small>· powered by Claude Opus 5.5, using tools over your measurements</small>")
    chatbot = gr.Chatbot(height=300, label="Coach")
    with gr.Row():
        question = gr.Textbox(placeholder="Ask about this reading…", show_label=False, scale=4)
        send = gr.Button("Send", scale=1)
    with gr.Row():
        example_buttons = [gr.Button(q, size="sm") for q in COACH_EXAMPLES]

    passage_choice.change(pick_passage, passage_choice, passage_text)
    results = [metrics_md, transcript, waveform, table, plan, last_result]
    sample.input(pick_sample, sample, [passage_choice, passage_text, audio]).then(
        lambda: [], None, chatbot).then(analyze, [audio, passage_text], results)
    run.click(lambda: [], None, chatbot)
    run.click(analyze, [audio, passage_text], results)
    question.submit(chat, [question, chatbot, last_result], [question, chatbot])
    send.click(chat, [question, chatbot, last_result], [question, chatbot])
    for b, q in zip(example_buttons, COACH_EXAMPLES):
        b.click(lambda h, r, q=q: chat(q, h, r), [chatbot, last_result], [question, chatbot])


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo"), css=VIDEO_CSS)
