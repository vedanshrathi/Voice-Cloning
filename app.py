"""
app.py
Gradio web interface for the voice cloning system.
Run: python app.py
"""
import gradio as gr
import tempfile, os, socket

# Prevent Transformers from loading the broken TensorFlow DLL
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

from pathlib import Path
from clone import clone_voice


def _find_free_port(start: int = 7860, end: int = 7900) -> int:
    """Return the first TCP port in [start, end] that is not in use."""
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError(f"No free port found in range {start}–{end}.")


def run_clone(ref_audio_path, text_input,
              temperature, top_p, top_k, repetition_penalty,
              enable_enhance, noise_strength, jitter_semitones,
              comp_threshold_db, comp_ratio, target_loudness):
    if not ref_audio_path:
        return None, "❌ Please upload a reference audio file."
    if not text_input or not text_input.strip():
        return None, "❌ Please enter text to synthesize."

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_path = tmp.name

        final_path, _ = clone_voice(
            ref_audio_path,
            text_input.strip(),
            out_path,
            temperature          = float(temperature),
            top_p                = float(top_p),
            top_k                = int(top_k),
            repetition_penalty   = float(repetition_penalty),
            enhance              = bool(enable_enhance),
            noise_strength       = float(noise_strength),
            jitter_semitones     = float(jitter_semitones),
            comp_threshold_db    = float(comp_threshold_db),
            comp_ratio           = float(comp_ratio),
            target_loudness      = float(target_loudness),
        )

        # Resolve output path (enhanced file may have different name)
        p = Path(out_path)
        enhanced = p.parent / (p.stem + "_enhanced.wav")
        final = str(enhanced) if enhanced.exists() else final_path

        label = "✅ Voice cloned & enhanced!" if enhanced.exists() else "✅ Voice cloning complete!"
        return final, label
    except Exception as e:
        import traceback
        return None, f"❌ Error: {e}"



EXAMPLES = [
    ["", "The quick brown fox jumps over the lazy dog."],
    ["", "Hello! My name is synthesized and I am speaking in your voice."],
    ["", "Voice cloning technology is both powerful and fascinating."],
]

with gr.Blocks(title="Voice Cloning System (XTTS-v2)") as demo:
    gr.Markdown("""
    # 🎙️ Voice Cloning System (Powered by XTTS-v2)
    Upload a reference MP3 (5–10 seconds of clear speech), enter any English text, and hear perfectly smooth, studio-quality speech in that voice.

    > **Note:** The first run will automatically download the ~2GB XTTS-v2 model. Subsequent runs will be much faster.
    """)

    with gr.Row():
        with gr.Column():
            ref_audio = gr.Audio(
                label="🎤 Reference Audio (MP3/WAV)",
                type="filepath",
                sources=["upload", "microphone"],
            )
            text_input = gr.Textbox(
                label="📝 Text to Synthesize",
                placeholder="Enter the text you want spoken in the reference voice…",
                lines=4,
            )
            clone_btn = gr.Button(" Clone & Enhance Voice", variant="primary", size="lg")

        with gr.Column():
            output_audio = gr.Audio(label="🔊 Cloned Output", type="filepath")
            status_msg   = gr.Textbox(label="Status", interactive=False)

            with gr.Accordion("🎛️ Advanced Voice Quality (TTS Sampling)", open=False):
                temperature         = gr.Slider(0.1, 1.5, value=0.65, step=0.05,
                                               label="Temperature (lower = cleaner, higher = expressive)")
                top_p               = gr.Slider(0.1, 1.0, value=0.90, step=0.05, label="Top-P")
                top_k               = gr.Slider(10, 100, value=50,   step=1,    label="Top-K")
                repetition_penalty  = gr.Slider(1.0, 20.0, value=5.0, step=0.5, label="Repetition Penalty")

            with gr.Accordion("✨ Audio Enhancement Settings", open=False):
                gr.Markdown("""
                **Post-processing enhancement** — applied automatically after TTS synthesis to
                remove artifacts, boost clarity, add naturalness, and studio-level polish.
                """)
                enable_enhance = gr.Checkbox(
                    label="Enable Enhancement Pipeline", value=True,
                    info="Uncheck to skip all enhancement (faster, raw TTS output)."
                )
                with gr.Row():
                    noise_strength = gr.Slider(
                        0.0, 1.0, value=0.08, step=0.01,
                        label="Noise Reduction Strength",
                        info="0 = off, 1.0 = aggressive. Low values preserve voice quality."
                    )
                    jitter_semitones = gr.Slider(
                        0.0, 1.0, value=0.15, step=0.05,
                        label="Naturalness Tremor",
                        info="Adds subtle amplitude micro-variations for human-like speech."
                    )
                with gr.Row():
                    comp_threshold_db = gr.Slider(
                        -40.0, -10.0, value=-20.0, step=1.0,
                        label="Compressor Threshold (dBFS)",
                        info="Level above which compression engages."
                    )
                    comp_ratio = gr.Slider(
                        1.0, 10.0, value=3.0, step=0.5,
                        label="Compressor Ratio",
                        info="Higher = more aggressive dynamic control."
                    )
                target_loudness = gr.Slider(
                    -30.0, -6.0, value=-12.0, step=1.0,
                    label="Output Loudness Target (dBFS RMS)",
                    info="-14 is loud/podcast-style. -12 is very loud & punchy."
                )

    clone_btn.click(
        fn=run_clone,
        inputs=[
            ref_audio, text_input,
            temperature, top_p, top_k, repetition_penalty,
            enable_enhance, noise_strength, jitter_semitones,
            comp_threshold_db, comp_ratio, target_loudness,
        ],
        outputs=[output_audio, status_msg],
    )

    gr.Markdown("""
    ---
    ### 💡 Tips for best quality
    - Reference audio should be **5–30 seconds** of clear, continuous speech
    - Avoid music, background noise, or multiple speakers in the reference
    - The model works best with **English** text (trained on LibriSpeech)
    - Longer text inputs may take more time to generate
    - Enhancement adds ~5–15 seconds of post-processing but dramatically improves quality
    """)


if __name__ == "__main__":
    port = _find_free_port(start=7860, end=7900)
    print(f"Starting Gradio on port {port} ...")
    demo.launch(share=True, server_port=port, theme="soft")
