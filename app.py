"""
app.py
Gradio web interface for the voice cloning system.
Run: python app.py
"""
import gradio as gr
import tempfile, os
from pathlib import Path
from clone import clone_voice


def run_clone(ref_audio_path, text_input):
    if not ref_audio_path:
        return None, "❌ Please upload a reference audio file."
    if not text_input or not text_input.strip():
        return None, "❌ Please enter text to synthesize."

    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_path = tmp.name

        clone_voice(ref_audio_path, text_input.strip(), out_path)
        return out_path, "✅ Voice cloning complete!"
    except Exception as e:
        return None, f"❌ Error: {e}"


EXAMPLES = [
    ["", "The quick brown fox jumps over the lazy dog."],
    ["", "Hello! My name is synthesized and I am speaking in your voice."],
    ["", "Voice cloning technology is both powerful and fascinating."],
]

with gr.Blocks(title="🎙️ Voice Cloning System (XTTS-v2)", theme=gr.themes.Soft()) as demo:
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
            clone_btn = gr.Button(" Clone Voice", variant="primary", size="lg")

        with gr.Column():
            output_audio = gr.Audio(label="🔊 Cloned Output", type="filepath")
            status_msg   = gr.Textbox(label="Status", interactive=False)

    clone_btn.click(
        fn=run_clone,
        inputs=[ref_audio, text_input],
        outputs=[output_audio, status_msg],
    )

    gr.Markdown("""
    ---
    ### 💡 Tips for best quality
    - Reference audio should be **5–30 seconds** of clear, continuous speech
    - Avoid music, background noise, or multiple speakers in the reference
    - The model works best with **English** text (trained on LibriSpeech)
    - Longer text inputs may take more time to generate
    """)


if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)
