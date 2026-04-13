"""
clone.py
End-to-end pipeline: MP3 reference audio + text → cloned voice WAV.

Usage:
    python clone.py \
        --ref_audio path/to/voice.mp3 \
        --text "Hello, this is a cloned voice." \
        --output output/result.wav
"""
import argparse
import time
from pathlib import Path

import os
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent / "output"

# Automatically accept Coqui TTS terms of service
os.environ["COQUI_TOS_AGREED"] = "1"

_tts_model = None

def get_tts():
    global _tts_model
    if _tts_model is None:
        import torch
        from TTS.api import TTS
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("[XTTS-v2] Loading State-of-the-Art XTTS-v2 model...")
        _tts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _tts_model

def clone_voice(ref_audio: str, text: str, output_path: str):
    print("\n── XTTS-v2 Voice Cloning Pipeline ──────────────────────")
    t0 = time.time()
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = output_path or str(OUTPUT_DIR / "cloned_output.wav")

    # We apply gentle denoising via our custom preprocessor.
    try:
        from encoder.inference import _denoise_audio, _load_audio
        import soundfile as sf
        print("[1/2] Denoising reference audio...")
        y = _load_audio(Path(ref_audio))
        y_clean = _denoise_audio(y)
        clean_path = str(OUTPUT_DIR / "temp_clean_ref.wav")
        sf.write(clean_path, y_clean, 16000)
        ref_audio = clean_path
    except Exception as e:
        print(f"[Warning] Denoising failed, using raw audio: {e}")

    print(f"[2/2] Generating XTTS studio-quality speech...")
    tts = get_tts()
    tts.tts_to_file(text=text, speaker_wav=ref_audio, language="en", file_path=out)
    
    print(f"\n✅ XTTS-v2 Output saved → {out}")
    print(f"   Total time: {time.time() - t0:.1f}s")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clone a voice from MP3 → WAV")
    parser.add_argument("--ref_audio", required=True, help="Reference MP3 (or WAV/FLAC)")
    parser.add_argument("--text",      required=True, help="Text to synthesize")
    parser.add_argument("--output",    default=None,  help="Output WAV path")
    args = parser.parse_args()

    clone_voice(args.ref_audio, args.text, args.output)
