"""
vocoder/inference.py
Mel spectrogram → waveform using WaveRNN.
"""
import sys
import numpy as np
import torch
import soundfile as sf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    VOCODER_SAVE, SAMPLE_RATE,
    N_MELS, MAX_ABS_VALUE, PREEMPHASIS, PREEMPHASIZE, SYMMETRIC_MELS
)
from vocoder.model import WaveRNN

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
_vocoder = None


def get_vocoder() -> WaveRNN:
    global _vocoder
    if _vocoder is None:
        print("[Vocoder] Initializing WaveRNN... (HiFi-GAN mismatch detected)")
        _vocoder = WaveRNN().to(DEVICE)
        if VOCODER_SAVE.exists():
            _vocoder.load(VOCODER_SAVE)
            print(f"[Vocoder] Loaded weights from {VOCODER_SAVE}")
        else:
            print("[Vocoder] WARNING: no saved weights — using random init.")
        _vocoder.eval()
    return _vocoder


def _de_emphasis(wav: np.ndarray, coeff: float = PREEMPHASIS) -> np.ndarray:
    """Inverse of pre-emphasis filter."""
    result = np.zeros_like(wav)
    result[0] = wav[0]
    for i in range(1, len(wav)):
        result[i] = wav[i] + coeff * result[i - 1]
    return result


def mel_to_audio(mel: np.ndarray) -> np.ndarray:
    """
    mel: (n_mels, T)  — normalized mel from the synthesizer
    returns: 1-D float32 waveform at SAMPLE_RATE
    """
    voc = get_vocoder()

    mel_t = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)  # (1, n_mels, T)

    wav = voc.generate(mel_t)

    # Apply de-emphasis if the synthesizer applied pre-emphasis
    if PREEMPHASIZE:
        wav = _de_emphasis(wav)

    wav = wav / (np.abs(wav).max() + 1e-8)
    return wav.astype(np.float32)


def save_audio(wav: np.ndarray, path: str):
    sf.write(path, wav, SAMPLE_RATE)
    print(f"[✓] Saved audio → {path}")
