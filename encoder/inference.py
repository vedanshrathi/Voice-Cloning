"""
encoder/inference.py
Loads a trained speaker encoder and embeds any audio file.

The encoder uses its own mel spectrogram settings (40 channels, 25ms/10ms)
which differ from the synthesizer/vocoder settings (80 channels).
"""
import sys
import numpy as np
import torch
import librosa
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ENCODER_SAVE, SAMPLE_RATE,
    ENC_MEL_N_CHANNELS, ENC_MEL_WINDOW_MS, ENC_MEL_STEP_MS,
    VAD_WINDOW_MS, VAD_AGGRESSIVENESS
)
from encoder.model import SpeakerEncoder

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_encoder = None


# ─── Encoder-specific audio processing ────────────────────────────────────────
# These match CorentinJ's encoder/params_data.py exactly

def _encoder_mel(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Compute encoder-specific mel spectrogram.
    40 mel channels, 25ms window, 10ms hop (matching pretrained encoder).
    Returns: (n_mels, T) = (40, T)
    """
    hop_length = int(sr * ENC_MEL_STEP_MS / 1000)      # 160
    win_length = int(sr * ENC_MEL_WINDOW_MS / 1000)     # 400
    n_fft = int(2 ** np.ceil(np.log2(win_length)))      # 512

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=ENC_MEL_N_CHANNELS,
    )
    # Log-mel in dB scale, matching the original encoder preprocessing
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=None)
    # Normalize to roughly [0, 1] range
    log_mel = (log_mel + 40) / 40
    log_mel = np.clip(log_mel, 0, None)
    return log_mel.astype(np.float32)   # (40, T)


def _denoise_audio(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply noise reduction to remove background hum and static."""
    import noisereduce as nr
    # A prop_decrease of 0.2 is extremely gentle to ensure the speaker identity is not degraded.
    # Too high values cause complete distortion of the embedding.
    return nr.reduce_noise(y=audio, sr=sr, prop_decrease=0.2)


def _trim_silence_vad(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Remove silence using librosa as fallback to avoid webrtcvad C++ dependencies on Windows."""
    try:
        import webrtcvad
        vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        frame_samples = int(sr * VAD_WINDOW_MS / 1000)
        pcm = (audio * 32767).astype(np.int16).tobytes()

        voiced_frames = []
        for i in range(0, len(audio) - frame_samples, frame_samples):
            frame_bytes = pcm[i * 2: (i + frame_samples) * 2]
            if len(frame_bytes) < frame_samples * 2:
                break
            if vad.is_speech(frame_bytes, sr):
                voiced_frames.append(audio[i: i + frame_samples])

        return np.concatenate(voiced_frames) if voiced_frames else audio
    except ImportError:
        import librosa
        yt, _ = librosa.effects.trim(audio, top_db=30)
        return yt


def _normalize_audio(audio: np.ndarray, target_dbfs: float = -20.0) -> np.ndarray:
    """RMS normalize audio to a stable volume."""
    rms = np.sqrt(np.mean(audio**2))
    if rms == 0:
        return audio
        
    target_rms = 10 ** (target_dbfs / 20)
    scaled_audio = audio * (target_rms / rms)
    
    # Prevent hard clipping if it exceeds [-1, 1] after RMS scaling
    peak = np.abs(scaled_audio).max()
    if peak > 1.0:
        scaled_audio = scaled_audio / peak
        
    return scaled_audio


def _load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any audio file and resample to target rate."""
    import soundfile as sf

    suffix = path.suffix.lower()
    if suffix == ".mp3":
        import imageio_ffmpeg
        import subprocess
        import tempfile
        import os
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_wav = tmp.name
            
        subprocess.run([
            ffmpeg_exe, "-y", "-i", str(path),
            "-ac", "1", "-ar", str(sr), tmp_wav
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        audio, _ = sf.read(tmp_wav)
        audio = audio.astype(np.float32)
        os.remove(tmp_wav)
    else:
        audio, orig_sr = sf.read(str(path))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if orig_sr != sr:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
        audio = audio.astype(np.float32)

    return audio


# ─── Public API ───────────────────────────────────────────────────────────────

def get_encoder() -> SpeakerEncoder:
    global _encoder
    if _encoder is None:
        _encoder = SpeakerEncoder().to(DEVICE)
        if ENCODER_SAVE.exists():
            checkpoint = torch.load(ENCODER_SAVE, map_location=DEVICE)
            # The pretrained file is a raw state_dict (not wrapped in a checkpoint dict)
            if isinstance(checkpoint, dict) and "model_state" in checkpoint:
                _encoder.load_state_dict(checkpoint["model_state"])
            else:
                _encoder.load_state_dict(checkpoint)
            print(f"[Encoder] Loaded weights from {ENCODER_SAVE}")
        else:
            print("[Encoder] WARNING: no saved weights found — using random init.")
        _encoder.eval()
    return _encoder


def embed_audio_file(audio_path: str) -> np.ndarray:
    """
    Given any audio file path (MP3, WAV, FLAC …), return a 256-d speaker embedding.
    """
    path = Path(audio_path)
    audio = _load_audio(path)
    audio = _denoise_audio(audio)
    audio = _trim_silence_vad(audio)
    audio = _normalize_audio(audio)

    # Encoder uses its own 40-channel mel spectrogram
    mel = _encoder_mel(audio)          # (40, T)

    enc = get_encoder()
    emb = enc.embed_utterance(mel)     # (256,)
    return emb
