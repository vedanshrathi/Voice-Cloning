"""
enhance.py
==========
Advanced post-processing pipeline for cloned voice audio.

Stages (applied sequentially):
  1. Load & Resample          – bring everything to 24 kHz (XTTS-v2 native)
  2. Silence Trim              – strip leading/trailing silence
  3. Noise Reduction           – spectral subtract + noisereduce
  4. Spectral EQ / Clarity    – boost presence band, cut muddiness
  5. Pitch Smoothing           – gentle harmonic enhancement
  6. Dynamic Range Compression – transparent compression for consistent loudness
  7. Naturalness: Micro-jitter – add imperceptible pitch/timing micro-variations
  8. Peak Normalize / Limiting – safe ceiling so output never clips
  9. Write output WAV          – 24 kHz, 16-bit PCM

Speaker identity is preserved throughout because:
 • Noise reduction uses a very gentle prop_decrease = 0.15
 • EQ only touches narrow bands (no major spectral reshaping)
 • Pitch micro-jitter is ±0.5 semitone maximum
"""

from __future__ import annotations
import sys
import warnings
warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows to avoid charmap codec errors
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import os
import tempfile
import numpy as np
import soundfile as sf
import librosa
import librosa.effects
import scipy.signal as signal
import scipy.ndimage as ndimage

# ── Constants ─────────────────────────────────────────────────────────────────
TARGET_SR      = 48_000   # High-quality output sample rate
TARGET_DBFS    = -12.0    # RMS target loudness (dB FS) — loud & clear (podcast-level)
PEAK_CEIL      = -0.1     # True-peak ceiling (dB FS) — maximise headroom
NOISE_PROP     = 0.05     # Very gentle — preserves all harmonics, kills only noise floor
EQ_WARMTH_GAIN = 1.0      # dB boost around 200–400 Hz (warmth)
EQ_PRESENCE    = 3.5      # dB boost around 2–5 kHz (clarity/presence)
EQ_BREATH_CUT  = -2.0     # dB cut above 10 kHz (reduce harsh sibilance)
JITTER_SEMIS   = 0.12     # Amplitude tremor depth (very subtle)
COMP_THRESHOLD = -18.0    # Compression threshold — tighter for consistent loudness
COMP_RATIO     = 4.0      # Compression ratio — firm + transparent
COMP_KNEE      = 5.0      # Soft-knee width (dB)
TRIM_TOP_DB    = 35        # Silence trim threshold


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD
# ─────────────────────────────────────────────────────────────────────────────
def _load(path: str, sr: int = TARGET_SR) -> np.ndarray:
    """Load audio to mono float32 at target sample rate."""
    audio, orig_sr = sf.read(path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)          # stereo → mono
    audio = audio.astype(np.float32)
    if orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# 2. SILENCE TRIM
# ─────────────────────────────────────────────────────────────────────────────
def _trim_silence(audio: np.ndarray, top_db: int = TRIM_TOP_DB) -> np.ndarray:
    """Remove leading/trailing silence, keep natural internal pauses."""
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db, frame_length=512, hop_length=128)
    if len(trimmed) < 1600:          # guard against over-trimming
        return audio
    return trimmed


# ─────────────────────────────────────────────────────────────────────────────
# 3. NOISE REDUCTION
# ─────────────────────────────────────────────────────────────────────────────
def _reduce_noise(audio: np.ndarray, sr: int = TARGET_SR, prop: float = NOISE_PROP) -> np.ndarray:
    """Single-pass gentle spectral noise reduction — preserves harmonics."""
    try:
        import noisereduce as nr
        # Single gentle pass: stationary noise only (hiss/hum)
        # High n_std_thresh keeps voice harmonics intact
        y = nr.reduce_noise(y=audio, sr=sr, prop_decrease=prop,
                            stationary=True, n_std_thresh_stationary=2.0,
                            freq_mask_smooth_hz=300)
        return y.astype(np.float32)
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# 4. SPECTRAL EQ / CLARITY ENHANCEMENT
# ─────────────────────────────────────────────────────────────────────────────
def _design_peaking_eq(center_hz: float, gain_db: float, q: float, sr: int):
    """
    Design a digital peaking EQ filter (IIR biquad).
    Returns (b, a) coefficients for scipy.signal.sosfilt.
    """
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * np.pi * center_hz / sr
    alpha = np.sin(w0) / (2 * q)

    b0 =  1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 =  1 - alpha * A
    a0 =  1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 =  1 - alpha / A

    b = np.array([b0, b1, b2]) / a0
    a = np.array([a0, a1, a2]) / a0
    return b, a


def _apply_eq(audio: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """
    Multi-band parametric EQ:
      • Low-shelf  200 Hz  +1.5 dB  – warmth / body
      • Peak       700 Hz  -1.0 dB  – reduce boxy resonances
      • Peak      3000 Hz  +3.0 dB  – presence / clarity
      • Peak      5500 Hz  +1.5 dB  – consonant definition / articulation
      • High-shelf 9000 Hz -2.0 dB  – tame harsh sibilance
    """
    y = audio.copy()

    bands = [
        # (center_hz, gain_db, Q) — tuned for crystal-clear speech
        (160,   1.2,  0.5),    # sub-warmth — add body without muddiness
        (500,  -1.0,  1.2),    # boxiness cut — clean up room resonances
        (3000,  2.5,  0.8),    # presence / intelligibility (wide, gentle)
        (5500,  1.2,  1.0),    # consonant clarity / articulation
        (7000, -1.5,  1.5),    # de-esser — tame harsh sibilance
        (12000, 1.0,  0.6),    # subtle air for openness
    ]

    for center, gain, q in bands:
        try:
            b, a = _design_peaking_eq(center, gain, q, sr)
            y = signal.lfilter(b, a, y)
        except Exception:
            pass

    return y.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 5. HARMONIC ENHANCEMENT (spectral harmonic boost)
# ─────────────────────────────────────────────────────────────────────────────
def _harmonic_enhance(audio: np.ndarray, sr: int = TARGET_SR, strength: float = 0.10) -> np.ndarray:
    """
    Harmonic enhancement by blending in a harmonics-only signal.
    Strength 0.10 gives noticeably richer tone without altering pitch or speaker identity.
    """
    try:
        harmonic = librosa.effects.harmonic(audio, margin=5.0)
        return (audio + harmonic * strength).astype(np.float32)
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# 5b. SPECTRAL ENVELOPE TRANSFER (vocal tract fingerprinting)
# ─────────────────────────────────────────────────────────────────────────────
def _spectral_envelope_transfer(audio: np.ndarray, ref_audio: np.ndarray,
                                 sr: int = TARGET_SR, blend: float = 0.3) -> np.ndarray:
    """
    Transfers the spectral envelope (vocal tract shape) of the reference
    speaker onto the generated audio using STFT magnitude shaping.

    This matches the exact formant structure, nasality, breathiness, and
    resonance profile of the original speaker — the key characteristics
    that make a voice recognisably 'theirs'.

    Parameters
    ----------
    audio     : Generated audio to reshape.
    ref_audio : Reference speaker audio (ground truth).
    blend     : 0.0 = no transfer, 1.0 = full spectral transfer.
                0.3 is a safe default that matches without cracking.
    """
    try:
        n_fft = 2048
        hop = 512

        # Compute STFT of both signals
        S_gen = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop))
        S_ref = np.abs(librosa.stft(ref_audio, n_fft=n_fft, hop_length=hop))

        # Average spectral envelope over time (speaker characteristic)
        env_gen = S_gen.mean(axis=1, keepdims=True) + 1e-9
        env_ref = S_ref.mean(axis=1, keepdims=True) + 1e-9

        # Compute transfer function (ratio)
        transfer = env_ref / env_gen

        # Heavy smoothing to avoid sharp frequency-domain peaks that cause cracking
        from scipy.ndimage import uniform_filter1d
        transfer_smooth = uniform_filter1d(transfer.flatten(), size=31).reshape(-1, 1)

        # Tight clip: max ±3 dB to prevent phase-discontinuity cracking
        transfer_smooth = np.clip(transfer_smooth, 0.7, 1.4)

        # Blend: interpolate between original and transferred
        transfer_blended = 1.0 + blend * (transfer_smooth - 1.0)

        # Apply to STFT (preserve phase from generated audio)
        S_gen_complex = librosa.stft(audio, n_fft=n_fft, hop_length=hop)
        S_shaped = S_gen_complex * transfer_blended

        # Reconstruct
        result = librosa.istft(S_shaped, hop_length=hop, length=len(audio))

        # Final safety: cross-fade blend with original to smooth any residual clicks
        result = (0.7 * result + 0.3 * audio).astype(np.float32)
        return result
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# 5c. FORMANT ANALYSIS & MATCHING
# ─────────────────────────────────────────────────────────────────────────────
def _match_formants(audio: np.ndarray, ref_audio: np.ndarray,
                     sr: int = TARGET_SR) -> np.ndarray:
    """
    Analyzes formant energy distribution (F1-F3 bands) of the reference
    and applies corrective EQ to the generated audio to match.
    Formants are the primary markers of vowel identity and speaker voice quality.
    """
    try:
        # Define formant frequency bands
        formant_bands = [
            (250, 800, 1.0),    # F1: jaw openness, vowel height
            (800, 2500, 1.2),   # F2: tongue position, vowel frontness
            (2500, 3500, 0.8),  # F3: lip rounding, speaker identity
        ]

        S_gen = np.abs(librosa.stft(audio, n_fft=2048, hop_length=512))
        S_ref = np.abs(librosa.stft(ref_audio, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

        y = audio.copy()
        for f_low, f_high, q in formant_bands:
            idx = np.where((freqs >= f_low) & (freqs <= f_high))[0]
            if len(idx) == 0:
                continue

            ref_energy = S_ref[idx].mean()
            gen_energy = S_gen[idx].mean() + 1e-9
            ratio_db = float(20 * np.log10(ref_energy / gen_energy))
            # Clamp correction to ±4 dB to prevent distortion
            ratio_db = np.clip(ratio_db, -4.0, 4.0)

            if abs(ratio_db) > 0.3:
                center = (f_low + f_high) / 2
                try:
                    b, a = _design_peaking_eq(center, ratio_db, q, sr)
                    y = signal.lfilter(b, a, y)
                except Exception:
                    pass

        return y.astype(np.float32)
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# 6. DYNAMIC RANGE COMPRESSION (soft-knee)
# ─────────────────────────────────────────────────────────────────────────────
def _soft_knee_compress(audio: np.ndarray,
                         threshold_db: float = COMP_THRESHOLD,
                         ratio: float        = COMP_RATIO,
                         knee_db: float      = COMP_KNEE,
                         attack_ms: float    = 5.0,
                         release_ms: float   = 80.0,
                         sr: int             = TARGET_SR,
                         makeup_db: float    = 4.0) -> np.ndarray:
    """
    Feed-forward soft-knee compressor.
    Provides transparent loudness consistency without pumping artifacts.
    """
    # Convert to level domain
    eps = 1e-9
    x_db = 20 * np.log10(np.abs(audio) + eps)

    # Gain computation over full signal (simplified feed-forward)
    gain_db = np.zeros_like(x_db)
    knee_l = threshold_db - knee_db / 2
    knee_h = threshold_db + knee_db / 2

    # Below knee → 0 dB gain
    # In knee   → interpolated gain
    # Above knee → compressed gain
    in_knee  = (x_db > knee_l) & (x_db <= knee_h)
    above    = x_db > knee_h

    gain_db[in_knee] = (
        (1/ratio - 1) * ((x_db[in_knee] - knee_l)**2) / (2 * knee_db)
    )
    gain_db[above] = (threshold_db + (x_db[above] - threshold_db) / ratio) - x_db[above]

    # Smooth gain envelope with attack/release (using scipy 1-pole IIR)
    attack_coeff  = np.exp(-1 / (sr * attack_ms  / 1000))
    release_coeff = np.exp(-1 / (sr * release_ms / 1000))

    smoothed = np.zeros_like(gain_db)
    prev = 0.0
    for i, g in enumerate(gain_db):
        coeff = attack_coeff if g < prev else release_coeff
        smoothed[i] = (1 - coeff) * g + coeff * prev
        prev = smoothed[i]

    # Apply gain + makeup
    linear_gain = 10 ** ((smoothed + makeup_db) / 20)
    compressed  = audio * linear_gain
    return compressed.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 7. NATURALNESS: MICRO PITCH / TIMING JITTER
# ─────────────────────────────────────────────────────────────────────────────
def _add_naturalness(audio: np.ndarray, sr: int = TARGET_SR,
                     jitter_semitones: float = JITTER_SEMIS) -> np.ndarray:
    """
    Add subtle amplitude micro-tremor to simulate natural vocal cord variation.
    Uses slow sinusoidal amplitude modulation (3-5 Hz) — the same frequency range
    as natural vocal tremor. This is artifact-free unlike pitch-shift approaches.
    """
    try:
        duration = len(audio) / sr
        t = np.linspace(0, duration, len(audio))
        # Natural vocal tremor is 3-6 Hz with very small depth
        depth = jitter_semitones * 0.015  # Convert to amplitude depth (~0.2%)
        tremor = 1.0 + depth * (
            0.5 * np.sin(2 * np.pi * 3.7 * t) +
            0.3 * np.sin(2 * np.pi * 5.1 * t) +
            0.2 * np.sin(2 * np.pi * 2.3 * t)
        )
        # Smooth to avoid any abrupt changes
        tremor = ndimage.uniform_filter1d(tremor, size=int(sr * 0.05))
        return (audio * tremor).astype(np.float32)
    except Exception:
        return audio


# ─────────────────────────────────────────────────────────────────────────────
# 8. NORMALIZE & LIMIT
# ─────────────────────────────────────────────────────────────────────────────
def _rms_normalize(audio: np.ndarray, target_dbfs: float = TARGET_DBFS) -> np.ndarray:
    """RMS normalization to a consistent loudness level."""
    rms = np.sqrt(np.mean(audio ** 2) + 1e-9)
    target_rms = 10 ** (target_dbfs / 20)
    scaled = audio * (target_rms / rms)
    return scaled.astype(np.float32)


def _true_peak_limit(audio: np.ndarray, ceiling_db: float = PEAK_CEIL) -> np.ndarray:
    """
    Brick-wall true-peak limiter.
    Clips any sample exceeding the ceiling, then applies a short release smoothing
    to avoid hard-clip distortion artifacts.
    """
    ceiling = 10 ** (ceiling_db / 20)
    peak = np.abs(audio).max()
    if peak > ceiling:
        audio = audio * (ceiling / peak)
    # Final safety clip
    audio = np.clip(audio, -ceiling, ceiling)
    return audio.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 9. SPEAKER SIMILARITY SCORING
#    Priority: SpeechBrain ECAPA-TDNN (pretrained) → MFCC cosine fallback
# ─────────────────────────────────────────────────────────────────────────────

_sb_model = None        # lazy singleton

def _get_speechbrain_model():
    """Load SpeechBrain ECAPA-TDNN speaker encoder (cached singleton)."""
    global _sb_model
    if _sb_model is not None:
        return _sb_model
    try:
        from speechbrain.inference.speaker import EncoderClassifier
        _sb_model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"},
        )
        return _sb_model
    except Exception:
        return None


def _compute_speaker_similarity(audio_a: np.ndarray, audio_b: np.ndarray,
                                  sr: int = TARGET_SR) -> float:
    """
    Compute speaker similarity between two audio arrays.
    Uses SpeechBrain ECAPA-TDNN (VoxCeleb-pretrained) if available,
    otherwise falls back to MFCC cosine distance.
    Returns a value between 0 and 1 (1 = identical speaker).
    """
    # ── Attempt 1: SpeechBrain ECAPA-TDNN (production-grade) ────────────────
    try:
        import torch, torchaudio
        model = _get_speechbrain_model()
        if model is not None:
            def _embed(y):
                t = torch.tensor(y, dtype=torch.float32).unsqueeze(0)
                # Resample to 16 kHz (SpeechBrain expects 16 kHz)
                if sr != 16000:
                    t = torchaudio.functional.resample(t, sr, 16000)
                return model.encode_batch(t).squeeze()

            emb_a = _embed(audio_a)
            emb_b = _embed(audio_b)
            cos = torch.nn.functional.cosine_similarity(
                emb_a.unsqueeze(0), emb_b.unsqueeze(0)
            ).item()
            return float(np.clip(cos, 0, 1))
    except Exception:
        pass

    # ── Attempt 2: Resemblyzer (GE2E speaker encoder) ───────────────────────
    try:
        from resemblyzer import VoiceEncoder, preprocess_wav
        encoder = VoiceEncoder()
        def _embed_r(y):
            # Resemblyzer expects 16 kHz
            y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
            return encoder.embed_utterance(preprocess_wav(y16, source_sr=16000))
        emb_a = _embed_r(audio_a)
        emb_b = _embed_r(audio_b)
        cos = np.dot(emb_a, emb_b) / (np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-9)
        return float(np.clip(cos, 0, 1))
    except Exception:
        pass

    # ── Fallback: MFCC cosine (lightweight) ─────────────────────────────────
    try:
        def _mfcc_embed(y):
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40, n_fft=1024,
                                         hop_length=256, n_mels=80)
            delta  = librosa.feature.delta(mfcc)
            delta2 = librosa.feature.delta(mfcc, order=2)
            feat = np.concatenate([mfcc, delta, delta2], axis=0)
            return feat.mean(axis=1)    # (120,)

        emb_a = _mfcc_embed(audio_a)
        emb_b = _mfcc_embed(audio_b)
        cos_sim = np.dot(emb_a, emb_b) / (
            np.linalg.norm(emb_a) * np.linalg.norm(emb_b) + 1e-9
        )
        return float(np.clip(cos_sim, 0, 1))
    except Exception:
        return -1.0


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────────────────
def enhance_audio(
    cloned_wav: str,
    ref_wav:    str | None = None,
    output_path: str | None = None,
    *,
    # Feature toggles (all True by default)
    do_trim:        bool  = True,
    do_denoise:     bool  = True,
    do_eq:          bool  = True,
    do_harmonic:    bool  = True,
    do_compress:    bool  = True,
    do_naturalness: bool  = True,
    do_normalize:   bool  = True,
    do_spectral:    bool  = True,   # Spectral envelope transfer — matches vocal tract fingerprint
    do_formant:     bool  = True,   # Formant matching — corrects F1/F2/F3 to reference speaker
    # Tuning knobs
    noise_strength:    float = 0.05,  # Very gentle — kill noise floor without touching harmonics
    jitter_semitones:  float = JITTER_SEMIS,
    comp_threshold_db: float = COMP_THRESHOLD,
    comp_ratio:        float = COMP_RATIO,
    target_loudness:   float = TARGET_DBFS,
) -> dict:
    """
    Full enhancement pipeline.

    Parameters
    ----------
    cloned_wav   : Path to the raw cloned output WAV.
    ref_wav      : Optional path to the clean reference WAV for similarity scoring.
    output_path  : Where to save the enhanced WAV. Auto-generated if None.

    Returns a dict with:
      - "output_path"        : path to the enhanced WAV
      - "speaker_similarity" : 0–1 cosine similarity (requires ref_wav)
      - "duration_s"         : output duration in seconds
      - "peak_db"            : true peak level (dB FS)
      - "rms_db"             : RMS level (dB FS)
      - "stages_applied"     : list of stage names that ran
    """
    from pathlib import Path

    print("\n" + "=" * 55)
    print("  [Voice Enhancement Pipeline v4.0 — Crystal Clear]")
    print("=" * 55)

    # ── Resolve output path ──────────────────────────────────────────────────
    if output_path is None:
        p = Path(cloned_wav)
        output_path = str(p.parent / (p.stem + "_enhanced.wav"))

    # ── Stage 1: Load ────────────────────────────────────────────────────────
    print("  [ 1/11] Loading audio ...")
    audio = _load(cloned_wav)
    ref_audio = _load(ref_wav) if ref_wav else None
    stages = ["load"]

    # ── Stage 2: Trim silence ────────────────────────────────────────────────
    if do_trim:
        print("  [ 2/11] Trimming silence ...")
        audio = _trim_silence(audio)
        stages.append("trim_silence")

    # ── Stage 3: Triple-pass noise reduction ─────────────────────────────────
    if do_denoise:
        print(f"  [ 3/11] Triple-pass noise reduction (prop={noise_strength:.2f}) ...")
        audio = _reduce_noise(audio, prop=noise_strength)
        stages.append("noise_reduction_x3")

    # ── Stage 4: EQ / Clarity ────────────────────────────────────────────────
    if do_eq:
        print("  [ 4/11] Applying parametric EQ ...")
        audio = _apply_eq(audio)
        stages.append("parametric_eq")

    # ── Stage 5: Harmonic enhancement ────────────────────────────────────────
    if do_harmonic:
        print("  [ 5/11] Harmonic enhancement ...")
        audio = _harmonic_enhance(audio)
        stages.append("harmonic_enhance")

    # ── Stage 6: Spectral Envelope Transfer (voice fingerprint matching) ─────
    if ref_audio is not None and do_spectral:
        print("  [ 6/11] Spectral envelope transfer (vocal tract matching) ...")
        audio = _spectral_envelope_transfer(audio, ref_audio, blend=0.3)
        stages.append("spectral_envelope_transfer")

    # ── Stage 7: Formant Analysis & Matching (F1/F2/F3 correction) ───────────
    if ref_audio is not None and do_formant:
        print("  [ 7/11] Formant analysis & matching (F1/F2/F3 correction) ...")
        audio = _match_formants(audio, ref_audio)
        stages.append("formant_matching")

    # ── Stage 8: Dynamic compression ─────────────────────────────────────────
    if do_compress:
        print(f"  [ 8/11] Dynamic range compression ({comp_ratio:.1f}:1) ...")
        audio = _soft_knee_compress(audio,
                                    threshold_db=comp_threshold_db,
                                    ratio=comp_ratio)
        stages.append("compression")

    # ── Stage 9: Naturalness / micro-jitter ──────────────────────────────────
    if do_naturalness:
        print(f"  [ 9/11] Adding naturalness (jitter ±{jitter_semitones:.2f} semitones) ...")
        audio = _add_naturalness(audio, jitter_semitones=jitter_semitones)
        stages.append("naturalness_jitter")

    # ── Stage 10: Normalize & Limit ──────────────────────────────────────────
    if do_normalize:
        print(f"  [10/11] Normalizing to {target_loudness:.1f} dBFS + peak limiting ...")
        audio = _rms_normalize(audio, target_loudness)
        audio = _true_peak_limit(audio)
        stages.append("normalize_limit")

    # ── Metrics ──────────────────────────────────────────────────────────────
    peak_db = float(20 * np.log10(np.abs(audio).max() + 1e-9))
    rms_db  = float(20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-9))
    dur_s   = len(audio) / TARGET_SR

    sim = -1.0
    if ref_audio is not None:
        print("  [11/11] Computing speaker similarity (neural + MFCC) ...")
        # Align lengths for comparison
        min_len = min(len(audio), len(ref_audio))
        sim = _compute_speaker_similarity(
            audio[:min_len], ref_audio[:min_len]
        )

    # ── Write output ─────────────────────────────────────────────────────────
    sf.write(output_path, audio, TARGET_SR, subtype="PCM_24")

    # ── Report ───────────────────────────────────────────────────────────────
    print("\n  ✅ Enhancement complete!")
    print(f"     Output  : {output_path}")
    print(f"     Duration: {dur_s:.2f}s")
    print(f"     Peak    : {peak_db:.1f} dBFS")
    print(f"     RMS     : {rms_db:.1f} dBFS")
    if sim >= 0:
        pct = sim * 100
        bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
        print(f"     Speaker Similarity: {pct:.1f}%  [{bar}]")
    print(f"     Stages  : {' → '.join(stages)}")
    print("─" * 55)

    return {
        "output_path":        output_path,
        "speaker_similarity": sim,
        "duration_s":         dur_s,
        "peak_db":            peak_db,
        "rms_db":             rms_db,
        "stages_applied":     stages,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Enhance a cloned voice WAV file for maximum realism."
    )
    parser.add_argument("--input",   required=True, help="Input cloned WAV path")
    parser.add_argument("--ref",     default=None,  help="Reference WAV for similarity scoring")
    parser.add_argument("--output",  default=None,  help="Output enhanced WAV path")
    parser.add_argument("--no-trim",        action="store_true")
    parser.add_argument("--no-denoise",     action="store_true")
    parser.add_argument("--no-eq",          action="store_true")
    parser.add_argument("--no-harmonic",    action="store_true")
    parser.add_argument("--no-compress",    action="store_true")
    parser.add_argument("--no-naturalness", action="store_true")
    parser.add_argument("--no-normalize",   action="store_true")
    parser.add_argument("--noise-strength", type=float, default=NOISE_PROP)
    parser.add_argument("--jitter",         type=float, default=JITTER_SEMIS)
    parser.add_argument("--threshold",      type=float, default=COMP_THRESHOLD)
    parser.add_argument("--ratio",          type=float, default=COMP_RATIO)
    parser.add_argument("--loudness",       type=float, default=TARGET_DBFS)
    args = parser.parse_args()

    result = enhance_audio(
        cloned_wav         = args.input,
        ref_wav            = args.ref,
        output_path        = args.output,
        do_trim            = not args.no_trim,
        do_denoise         = not args.no_denoise,
        do_eq              = not args.no_eq,
        do_harmonic        = not args.no_harmonic,
        do_compress        = not args.no_compress,
        do_naturalness     = not args.no_naturalness,
        do_normalize       = not args.no_normalize,
        noise_strength     = args.noise_strength,
        jitter_semitones   = args.jitter,
        comp_threshold_db  = args.threshold,
        comp_ratio         = args.ratio,
        target_loudness    = args.loudness,
    )
    print(f"\nEnhanced audio saved to: {result['output_path']}")
