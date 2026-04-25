"""
clone.py
End-to-end pipeline: MP3 reference audio + text → enhanced cloned voice WAV.

Usage:
    python clone.py \
        --ref_audio path/to/voice.mp3 \
        --text "Hello, this is a cloned voice." \
        --output output/result.wav

Enhancement is automatically applied after synthesis.
Pass --no-enhance to skip it.
"""
import sys
import os

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import argparse
import time
import numpy as np
import os
from pathlib import Path
import re

OUTPUT_DIR = Path(__file__).parent / "output"

def detect_language(text: str) -> str:
    """Automatically detects if the language is Hindi (Devanagari) or English."""
    if re.search(r'[\u0900-\u097F]', text):
        return "hi"
    return "en"


# ─────────────────────────────────────────────────────────────────────────────
# TEXT NORMALIZATION ENGINE — makes text pronunciation-ready
# ─────────────────────────────────────────────────────────────────────────────
def normalize_text(text: str) -> str:
    """
    Converts raw text into pronunciation-friendly form so XTTS reads
    numbers, abbreviations, and symbols like a native human speaker.
    """
    import re

    # 1. Expand common abbreviations
    abbrevs = {
        r'\bDr\.':   'Doctor',
        r'\bMr\.':   'Mister',
        r'\bMrs\.':  'Missus',
        r'\bMs\.':   'Miss',
        r'\bProf\.': 'Professor',
        r'\bSt\.':   'Saint',
        r'\bvs\.':   'versus',
        r'\betc\.':  'etcetera',
        r'\be\.g\.': 'for example',
        r'\bi\.e\.': 'that is',
        r'\bJr\.':   'Junior',
        r'\bSr\.':   'Senior',
        r'\bNo\.':   'Number',
        r'\bFig\.':  'Figure',
    }
    for pat, repl in abbrevs.items():
        text = re.sub(pat, repl, text, flags=re.IGNORECASE)

    # 2. Currency symbols
    text = re.sub(r'\$(\d[\d,]*\.?\d*)', r'\1 dollars', text)
    text = re.sub(r'₹(\d[\d,]*\.?\d*)', r'\1 rupees', text)
    text = re.sub(r'€(\d[\d,]*\.?\d*)', r'\1 euros', text)
    text = re.sub(r'£(\d[\d,]*\.?\d*)', r'\1 pounds', text)

    # 3. Percentages
    text = re.sub(r'(\d+\.?\d*)%', r'\1 percent', text)

    # 4. Ordinals (1st, 2nd, 3rd, etc.)
    ordinal_map = {'1': 'first', '2': 'second', '3': 'third', '4': 'fourth',
                   '5': 'fifth', '6': 'sixth', '7': 'seventh', '8': 'eighth',
                   '9': 'ninth', '10': 'tenth'}
    def _replace_ordinal(m):
        n = m.group(1)
        return ordinal_map.get(n, n + 'th')
    text = re.sub(r'\b(\d{1,2})(st|nd|rd|th)\b', _replace_ordinal, text)

    # 5. Numbers to words (small numbers for naturalness)
    num_words = {
        '0': 'zero', '1': 'one', '2': 'two', '3': 'three', '4': 'four',
        '5': 'five', '6': 'six', '7': 'seven', '8': 'eight', '9': 'nine',
        '10': 'ten', '11': 'eleven', '12': 'twelve', '13': 'thirteen',
        '14': 'fourteen', '15': 'fifteen', '16': 'sixteen', '17': 'seventeen',
        '18': 'eighteen', '19': 'nineteen', '20': 'twenty',
    }
    def _num_to_word(m):
        n = m.group(0)
        return num_words.get(n, n)
    text = re.sub(r'\b(\d{1,2})\b', _num_to_word, text)

    # 6. Clean up special characters
    text = text.replace('—', ', ')
    text = text.replace('–', ', ')
    text = text.replace('…', '...')
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")

    # 7. Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ─────────────────────────────────────────────────────────────────────────────
# REFERENCE AUDIO ENHANCEMENT PIPELINE — maximizes input quality for XTTS
# ─────────────────────────────────────────────────────────────────────────────
def enhance_reference_audio(audio_path: str, output_path: str, sr: int = 24000) -> str:
    """
    Full enhancement pipeline for the reference/input audio:
      1. Load & resample to 16kHz mono
      2. Trim silence (gentle)
      3. Spectral denoising (preserve voice, kill noise)
      4. De-reverb (reduce room echo)
      5. Loudness normalization
      6. Voice Activity Detection — extract only voiced segments
    Returns path to the enhanced reference audio.
    """
    import soundfile as sf
    import librosa

    print("   [Ref 1/6] Loading & resampling to 24kHz (XTTS native)...")
    y, orig_sr = sf.read(audio_path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=sr)

    # MP3 Mathematical Exciter (Re-excite missing high frequencies >8kHz)
    if audio_path.lower().endswith('.mp3') or orig_sr <= 16000:
        print("   [Ref 1b] Re-exciting high frequencies lost to MP3 compression...")
        from scipy.signal import butter, filtfilt
        # High-pass filter to isolate the upper harmonics
        b_hp, a_hp = butter(4, 4000 / (sr / 2), btype='high')
        highs = filtfilt(b_hp, a_hp, y)
        # Apply saturation (exciter) to generate new harmonic overtones mathematically
        excited_highs = np.tanh(highs * 3.0) * 0.15
        # Blend the generated crispness back in
        y = np.clip(y + excited_highs, -1.0, 1.0)

    print("   [Ref 2/6] Trimming silence...")
    y, _ = librosa.effects.trim(y, top_db=40)

    print("   [Ref 3/6] Spectral denoising (gentle)...")
    try:
        import noisereduce as nr
        y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.2,
                           stationary=True, n_std_thresh_stationary=1.8)
    except Exception:
        pass

    print("   [Ref 4/6] De-reverb (reducing room echo)...")
    try:
        # Simple de-reverb: extract harmonic component which is less affected by reverb
        harmonic = librosa.effects.harmonic(y, margin=3.0)
        percussive = librosa.effects.percussive(y, margin=3.0)
        # Blend: heavy on harmonic (clean voice), light on percussive (consonants)
        y = (0.85 * harmonic + 0.15 * percussive).astype(np.float32)
    except Exception:
        pass

    print("   [Ref 5/6] Loudness normalization...")
    rms = np.sqrt(np.mean(y ** 2) + 1e-9)
    target_rms = 10 ** (-20.0 / 20)  # -20 dBFS
    y = (y * (target_rms / rms)).astype(np.float32)
    # Peak limit
    peak = np.abs(y).max()
    if peak > 0.95:
        y = (y * 0.95 / peak).astype(np.float32)

    print("   [Ref 6/6] Voice activity extraction...")
    try:
        # Use energy-based VAD to keep only voiced frames
        frame_len = int(sr * 0.025)
        hop_len = int(sr * 0.010)
        rms_frames = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop_len)[0]
        threshold = np.percentile(rms_frames[rms_frames > 0], 5) * 2.0
        voiced_mask = rms_frames > threshold

        # Expand mask slightly to include attack/release of voiced segments
        from scipy.ndimage import binary_dilation
        voiced_mask = binary_dilation(voiced_mask, iterations=3)

        # Convert frame mask to sample mask
        sample_mask = np.repeat(voiced_mask, hop_len)[:len(y)]
        if sample_mask.sum() > sr * 0.5:  # at least 0.5s of voiced audio
            y = y[sample_mask]
    except Exception:
        pass

    sf.write(output_path, y, sr, subtype="PCM_16")
    dur = len(y) / sr
    print(f"   ✓ Reference enhanced: {dur:.1f}s of clean voiced audio")
    return output_path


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

def clone_voice(ref_audio: str, text: str, output_path: str = None, **kwargs) -> tuple[str, dict]:
    """
    End-to-end cloning pipeline.

    Extra kwargs (beyond TTS sampling params):
      enhance            (bool, default True)  – run post-processing enhancement
      analyze_accent     (bool, default True)  – detect & preserve input accent
      noise_strength     (float, 0–1)          – noise reduction aggressiveness
      jitter_semitones   (float)               – pitch micro-jitter depth
      comp_threshold_db  (float)               – compressor threshold
      comp_ratio         (float)               – compressor ratio
      target_loudness    (float)               – output RMS target (dBFS)
    """
    print("\n--- XTTS-v2 Voice Cloning Pipeline (Production) ---")
    t0 = time.time()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = output_path or str(OUTPUT_DIR / "cloned_output.wav")

    tts = get_tts()
    clean_ref    = ref_audio
    accent_result = None

    # ── Step 1: Accent analysis ───────────────────────────────────────────────
    if kwargs.get("analyze_accent", True):
        try:
            from accent_analyzer import analyze_accent
            print("[1/6] Analyzing accent of reference audio...")
            accent_result = analyze_accent(ref_audio, verbose=True)
            print(f"   Accent detected: {accent_result['flag']} {accent_result['accent']} "
                  f"({accent_result['confidence']*100:.1f}% confidence)")
        except Exception as e:
            print(f"[Warning] Accent analysis skipped: {e}")

    # ── Step 2: Full Reference Audio Enhancement ─────────────────────────────
    try:
        print("[2/6] Enhancing reference audio (6-stage input pipeline)...")
        clean_path = str(OUTPUT_DIR / "temp_clean_ref.wav")
        clean_ref = enhance_reference_audio(ref_audio, clean_path)
    except Exception as e:
        print(f"[Warning] Reference enhancement skipped: {e}")

    # ── Step 3: XTTS-v2 Multi-Pass Best-of-N Synthesis ─────────────────────────
    print("[3/6] Generating XTTS-v2 multi-pass candidates...")

    # Normalize text for better pronunciation
    target_lang = detect_language(text)
    if target_lang == "en":
        normalized_text = normalize_text(text)
        if normalized_text != text:
            print(f"   Text normalized for pronunciation")
    else:
        normalized_text = text
    print(f"   Detected Text Language: {'Hindi (hi)' if target_lang == 'hi' else 'English (en)'}")

    # Merge accent-specific TTS param adjustments on top of user-supplied ones
    base_temp = float(kwargs.get("temperature", 0.65))
    base_top_p = float(kwargs.get("top_p", 0.80))
    if accent_result is not None:
        tp = accent_result["tts_params"]
        base_temp  = float(np.clip(base_temp  + tp.get("temperature_offset", 0.0), 0.1, 1.5))
        base_top_p = float(np.clip(base_top_p + tp.get("top_p_offset", 0.0), 0.1, 1.0))
        print(f"   Accent-adjusted TTS: temperature={base_temp:.3f}, top_p={base_top_p:.3f}")

    n_candidates = int(kwargs.get("n_candidates", 3))
    candidate_paths = []
    temp_variations = [0.0, -0.05, +0.05]  # slight sampling diversity

    for i in range(n_candidates):
        t_offset = temp_variations[i] if i < len(temp_variations) else 0.0
        cand_temp = float(np.clip(base_temp + t_offset, 0.1, 1.5))
        cand_path = str(OUTPUT_DIR / f"_candidate_{i}.wav")

        tts.tts_to_file(
            text=normalized_text,
            speaker_wav=clean_ref,
            language=target_lang,
            file_path=cand_path,
            temperature=cand_temp,
            top_p=base_top_p,
            top_k=int(kwargs.get("top_k", 50)),
            repetition_penalty=float(kwargs.get("repetition_penalty", 5.0)),
        )
        candidate_paths.append(cand_path)
        print(f"   Candidate {i+1}/{n_candidates} generated (temp={cand_temp:.3f})")

    # ── Score candidates and pick best ──────────────────────────────────────
    print("   Scoring candidates for speaker similarity...")
    import soundfile as sf_score
    best_idx = 0
    best_score = -1.0

    try:
        # Load reference for scoring
        import librosa as _lr
        ref_y, ref_sr = sf_score.read(clean_ref)
        if ref_y.ndim > 1:
            ref_y = ref_y.mean(axis=1)
        ref_y = ref_y.astype(np.float32)
        if ref_sr != 16000:
            ref_y = _lr.resample(ref_y, orig_sr=ref_sr, target_sr=16000)

        for i, cp in enumerate(candidate_paths):
            cy, csr = sf_score.read(cp)
            if cy.ndim > 1:
                cy = cy.mean(axis=1)
            cy = cy.astype(np.float32)
            if csr != 16000:
                cy = _lr.resample(cy, orig_sr=csr, target_sr=16000)

            # Quick MFCC cosine similarity for candidate selection
            def _quick_embed(y):
                mfcc = _lr.feature.mfcc(y=y, sr=16000, n_mfcc=20, n_fft=512, hop_length=160)
                delta = _lr.feature.delta(mfcc)
                feat = np.concatenate([mfcc, delta], axis=0)
                return feat.mean(axis=1)

            emb_r = _quick_embed(ref_y)
            emb_c = _quick_embed(cy)
            score = float(np.dot(emb_r, emb_c) / (np.linalg.norm(emb_r) * np.linalg.norm(emb_c) + 1e-9))
            print(f"   Candidate {i+1}: similarity = {score*100:.1f}%")
            if score > best_score:
                best_score = score
                best_idx = i
    except Exception as e:
        print(f"   [Warning] Candidate scoring fallback to first: {e}")

    print(f"   * Selected candidate {best_idx+1} (score={best_score*100:.1f}%)")

    # Copy best candidate to output
    import shutil
    shutil.copy2(candidate_paths[best_idx], out)

    # Clean up other candidates
    for i, cp in enumerate(candidate_paths):
        if i != best_idx:
            try:
                os.remove(cp)
            except Exception:
                pass
    # Remove the winning candidate temp file too
    try:
        os.remove(candidate_paths[best_idx])
    except Exception:
        pass

    print(f"   Raw synthesis saved → {out}")

    # ── Step 3b: Insert micro-breaths between sentences ─────────────────────
    try:
        import soundfile as sf_breath
        import librosa as _lr2
        y_out, sr_out = sf_breath.read(out)
        if y_out.ndim > 1:
            y_out = y_out.mean(axis=1)
        y_out = y_out.astype(np.float32)

        # Detect silence gaps > 150ms and insert gentle breath noise
        frame_len = int(sr_out * 0.025)
        hop_len = int(sr_out * 0.010)
        rms = _lr2.feature.rms(y=y_out, frame_length=frame_len, hop_length=hop_len)[0]
        silence_thresh = np.percentile(rms[rms > 0], 10) * 1.5
        is_silent = rms < silence_thresh
        min_gap_frames = int(0.15 * sr_out / hop_len)  # 150ms

        # Find silent runs
        gap_starts = []
        gap_lengths = []
        in_gap = False
        gap_start = 0
        for i, s in enumerate(is_silent):
            if s and not in_gap:
                gap_start = i
                in_gap = True
            elif not s and in_gap:
                length = i - gap_start
                if length >= min_gap_frames:
                    gap_starts.append(gap_start)
                    gap_lengths.append(length)
                in_gap = False

        # Insert very quiet pink-noise "breaths" into gaps
        breaths_added = 0
        for gs, gl in zip(gap_starts, gap_lengths):
            sample_start = gs * hop_len
            sample_end = min((gs + gl) * hop_len, len(y_out))
            gap_len_samples = sample_end - sample_start
            if gap_len_samples < int(sr_out * 0.08):
                continue
            # Generate soft pink noise breath
            breath = np.random.randn(gap_len_samples).astype(np.float32)
            # Shape with envelope (fade in + fade out)
            env = np.hanning(gap_len_samples)
            breath = breath * env * 0.003  # very quiet
            # Low-pass filter to sound like a breath
            from scipy.signal import butter, filtfilt
            b, a = butter(4, 800 / (sr_out / 2), btype='low')
            breath = filtfilt(b, a, breath).astype(np.float32)
            y_out[sample_start:sample_end] += breath
            breaths_added += 1

        if breaths_added > 0:
            sf_breath.write(out, y_out, sr_out, subtype="PCM_16")
            print(f"   Inserted {breaths_added} micro-breaths for naturalness")
    except Exception as e:
        print(f"   [Warning] Breath insertion skipped: {e}")

    # ── Step 4: Dynamic Prosody Replication (Pitch/Rhythm matching) ─────────
    if kwargs.get("replicate_prosody", False):
        try:
            from accent_analyzer import replicate_prosody
            print(f"[5/6] Replicating original prosody (pitch & rhythm)...")
            out, p_shift, t_stretch = replicate_prosody(ref_audio, out, out)
            if abs(p_shift) > 0.01 or abs(t_stretch - 1.0) > 0.01:
                print(f"   Applied transform: pitch={p_shift:+.2f} st, rhythm={t_stretch:.3f}x")
        except Exception as e:
            print(f"[Warning] Dynamic prosody replication skipped: {e}")

    # ── Step 4: Post-processing enhancement ──────────────────────────────────
    final_out = out
    if kwargs.get("enhance", True):
        try:
            from enhance import enhance_audio
            print("[6/6] Running audio enhancement pipeline...")
            p = Path(out)
            enhanced_path = str(p.parent / (p.stem + "_enhanced.wav"))

            # Blend accent-specific EQ adjustments into enhancement params
            accent_eq = {}
            if accent_result is not None:
                try:
                    from accent_analyzer import get_accent_eq_params
                    accent_eq = get_accent_eq_params(accent_result)
                except Exception:
                    pass

            result = enhance_audio(
                cloned_wav         = out,
                ref_wav            = clean_ref,
                output_path        = enhanced_path,
                noise_strength     = kwargs.get("noise_strength",    0.15),
                jitter_semitones   = float(kwargs.get("jitter_semitones",  0.35))
                                     + (accent_result["enhance_params"].get("jitter_semitones_offset", 0.0)
                                        if accent_result else 0.0),
                comp_threshold_db  = kwargs.get("comp_threshold_db", -24.0),
                comp_ratio         = kwargs.get("comp_ratio",         3.5),
                target_loudness    = kwargs.get("target_loudness",   -18.0),
            )
            final_out = result["output_path"]
            sim = result["speaker_similarity"]
            if sim >= 0:
                print(f"   Speaker similarity: {sim*100:.1f}%")
        except Exception as e:
            print(f"[Warning] Enhancement failed, using raw output: {e}")

    print(f"\n* Final output saved -> {final_out}")
    print(f"   Total time: {time.time() - t0:.1f}s")

    # Return both path and accent info
    return final_out, accent_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clone a voice from MP3 → enhanced WAV")
    parser.add_argument("--ref_audio",         required=True,  help="Reference MP3/WAV/FLAC")
    parser.add_argument("--text",              required=True,  help="Text to synthesize")
    parser.add_argument("--output",            default=None,   help="Output WAV path")
    parser.add_argument("--temperature",       type=float, default=0.65)
    parser.add_argument("--top_p",             type=float, default=0.80)
    parser.add_argument("--top_k",             type=int,   default=50)
    parser.add_argument("--repetition_penalty",type=float, default=5.0)
    parser.add_argument("--no-enhance",        action="store_true", help="Skip enhancement")
    parser.add_argument("--noise-strength",    type=float, default=0.15)
    parser.add_argument("--jitter",            type=float, default=0.15)
    parser.add_argument("--threshold",         type=float, default=-24.0)
    parser.add_argument("--ratio",             type=float, default=3.5)
    parser.add_argument("--loudness",          type=float, default=-18.0)
    parser.add_argument("--no-accent-analysis",  action="store_true", help="Skip accent detection")
    args = parser.parse_args()

    out_path, accent = clone_voice(
        args.ref_audio,
        args.text,
        args.output,
        temperature          = args.temperature,
        top_p                = args.top_p,
        top_k                = args.top_k,
        repetition_penalty   = args.repetition_penalty,
        enhance              = not args.no_enhance,
        analyze_accent       = not args.no_accent_analysis,
        noise_strength       = args.noise_strength,
        jitter_semitones     = args.jitter,
        comp_threshold_db    = args.threshold,
        comp_ratio           = args.ratio,
        target_loudness      = args.loudness,
    )
    if accent:
        print(f"   Accent: {accent['flag']} {accent['accent']} "
              f"({accent['confidence']*100:.1f}%)")
