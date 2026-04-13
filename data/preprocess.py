"""
data/preprocess.py
Converts LibriSpeech FLAC files → mel spectrograms + speaker embeddings
stored as .npy files for fast training.
"""
import sys
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
from tqdm import tqdm
import webrtcvad

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    DATA_DIR, PROCESSED_DIR, SAMPLE_RATE, N_FFT, HOP_LENGTH, WIN_LENGTH,
    N_MELS, FMIN, FMAX, REF_LEVEL_DB, MIN_LEVEL_DB,
    VAD_WINDOW_MS, VAD_AGGRESSIVENESS
)


# ─── Audio utilities ──────────────────────────────────────────────────────────

def load_audio(path: Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    audio, orig_sr = sf.read(str(path))
    if audio.ndim > 1:
        audio = audio.mean(axis=1)       # stereo → mono
    if orig_sr != sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sr)
    return audio.astype(np.float32)


def trim_silence_vad(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Remove silence using WebRTC VAD."""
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


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Peak-normalize to [-1, 1]."""
    peak = np.abs(audio).max()
    return audio / (peak + 1e-8)


def audio_to_mel(audio: np.ndarray) -> np.ndarray:
    """Compute log-mel spectrogram."""
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=1.0
    )
    log_mel = np.log(np.maximum(mel, 1e-5))
    # Normalize to roughly [-4, 4]
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-8)
    return log_mel.astype(np.float32)   # shape: (n_mels, T)


# ─── LibriSpeech structure walker ─────────────────────────────────────────────

def iter_librispeech(subset_dir: Path):
    """Yields (speaker_id, utterance_id, flac_path, transcript) tuples."""
    for spk_dir in sorted(subset_dir.iterdir()):
        if not spk_dir.is_dir():
            continue
        for chap_dir in sorted(spk_dir.iterdir()):
            if not chap_dir.is_dir():
                continue
            # Load transcripts
            trans_file = chap_dir / f"{spk_dir.name}-{chap_dir.name}.trans.txt"
            transcripts = {}
            if trans_file.exists():
                for line in trans_file.read_text().splitlines():
                    parts = line.split(" ", 1)
                    if len(parts) == 2:
                        transcripts[parts[0]] = parts[1]
            for flac_path in sorted(chap_dir.glob("*.flac")):
                utt_id = flac_path.stem
                transcript = transcripts.get(utt_id, "")
                yield spk_dir.name, utt_id, flac_path, transcript


# ─── Main preprocessing ───────────────────────────────────────────────────────

def preprocess_split(subset: str):
    in_dir  = DATA_DIR / subset / "LibriSpeech" / subset
    out_dir = PROCESSED_DIR / subset
    out_dir.mkdir(parents=True, exist_ok=True)

    if not in_dir.exists():
        print(f"[WARN] {in_dir} not found — run download_dataset.py first.")
        return

    speaker_meta = {}   # speaker_id → list of processed utterance paths

    all_utts = list(iter_librispeech(in_dir))
    print(f"\nProcessing {subset}: {len(all_utts)} utterances …")

    for spk_id, utt_id, flac_path, transcript in tqdm(all_utts, unit="utt"):
        spk_out = out_dir / spk_id
        spk_out.mkdir(exist_ok=True)

        mel_path   = spk_out / f"{utt_id}.mel.npy"
        trans_path = spk_out / f"{utt_id}.txt"

        if mel_path.exists():
            continue

        try:
            audio = load_audio(flac_path)
            audio = trim_silence_vad(audio)
            audio = normalize_audio(audio)

            # Skip very short utterances
            if len(audio) < SAMPLE_RATE * 0.5:
                continue

            mel = audio_to_mel(audio)
            np.save(mel_path, mel)
            trans_path.write_text(transcript)

            speaker_meta.setdefault(spk_id, []).append(str(mel_path))

        except Exception as e:
            print(f"\n[WARN] Failed {utt_id}: {e}")

    # Save speaker index
    import json
    index_path = out_dir / "speaker_index.json"
    with open(index_path, "w") as f:
        json.dump(speaker_meta, f, indent=2)
    print(f"[✓] {subset} done. {len(speaker_meta)} speakers → {index_path}")


if __name__ == "__main__":
    for subset in ["train-clean-100", "dev-clean"]:
        preprocess_split(subset)
