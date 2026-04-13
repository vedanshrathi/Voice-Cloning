"""
synthesizer/inference.py
Text + speaker embedding → mel spectrogram (using pretrained Tacotron).
"""
import sys
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import SYNTH_SAVE, SYNTH_STOP_THRESHOLD
from synthesizer.model import Tacotron
from synthesizer.utils.text import text_to_sequence

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_synth = None


def get_synthesizer() -> Tacotron:
    global _synth
    if _synth is None:
        _synth = Tacotron().to(DEVICE)
        if SYNTH_SAVE.exists():
            _synth.load(SYNTH_SAVE)
            print(f"[Synthesizer] Loaded weights from {SYNTH_SAVE}")
        else:
            print("[Synthesizer] WARNING: no saved weights — using random init.")
        _synth.eval()
    return _synth


def synthesize(text: str, speaker_emb: np.ndarray, max_steps: int = 2000) -> np.ndarray:
    """
    Returns mel spectrogram as numpy array (n_mels, T).
    """
    synth = get_synthesizer()

    # Convert text to symbol IDs
    seq = text_to_sequence(text, ['english_cleaners'])
    ids = torch.tensor(seq, dtype=torch.long).unsqueeze(0).to(DEVICE)    # (1, T_text)
    emb = torch.tensor(speaker_emb, dtype=torch.float32).unsqueeze(0).to(DEVICE)  # (1, 256)

    with torch.no_grad():
        mel_raw, mel_postnet, attn = synth.generate(ids, speaker_embedding=emb, steps=max_steps)

    # Use the postnet-refined mel (the postnet in this pretrained model
    # is a mel refinement network, not a linear spectrogram generator)
    mel = mel_postnet.squeeze(0).cpu().numpy()    # (n_mels, T)

    # Trim trailing silence (matching original's approach)
    while mel.shape[1] > 1 and np.max(mel[:, -1]) < SYNTH_STOP_THRESHOLD:
        mel = mel[:, :-1]

    return mel

