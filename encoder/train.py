"""
encoder/train.py
Trains the Speaker Encoder with GE2E loss on LibriSpeech.
"""
import json, random, sys
import numpy as np
import torch
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PROCESSED_DIR, ENCODER_SAVE, ENC_LR,
    ENC_NUM_SPEAKERS, ENC_UTTERANCES, ENC_PARTIAL_FRAMES, ENC_EMBED_DIM
)
from encoder.model import SpeakerEncoder, GE2ELoss

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STEPS  = 150_000
LOG_EVERY = 100
SAVE_EVERY = 5_000


def load_speaker_index(subset="train-clean-100"):
    idx_path = PROCESSED_DIR / subset / "speaker_index.json"
    with open(idx_path) as f:
        return json.load(f)


def sample_batch(speaker_index: dict, n_speakers: int, n_utts: int, frames: int):
    """Sample (n_speakers × n_utts) partial mel clips → tensor (n_speakers, n_utts, frames, n_mels)."""
    speakers = random.sample(list(speaker_index.keys()), n_speakers)
    batch = []
    for spk in speakers:
        utts = random.choices(speaker_index[spk], k=n_utts)
        spk_batch = []
        for utt_path in utts:
            mel = np.load(utt_path)   # (n_mels, T)
            T   = mel.shape[1]
            if T < frames:
                mel = np.pad(mel, ((0, 0), (0, frames - T)), mode="reflect")
            start = random.randint(0, mel.shape[1] - frames)
            clip  = mel[:, start: start + frames].T   # (frames, n_mels)
            spk_batch.append(clip)
        batch.append(spk_batch)
    return torch.tensor(np.array(batch), dtype=torch.float32)  # (n_spk, n_utt, frames, n_mels)


def train():
    ENCODER_SAVE.parent.mkdir(parents=True, exist_ok=True)

    model     = SpeakerEncoder().to(DEVICE)
    criterion = GE2ELoss().to(DEVICE)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(criterion.parameters()), lr=ENC_LR
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30_000, gamma=0.5)
    writer    = SummaryWriter("runs/encoder")

    speaker_index = load_speaker_index()
    print(f"[Encoder] {len(speaker_index)} speakers loaded. Training on {DEVICE}.")

    model.train()
    for step in tqdm(range(1, STEPS + 1), unit="step"):
        # (n_spk, n_utt, frames, n_mels) → reshape for encoder
        batch = sample_batch(speaker_index, ENC_NUM_SPEAKERS, ENC_UTTERANCES, ENC_PARTIAL_FRAMES)
        n_spk, n_utt, frames, n_mels = batch.shape
        flat  = batch.view(n_spk * n_utt, frames, n_mels).to(DEVICE)

        embs  = model(flat)                              # (n_spk*n_utt, embed_dim)
        embs  = embs.view(n_spk, n_utt, ENC_EMBED_DIM)  # (n_spk, n_utt, embed_dim)

        loss  = criterion(embs)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            writer.add_scalar("loss/ge2e", loss.item(), step)
            tqdm.write(f"Step {step:6d} | loss={loss.item():.4f} | lr={scheduler.get_last_lr()[0]:.2e}")

        if step % SAVE_EVERY == 0:
            torch.save(model.state_dict(), ENCODER_SAVE)
            print(f"[✓] Saved encoder → {ENCODER_SAVE}")

    torch.save(model.state_dict(), ENCODER_SAVE)
    print("[✓] Encoder training complete.")


if __name__ == "__main__":
    train()
