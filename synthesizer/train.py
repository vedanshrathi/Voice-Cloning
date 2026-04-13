"""
synthesizer/train.py
Trains Tacotron 2 on LibriSpeech using precomputed embeddings.
"""
import json, random, sys
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    PROCESSED_DIR, SYNTH_SAVE, ENCODER_SAVE, SYNTH_LR,
    SYNTH_BATCH_SIZE, SYNTH_MAX_STEPS, SYNTH_GRAD_CLIP, N_MELS
)
from synthesizer.model import Tacotron2, text_to_sequence
from encoder.model import SpeakerEncoder

DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
LOG_EVERY  = 50
SAVE_EVERY = 5_000


def load_data(subset="train-clean-100"):
    idx_path = PROCESSED_DIR / subset / "speaker_index.json"
    with open(idx_path) as f:
        speaker_index = json.load(f)
    return speaker_index


def collate_batch(samples):
    """Zero-pad mel spectrograms and text sequences to longest in batch."""
    texts, mels, spk_embs = zip(*samples)
    text_lens = torch.tensor([len(t) for t in texts])
    mel_lens  = torch.tensor([m.shape[1] for m in mels])

    max_text = text_lens.max().item()
    max_mel  = mel_lens.max().item()

    text_pad = torch.zeros(len(texts), max_text, dtype=torch.long)
    mel_pad  = torch.zeros(len(texts), N_MELS, max_mel)
    stop_tgt = torch.zeros(len(texts), max_mel, 1)

    for i, (t, m) in enumerate(zip(texts, mels)):
        text_pad[i, :len(t)] = torch.tensor(t)
        mel_pad[i, :, :m.shape[1]] = torch.tensor(m)
        stop_tgt[i, m.shape[1] - 1] = 1.0     # EOS marker

    spk_embs = torch.stack(spk_embs)
    return text_pad, mel_pad, stop_tgt, spk_embs, text_lens, mel_lens


def sample_batch(speaker_index, encoder, batch_size):
    samples = []
    spk_ids = random.choices(list(speaker_index.keys()), k=batch_size)
    for spk_id in spk_ids:
        mel_path  = random.choice(speaker_index[spk_id])
        txt_path  = mel_path.replace(".mel.npy", ".txt")
        mel       = np.load(mel_path)        # (n_mels, T)
        transcript = Path(txt_path).read_text().strip()
        seq        = text_to_sequence(transcript.upper())
        if not seq:
            seq = [0]
        # Speaker embedding from first utterance (fast approximation)
        with torch.no_grad():
            emb = encoder.embed_utterance(mel)
        samples.append((seq, mel, torch.tensor(emb, dtype=torch.float32)))
    return collate_batch(samples)


def train():
    SYNTH_SAVE.parent.mkdir(parents=True, exist_ok=True)

    # Load pretrained encoder (frozen)
    encoder = SpeakerEncoder().to(DEVICE)
    if ENCODER_SAVE.exists():
        encoder.load_state_dict(torch.load(ENCODER_SAVE, map_location=DEVICE))
    encoder.eval()

    model     = Tacotron2().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=SYNTH_LR)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9999)
    mel_loss  = nn.L1Loss()
    writer    = SummaryWriter("runs/synthesizer")

    speaker_index = load_data()
    print(f"[Synthesizer] {len(speaker_index)} speakers. Training on {DEVICE}.")

    model.train()
    for step in tqdm(range(1, SYNTH_MAX_STEPS + 1), unit="step"):
        text_ids, mel_tgt, stop_tgt, spk_embs, text_lens, _ = sample_batch(
            speaker_index, encoder, SYNTH_BATCH_SIZE
        )
        text_ids = text_ids.to(DEVICE)
        mel_tgt  = mel_tgt.to(DEVICE)
        stop_tgt = stop_tgt.to(DEVICE)
        spk_embs = spk_embs.to(DEVICE)
        text_lens = text_lens.to(DEVICE)

        mel_out, mel_post, stop_out, _ = model(
            text_ids, spk_embs, mel_targets=mel_tgt, text_lengths=text_lens
        )

        loss_mel   = mel_loss(mel_out,  mel_tgt)
        loss_post  = mel_loss(mel_post, mel_tgt)
        loss_stop  = nn.BCEWithLogitsLoss()(stop_out, stop_tgt)
        loss       = loss_mel + loss_post + loss_stop

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), SYNTH_GRAD_CLIP)
        optimizer.step()
        scheduler.step()

        if step % LOG_EVERY == 0:
            writer.add_scalar("loss/mel",   loss_mel.item(),  step)
            writer.add_scalar("loss/post",  loss_post.item(), step)
            writer.add_scalar("loss/stop",  loss_stop.item(), step)
            writer.add_scalar("loss/total", loss.item(),      step)
            tqdm.write(f"Step {step:6d} | loss={loss.item():.4f}")

        if step % SAVE_EVERY == 0:
            torch.save(model.state_dict(), SYNTH_SAVE)

    torch.save(model.state_dict(), SYNTH_SAVE)
    print("[✓] Synthesizer training complete.")


if __name__ == "__main__":
    train()
