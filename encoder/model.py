"""
encoder/model.py
Speaker Encoder with GE2E (Generalized End-to-End) loss.
Projects variable-length audio to a fixed 256-d L2-normalized embedding.

Architecture matches CorentinJ/Real-Time-Voice-Cloning exactly so that
pretrained weights can be loaded directly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import ENC_EMBED_DIM, ENC_HIDDEN_DIM, ENC_NUM_LAYERS, ENC_MEL_N_CHANNELS


class SpeakerEncoder(nn.Module):
    """
    LSTM-based speaker encoder (GE2E).
    Input:  (batch, frames, n_mels)  — n_mels = 40 for the pretrained encoder
    Output: (batch, embed_dim) — L2-normalized speaker embedding

    Matches CorentinJ's architecture:
      - 3-layer LSTM (hidden=256)
      - Linear(256 → 256) + ReLU
      - L2 normalization
      - Cosine similarity weight & bias for GE2E loss
    """
    def __init__(
        self,
        input_dim: int = ENC_MEL_N_CHANNELS,  # 40 mel channels
        hidden_dim: int = ENC_HIDDEN_DIM,
        num_layers: int = ENC_NUM_LAYERS,
        embed_dim: int  = ENC_EMBED_DIM,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.linear = nn.Linear(hidden_dim, embed_dim)
        self.relu = nn.ReLU()
        self.embed_dim = embed_dim

        # Cosine similarity scaling (for GE2E loss, kept for weight compat)
        self.similarity_weight = nn.Parameter(torch.tensor([10.0]))
        self.similarity_bias = nn.Parameter(torch.tensor([-5.0]))

    def forward(self, x: torch.Tensor, hidden_init=None) -> torch.Tensor:
        """
        x: (N, T, n_mels)
        returns: (N, embed_dim) normalized embedding
        """
        out, (hidden, cell) = self.lstm(x, hidden_init)

        # Take the hidden state of the LAST layer (matching original)
        embeds_raw = self.relu(self.linear(hidden[-1]))

        # L2-normalize
        embeds = embeds_raw / (torch.norm(embeds_raw, dim=1, keepdim=True) + 1e-5)
        return embeds

    @torch.no_grad()
    def embed_utterance(self, mel: np.ndarray, partial_frames: int = 160, overlap: float = 0.5) -> np.ndarray:
        """
        Compute embedding for a single utterance mel (n_mels, T).
        Splits into overlapping partials, averages, re-normalizes.
        """
        mel = torch.tensor(mel.T, dtype=torch.float32)  # (T, n_mels)
        hop = int(partial_frames * (1 - overlap))

        if mel.shape[0] <= partial_frames:
            partials = mel.unsqueeze(0)  # (1, T, n_mels)
        else:
            starts = range(0, mel.shape[0] - partial_frames + 1, hop)
            partials = torch.stack([mel[s: s + partial_frames] for s in starts])

        device = next(self.parameters()).device
        partials = partials.to(device)
        embs = self.forward(partials)            # (n_partials, embed_dim)
        emb  = embs.mean(dim=0)
        emb  = emb / (torch.norm(emb, dim=0) + 1e-5)
        return emb.cpu().numpy()


class GE2ELoss(nn.Module):
    """
    Generalized End-to-End loss (softmax variant).
    Input shape: (n_speakers, n_utterances, embed_dim)
    """
    def __init__(self, init_w: float = 10.0, init_b: float = -5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        n_spk, n_utt, embed_dim = embeddings.shape

        # Centroid of all utterances per speaker
        centroids_all = embeddings.mean(dim=1)  # (n_spk, embed_dim)

        # Leave-one-out centroid for loss stability
        loss = torch.tensor(0.0, device=embeddings.device)
        for j in range(n_spk):
            for i in range(n_utt):
                # Centroid excluding current utterance
                excl = (centroids_all[j] * n_utt - embeddings[j, i]) / (n_utt - 1)
                excl = F.normalize(excl, p=2, dim=0)

                # Cosine similarity to all speaker centroids
                sims = []
                for k in range(n_spk):
                    if k == j:
                        sims.append(torch.dot(embeddings[j, i], excl))
                    else:
                        sims.append(torch.dot(embeddings[j, i], centroids_all[k]))
                sims = torch.stack(sims)         # (n_spk,)
                sims = self.w * sims + self.b

                loss += F.cross_entropy(sims.unsqueeze(0), torch.tensor([j], device=embeddings.device))

        return loss / (n_spk * n_utt)
