"""
Quick smoke test: verify that all 3 pretrained models load and
produce outputs of expected shapes.
"""
import sys
sys.path.insert(0, '.')
import numpy as np
import torch

print("=" * 60)
print("SMOKE TEST: Pretrained SV2TTS Models")
print("=" * 60)

# 1) Encoder
print("\n[1/3] Testing Encoder...")
from encoder.inference import get_encoder
enc = get_encoder()
dummy_mel = np.random.randn(40, 200).astype(np.float32)
emb = enc.embed_utterance(dummy_mel)
assert emb.shape == (256,), f"Expected (256,), got {emb.shape}"
print(f"  OK - embedding shape: {emb.shape}, norm: {np.linalg.norm(emb):.4f}")

# 2) Synthesizer
print("\n[2/3] Testing Synthesizer...")
from synthesizer.inference import get_synthesizer
from synthesizer.utils.text import text_to_sequence
synth = get_synthesizer()
text = "Hello world."
seq = text_to_sequence(text, ['english_cleaners'])
ids = torch.tensor(seq, dtype=torch.long).unsqueeze(0)
emb_t = torch.tensor(emb, dtype=torch.float32).unsqueeze(0)
print(f"  Generating mel for: \"{text}\" ({len(seq)} symbols)...")
with torch.no_grad():
    mel_raw, mel_post, attn = synth.generate(ids, speaker_embedding=emb_t, steps=500)
print(f"  OK - mel shape: {mel_post.shape}")

# 3) Vocoder
print("\n[3/3] Testing Vocoder...")
from vocoder.inference import get_vocoder
voc = get_vocoder()
mel_np = mel_post.squeeze(0).cpu().numpy()
print(f"  Generating audio from mel {mel_np.shape}...")
wav = voc.generate(mel_post)
print(f"  OK - audio length: {len(wav)} samples ({len(wav)/16000:.2f}s)")

print("\n" + "=" * 60)
print("ALL TESTS PASSED!")
print("=" * 60)
