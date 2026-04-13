# 🎙️ Voice Cloning System (SV2TTS)

Zero-shot voice cloning: provide any MP3 → generate speech in that voice from any text.

## Architecture
- **Speaker Encoder** — GE2E-trained LSTM that extracts a 256-d speaker embedding from audio
- **Synthesizer** — Tacotron 2 conditioned on the speaker embedding → mel spectrogram
- **Vocoder** — HiFi-GAN converts mel spectrogram → waveform

## Dataset
**LibriSpeech** `train-clean-100` + `train-clean-360`  
- Source: https://www.openslr.org/12/  
- ~460 hours, 2,000+ speakers, 16kHz, clean audiobook speech  

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Quick Start (using pretrained weights)

```bash
# Clone a voice from your MP3 and synthesize speech
python clone.py \
  --ref_audio path/to/your_voice.mp3 \
  --text "Hello, this is a cloned voice speaking." \
  --output output/cloned_speech.wav
```

## Training from Scratch

```bash
# 1. Download & preprocess LibriSpeech
python data/download_dataset.py
python data/preprocess.py

# 2. Train Speaker Encoder (~24h on 1x A100)
python encoder/train.py

# 3. Train Synthesizer (~48h on 1x A100)
python synthesizer/train.py

# 4. Train Vocoder (~24h on 1x A100)
python vocoder/train.py
```

## Web UI

```bash
python app.py  # opens at http://localhost:7860
```

## Notes
- For best results, reference audio should be 5–30 seconds of clean speech
- Background noise in the reference MP3 will degrade quality; consider denoising first
- GPU strongly recommended (CUDA); CPU inference is slow (~10x realtime)
