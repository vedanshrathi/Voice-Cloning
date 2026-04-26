<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/XTTS--v2-Coqui_TTS-0ABF53?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Gradio-Web_UI-FF7C00?style=for-the-badge&logo=gradio&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" />
</p>

# 🎙️ Voice Cloning System

> **Zero-shot voice cloning** — upload any audio clip, type any text, and generate studio-quality speech in that voice.  
> Powered by **XTTS-v2** with an 11-stage crystal-clear audio enhancement pipeline.

---

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 🎯 **Zero-Shot Cloning** | Clone any voice from just 5–30 seconds of reference audio — no training required |
| 🔊 **Crystal-Clear Output** | 11-stage post-processing pipeline: noise reduction, EQ, harmonic enhancement, spectral envelope transfer, formant matching, compression, and peak limiting |
| 🌐 **Multilingual Support** | Supports English and Hindi text synthesis with automatic language detection |
| 🏆 **Best-of-N Selection** | Generates 5 candidate outputs and automatically selects the one with highest speaker similarity |
| 🎛️ **Fine-Grained Controls** | Adjustable temperature, top-p, top-k, repetition penalty, noise reduction, compression, and loudness |
| 🖥️ **Web Interface** | Clean Gradio-based UI with real-time audio upload/recording and playback |
| 📊 **Speaker Similarity Scoring** | Neural (ECAPA-TDNN / GE2E) + MFCC cosine similarity scoring on every output |

---

## 🏗️ Architecture

```
Reference Audio (MP3/WAV)
        │
        ▼
┌─────────────────────────┐
│  Reference Enhancement  │  ← 6-stage input cleaning (resample, trim, denoise,
│  (clone.py)             │     de-reverb, normalize, VAD extraction)
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│   XTTS-v2 Synthesis     │  ← Multi-pass Best-of-5 generation with
│   (Coqui TTS)           │     temperature variation & speaker similarity scoring
└──────────┬──────────────┘
           │
           ▼
┌─────────────────────────┐
│  Audio Enhancement      │  ← 11-stage post-processing pipeline
│  (enhance.py)           │     (noise reduction, EQ, harmonic enhance,
│                         │      spectral transfer, formant matching,
│                         │      compression, naturalness, peak limiting)
└──────────┬──────────────┘
           │
           ▼
   Enhanced WAV Output
   (48kHz / 24-bit PCM)
```

### Core Modules

| File | Purpose |
|------|---------|
| `clone.py` | End-to-end cloning pipeline — reference enhancement → XTTS-v2 synthesis → best candidate selection → post-processing |
| `enhance.py` | 11-stage audio enhancement: noise reduction, parametric EQ, harmonic boost, spectral envelope transfer, formant matching, dynamic compression, naturalness tremor, loudness normalization |
| `app.py` | Gradio web interface with advanced controls for all pipeline parameters |
| `config.py` | Centralized configuration for model paths, audio parameters, and training hyperparameters |

### Enhancement Pipeline Stages

```
1.  Load & Resample (48kHz)        7.  Formant Matching (F1/F2/F3)
2.  Silence Trimming               8.  Dynamic Range Compression (4:1)
3.  Spectral Noise Reduction       9.  Naturalness Micro-Tremor
4.  6-Band Parametric EQ          10.  RMS Normalization + Peak Limiting
5.  Harmonic Enhancement          11.  Speaker Similarity Scoring
6.  Spectral Envelope Transfer
```

---

## 📂 Project Structure

```
voice_cloning/
├── app.py                  # Gradio web interface
├── clone.py                # End-to-end voice cloning pipeline
├── enhance.py              # 11-stage audio enhancement engine
├── config.py               # Configuration & hyperparameters
├── requirements.txt        # Python dependencies
├── download_pretrained.py  # Download pretrained model weights
├── download_tts.py         # Download XTTS-v2 model
├── finetune.py             # Fine-tuning utilities
├── test_models.py          # Model testing scripts
│
├── encoder/                # Speaker encoder (GE2E LSTM)
│   ├── model.py
│   ├── train.py
│   └── ...
│
├── synthesizer/            # Tacotron 2 synthesizer
│   ├── inference.py
│   ├── train.py
│   └── ...
│
├── vocoder/                # HiFi-GAN vocoder
│   ├── inference.py
│   ├── train.py
│   └── ...
│
├── data/                   # Dataset utilities & preprocessing
├── output/                 # Generated audio outputs
└── saved_models/           # Pretrained model weights
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11+**
- **CUDA GPU** recommended (CPU works but is ~10x slower)
- **~2GB disk space** for XTTS-v2 model (auto-downloaded on first run)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/vedanshrathi/Voice-Cloning.git
cd Voice-Cloning

# 2. Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Clone a Voice (CLI)

```bash
python clone.py \
  --ref_audio path/to/reference_voice.mp3 \
  --text "Hello, this is a cloned voice speaking." \
  --output output/cloned_speech.wav
```

### Launch Web Interface

```bash
python app.py
# Opens at http://localhost:7860 with a shareable public link
```

---

## ⚙️ CLI Options

```
python clone.py --help
```

| Flag | Default | Description |
|------|---------|-------------|
| `--ref_audio` | *(required)* | Path to reference audio (MP3/WAV/FLAC) |
| `--text` | *(required)* | Text to synthesize |
| `--output` | `output/cloned_output.wav` | Output WAV path |
| `--temperature` | `0.65` | Sampling temperature (lower = cleaner) |
| `--top_p` | `0.90` | Nucleus sampling threshold |
| `--top_k` | `50` | Top-K sampling |
| `--repetition_penalty` | `5.0` | Repetition penalty strength |
| `--no-enhance` | `false` | Skip the enhancement pipeline |
| `--noise-strength` | `0.05` | Noise reduction aggressiveness (0–1) |
| `--jitter` | `0.12` | Naturalness tremor depth (semitones) |
| `--threshold` | `-18.0` | Compressor threshold (dBFS) |
| `--ratio` | `4.0` | Compressor ratio |
| `--loudness` | `-12.0` | Target output loudness (dBFS RMS) |

---

## 🎛️ Web Interface

The Gradio web UI provides an intuitive interface with:

- **🎤 Audio Upload / Microphone Recording** — upload MP3/WAV or record directly
- **📝 Text Input** — enter any English or Hindi text to synthesize
- **🎚️ Advanced TTS Controls** — temperature, top-p, top-k, repetition penalty
- **✨ Enhancement Controls** — noise reduction, compression, naturalness, loudness

> **First run note:** The XTTS-v2 model (~2GB) will be automatically downloaded. Subsequent runs use the cached model.

---

## 🧠 Training from Scratch

For training your own models on custom datasets:

```bash
# 1. Download & preprocess LibriSpeech
python data/download_dataset.py
python data/preprocess.py

# 2. Train Speaker Encoder (~24h on 1× A100)
python encoder/train.py

# 3. Train Synthesizer (~48h on 1× A100)
python synthesizer/train.py

# 4. Train Vocoder (~24h on 1× A100)
python vocoder/train.py
```

### Dataset

**LibriSpeech** `train-clean-100` + `train-clean-360`
- 📦 Source: [openslr.org/12](https://www.openslr.org/12/)
- ⏱️ ~460 hours of clean audiobook speech
- 👥 2,000+ unique speakers
- 🎵 16kHz sample rate

---

## 💡 Tips for Best Quality

| Tip | Details |
|-----|---------|
| 📏 **Reference Length** | Use 5–30 seconds of clear, continuous speech |
| 🔇 **Clean Audio** | Avoid background music, noise, or multiple speakers |
| 🗣️ **Single Speaker** | Reference should contain only one speaker |
| 🌐 **Language** | Best results with English text (trained on LibriSpeech); Hindi also supported |
| ⚡ **GPU** | CUDA GPU strongly recommended for faster generation |
| 🎯 **Enhancement** | Keep enhancement enabled — it dramatically improves output clarity |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **TTS Engine** | [Coqui XTTS-v2](https://github.com/coqui-ai/TTS) — state-of-the-art multilingual voice cloning |
| **Speaker Encoder** | GE2E-trained LSTM (256-d speaker embeddings) |
| **Synthesizer** | Tacotron 2 conditioned on speaker embeddings |
| **Vocoder** | HiFi-GAN for high-fidelity waveform generation |
| **Audio Processing** | librosa, scipy, noisereduce, soundfile |
| **Deep Learning** | PyTorch 2.0+ with CUDA support |
| **Web UI** | Gradio with real-time audio playback |
| **Similarity Scoring** | SpeechBrain ECAPA-TDNN / Resemblyzer GE2E / MFCC cosine fallback |

---

## 📄 License

This project is for **educational and research purposes**.

---

<p align="center">
  Built by <a href="https://github.com/vedanshrathi">vedanshrathi</a>
</p>
