"""
config.py — Central configuration for all modules.

Parameters are aligned with CorentinJ/Real-Time-Voice-Cloning so that
the pretrained weights load correctly.
"""
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
DATA_DIR        = ROOT_DIR / "data" / "librispeech"
PROCESSED_DIR   = ROOT_DIR / "data" / "processed"

ENCODER_SAVE    = ROOT_DIR / "saved_models" / "encoder.pt"
SYNTH_SAVE      = ROOT_DIR / "saved_models" / "synthesizer.pt"
VOCODER_SAVE    = ROOT_DIR / "saved_models" / "vocoder.pt"

OUTPUT_DIR      = ROOT_DIR / "output"

# ─── Audio (shared) ──────────────────────────────────────────────────────────
SAMPLE_RATE         = 16000          # Hz — LibriSpeech standard
N_FFT               = 800
HOP_LENGTH          = 200            # 12.5 ms hop
WIN_LENGTH          = 800            # 50 ms window
N_MELS              = 80             # Synthesizer & vocoder mel channels
FMIN                = 55
FMAX                = 7600
REF_LEVEL_DB        = 20
MIN_LEVEL_DB        = -100
MAX_ABS_VALUE       = 4.0            # Mel normalization range
PREEMPHASIS         = 0.97
PREEMPHASIZE        = True
SYMMETRIC_MELS      = True           # Mel range: [-max_abs_value, max_abs_value]
SIGNAL_NORMALIZATION = True

# FFT bins for linear spectrogram (postnet output)
FFT_BINS            = N_FFT // 2 + 1  # 401

# Silence trimming (VAD)
VAD_WINDOW_MS       = 30             # ms, must be 10/20/30
VAD_AGGRESSIVENESS  = 3              # 0–3, higher = more aggressive

# ─── Speaker Encoder ──────────────────────────────────────────────────────────
# NOTE: the encoder uses its OWN mel settings (40 channels, 25ms/10ms)
ENC_MEL_N_CHANNELS  = 40             # Encoder-specific mel channels
ENC_MEL_WINDOW_MS   = 25             # 25 ms window
ENC_MEL_STEP_MS     = 10             # 10 ms hop

ENC_EMBED_DIM       = 256
ENC_HIDDEN_DIM      = 256
ENC_NUM_LAYERS      = 3
ENC_NUM_SPEAKERS    = 64             # speakers per batch
ENC_UTTERANCES      = 10             # utterances per speaker
ENC_LR              = 1e-4
ENC_PARTIAL_FRAMES  = 160            # ~1.6 s

# ─── Synthesizer (Tacotron — CBHG-based, matching CorentinJ) ─────────────────
SYNTH_EMBED_DIM       = 512          # tts_embed_dims — grapheme embedding
SYNTH_ENCODER_DIM     = 256          # tts_encoder_dims — CBHG output
SYNTH_DECODER_DIM     = 128          # tts_decoder_dims — attention RNN
SYNTH_POSTNET_DIM     = 512          # tts_postnet_dims — postnet CBHG
SYNTH_ENCODER_K       = 5            # Conv bank size in encoder CBHG
SYNTH_LSTM_DIM        = 1024         # tts_lstm_dims — decoder residual LSTMs
SYNTH_POSTNET_K       = 5            # Conv bank size in postnet CBHG
SYNTH_NUM_HIGHWAYS    = 4            # Highway network layers
SYNTH_DROPOUT         = 0.5
SYNTH_STOP_THRESHOLD  = -3.4
SYNTH_NUM_CHARS       = 149          # Cleaner output symbol count

SYNTH_LR            = 1e-3
SYNTH_BATCH_SIZE    = 12
SYNTH_MAX_STEPS     = 640_000
SYNTH_GRAD_CLIP     = 1.0
SYNTH_MAX_MEL_FRAMES = 900

# Speaker embedding size used in synthesizer (= encoder output dim)
SPEAKER_EMBED_SIZE  = 256

# ─── Vocoder (WaveRNN — matching CorentinJ) ──────────────────────────────────
VOC_MODE               = "RAW"       # 'RAW' or 'MOL'
VOC_BITS               = 9
VOC_MU_LAW             = True
VOC_UPSAMPLE_FACTORS   = (5, 5, 8)   # Must factorise HOP_LENGTH (200 = 5*5*8)
VOC_RNN_DIMS           = 512
VOC_FC_DIMS            = 512
VOC_COMPUTE_DIMS       = 128
VOC_RES_OUT_DIMS       = 128
VOC_RES_BLOCKS         = 10
VOC_PAD                = 2

VOC_BATCH_SIZE         = 100
VOC_LR                 = 1e-4
VOC_SEQ_LEN            = HOP_LENGTH * 5  # 1000
VOC_GEN_BATCHED        = True
VOC_TARGET             = 8000
VOC_OVERLAP            = 400
