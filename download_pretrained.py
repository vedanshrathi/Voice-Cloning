"""
download_pretrained.py
Downloads pretrained SV2TTS weights from Hugging Face (CorentinJ/SV2TTS).

These are the same weights published by CorentinJ for Real-Time-Voice-Cloning:
  - Encoder:     LSTM speaker encoder (GE2E)
  - Synthesizer: Tacotron (CBHG-based, SV2TTS-conditioned)
  - Vocoder:     WaveRNN

Usage:
    python download_pretrained.py
"""
import requests
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SAVE_DIR = ROOT / "saved_models"

# Hugging Face URLs (more reliable than Google Drive)
# From: https://huggingface.co/CorentinJ/SV2TTS
FILES = {
    "encoder.pt": "https://huggingface.co/CorentinJ/SV2TTS/resolve/main/encoder.pt",
    "synthesizer.pt": "https://huggingface.co/CorentinJ/SV2TTS/resolve/main/synthesizer.pt",
    "vocoder.pt": "https://huggingface.co/CorentinJ/SV2TTS/resolve/main/vocoder.pt",
}


def download_file(url, dest, filename):
    """Download a file with progress display."""
    print("  [v] Downloading %s ..." % filename)
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()

    total = int(response.headers.get('content-length', 0))
    downloaded = 0
    chunk_size = 8192

    with open(dest, 'wb') as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100 // total
                    mb_done = downloaded / 1e6
                    mb_total = total / 1e6
                    sys.stdout.write(
                        "\r      %.1f / %.1f MB  (%d%%)" % (mb_done, mb_total, pct)
                    )
                    sys.stdout.flush()

    print()  # newline after progress
    size_mb = dest.stat().st_size / 1e6
    print("  [OK] %s -> %s  (%.1f MB)" % (filename, dest, size_mb))
    print()


def download_all():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading pretrained SV2TTS models to %s/" % SAVE_DIR)
    print()

    for filename, url in FILES.items():
        dest = SAVE_DIR / filename
        if dest.exists() and dest.stat().st_size > 10000:
            size_mb = dest.stat().st_size / 1e6
            print("  [SKIP] %s already exists (%.1f MB)" % (filename, size_mb))
            continue

        try:
            download_file(url, dest, filename)
        except Exception as e:
            print("  [FAIL] Failed to download %s: %s" % (filename, e), file=sys.stderr)
            print()
            print("  *** MANUAL DOWNLOAD INSTRUCTIONS ***")
            print("  Download from: %s" % url)
            print("  Place in: %s/" % SAVE_DIR)
            sys.exit(1)

    print()
    print("All pretrained models downloaded successfully!")
    print("You can now run:  python clone.py --ref_audio <audio> --text \"Hello\"")


if __name__ == "__main__":
    download_all()
