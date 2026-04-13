"""
data/download_dataset.py
Downloads LibriSpeech train-clean-100 and train-clean-360 from OpenSLR.
"""
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_DIR

MIRRORS = [
    "https://www.openslr.org/resources/12/",
    "https://us.openslr.org/resources/12/",
]

SUBSETS = {
    "train-clean-100": "train-clean-100.tar.gz",
    "train-clean-360": "train-clean-360.tar.gz",   # optional, bigger
    "dev-clean":       "dev-clean.tar.gz",
}

def download_with_progress(url: str, dest: Path):
    """Download file with a simple progress bar."""
    def _progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        pct = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
        bar = "█" * int(pct // 2) + "░" * (50 - int(pct // 2))
        print(f"\r  [{bar}] {pct:.1f}%", end="", flush=True)

    print(f"  Downloading {url} → {dest}")
    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()


def extract(tar_path: Path, dest_dir: Path):
    print(f"  Extracting {tar_path.name} …")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    os.remove(tar_path)
    print(f"  ✓ Extracted and removed archive.")


def main(subsets=("train-clean-100", "dev-clean")):
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for subset in subsets:
        filename = SUBSETS[subset]
        dest_dir = DATA_DIR / subset

        if dest_dir.exists():
            print(f"[SKIP] {subset} already exists at {dest_dir}")
            continue

        tar_path = DATA_DIR / filename
        downloaded = False

        for mirror in MIRRORS:
            url = mirror + filename
            try:
                download_with_progress(url, tar_path)
                downloaded = True
                break
            except Exception as e:
                print(f"  ✗ Mirror failed ({mirror}): {e}")

        if not downloaded:
            print(f"[ERROR] Could not download {subset}. Try manually from https://www.openslr.org/12/")
            continue

        extract(tar_path, DATA_DIR)
        print(f"[✓] {subset} ready at {dest_dir}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--subsets", nargs="+",
        default=["train-clean-100", "dev-clean"],
        choices=list(SUBSETS.keys()),
        help="Which LibriSpeech subsets to download"
    )
    args = parser.parse_args()
    main(args.subsets)
