import os
import argparse
from pathlib import Path

# Provide a robust fine-tuning scaffold for XTTS-v2
# This script sets up the dataset formatting and invokes the TTS trainer
# Note: Requires a dataset folder with either pre-formatted LJS metadata, 
# or a folder of raw audio to be automatically transcribed via Whisper.

def prepare_dataset_with_whisper(raw_audio_dir, output_dir, language="en"):
    """
    Given a folder of audio files, slices them by silence and runs Whisper
    to generate the ground-truth transcripts needed for XTTS-v2 fine-tuning.
    """
    import librosa
    import soundfile as sf
    import whisper
    import numpy as np
    from tqdm import tqdm

    out_dir = Path(output_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = out_dir / "metadata.csv"

    print(f"Loading Whisper model (base) for language: {language}...")
    model = whisper.load_model("base")

    lines = []
    chunk_idx = 0
    raw_files = list(Path(raw_audio_dir).glob("*.wav"))

    if not raw_files:
        raise ValueError(f"No .wav files found in {raw_audio_dir}")

    for audio_file in tqdm(raw_files, desc="Processing Audio Files"):
        y, sr = librosa.load(audio_file, sr=24000)
        
        # Split on silences
        intervals = librosa.effects.split(y, top_db=35, frame_length=2048, hop_length=512)
        
        for start, end in intervals:
            chunk = y[start:end]
            duration = len(chunk) / sr
            
            # Skip chunks too short or too long
            if duration < 2.0 or duration > 15.0:
                continue
                
            chunk_name = f"chunk_{chunk_idx:05d}.wav"
            chunk_path = wavs_dir / chunk_name
            
            # Save chunk
            sf.write(str(chunk_path), chunk, sr)
            
            # Transcribe
            result = model.transcribe(str(chunk_path), language=language, fp16=False)
            text = result["text"].strip().replace("|", "")
            
            if len(text) > 5:
                # LJSpeech format: ID|Transcription|Normalized Transcription
                lines.append(f"{chunk_name.replace('.wav', '')}|{text}|{text}")
                chunk_idx += 1

    with open(metadata_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
        
    print(f"\nDataset prepared successfully! {chunk_idx} valid chunks created.")
    print(f"Metadata saved to: {metadata_path}")
    return str(out_dir)


def run_finetuning(dataset_path, output_path, epochs=10, batch_size=2):
    try:
        from TTS.trainer import Trainer, TrainingArgs
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts
        from TTS.config.shared_configs import BaseDatasetConfig
    except ImportError:
        print("[Error] Coqui TTS is not installed. Please `pip install TTS` first.")
        return

    print("\n" + "="*50)
    print("🚀 INITIALIZING XTTS-V2 FINE-TUNING")
    print("="*50)
    
    # 1. Dataset Config (LJS format)
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        meta_file_train="metadata.csv",
        path=dataset_path
    )
    
    # 2. Model Config
    config = XttsConfig()
    config.load_json("tts_models/multilingual/multi-dataset/xtts_v2/config.json")
    
    # Fine-tuning specific overrides
    config.batch_size = batch_size
    config.eval_batch_size = batch_size
    config.num_loader_workers = 4
    config.num_eval_loader_workers = 4
    config.run_eval = True
    config.test_delay_epochs = -1
    config.epochs = epochs
    config.print_step = 50
    # Freeze core components to speed up speaker adoption
    config.model_args.freeze_dvae = True
    config.model_args.freeze_prenet = False
    
    # 3. Initialize Model
    model = Xtts.init_from_config(config)
    model.load_checkpoint(
        config,
        checkpoint_dir="tts_models/multilingual/multi-dataset/xtts_v2/",
        eval=False
    )
    
    # 4. Initialize Trainer
    trainer = Trainer(
        TrainingArgs(),
        config,
        output_path,
        model=model,
        train_samples=dataset_config,
    )
    
    print("\nStarting training loop...")
    trainer.fit()
    print("\nFinished training! Checkpoints saved to:", output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XTTS-v2 Auto Fine-Tuning Pipeline")
    parser.add_argument("--mode", type=str, choices=["prep", "train", "all"], default="all",
                        help="prep: Build dataset from raw audio. train: Run trainer. all: Do both.")
    parser.add_argument("--raw_audio", type=str, default="raw_audio", 
                        help="Folder containing raw .wav files for speaker")
    parser.add_argument("--dataset", type=str, default="dataset", 
                        help="LJSpeech-formatted dataset folder (input for train, output for prep)")
    parser.add_argument("--out", type=str, default="finetune_output", 
                        help="Output directory for model checkpoints")
    parser.add_argument("--lang", type=str, default="en", help="Language code (en, hi, etc)")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=2, help="Batch size (lower for low VRAM)")
    args = parser.parse_args()
    
    if args.mode in ["prep", "all"]:
        if not os.path.exists(args.raw_audio):
            print(f"Error: Raw audio folder '{args.raw_audio}' not found.")
            exit(1)
        args.dataset = prepare_dataset_with_whisper(args.raw_audio, args.dataset, args.lang)
        
    if args.mode in ["train", "all"]:
        if not os.path.exists(os.path.join(args.dataset, "metadata.csv")):
            print(f"Error: metadata.csv not found in {args.dataset}. Did you run prep mode?")
            exit(1)
        run_finetuning(args.dataset, args.out, epochs=args.epochs, batch_size=args.batch)
