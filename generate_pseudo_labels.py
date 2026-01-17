#!/usr/bin/env python3
"""
Generate pseudo-labels for TED-style audio using your existing transcribe_audio()
- Reads all .mp3 files from ted_audio/
- PROCESSES IN BATCHES OF 200 (Perfect for 1000 files)
- Saves BATCH JSONs + FINAL combined JSON
- Includes debug checks for transcript length and content
"""

import json
from pathlib import Path
import os
import sys

# Ensure we can import transcribe.py from the same folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcribe import transcribe_audio

AUDIO_DIR = Path("ted_audio")              # Your MP3s here
BATCH_SIZE = 200                           # Batch size
OUT_JSON = Path("ted_pseudo_labels.json")  # Final combined output

# Toggle this to True when you want to only test a few files
DEBUG_LIMIT_FILES = False              # Set True to only process first N files
DEBUG_N_FILES = 3                      # How many files when debugging


def process_batch(audio_files_batch, batch_num):
    """Process one batch → Save batch JSON, with debug checks."""
    print(f"\n🔄 === BATCH {batch_num} ({len(audio_files_batch)} files) ===")

    batch_data = []
    for i, f in enumerate(audio_files_batch, 1):
        print(f"\n  [{i:3d}/{len(audio_files_batch):3d}] {f.name}")
        print(f"  -> full path: {f.resolve()}")

        # Call your existing Whisper + librosa pipeline
        text = transcribe_audio(str(f))

        # 🔍 DEBUG CHECKS: length + start/end sample
        length = len(text)
        print(f"  -> transcript length: {length} chars")
        print(f"  -> first 120 chars: {repr(text[:120])}")
        print(f"  -> last 120 chars:  {repr(text[-120:])}")

        batch_data.append({
            "path": str(f),
            "text": text,
        })

    # Save individual batch
    batch_file = Path(f"ted_pseudo_labels_batch_{batch_num:02d}.json")
    with batch_file.open("w", encoding="utf-8") as fp:
        json.dump(batch_data, fp, indent=2, ensure_ascii=False)

    print(f"\n  ✅ Batch {batch_num} COMPLETE → {batch_file}")
    print(f"  📏 Example in JSON: first entry length = {len(batch_data[0]['text'])} chars")
    return batch_data


def main():
    print("🚀 TED Pseudo-Label Generator (Batch Mode)")
    print(f"📦 Batch size: {BATCH_SIZE} files")

    if not AUDIO_DIR.exists():
        print(f"❌ {AUDIO_DIR} folder missing. Create it and add .mp3 files.")
        return

    audio_files = sorted(AUDIO_DIR.glob("*.mp3"))
    if not audio_files:
        print(f"❌ No MP3 files in {AUDIO_DIR}/")
        return

    # Optional: debug only a few files
    if DEBUG_LIMIT_FILES:
        print(f"🧪 DEBUG MODE: only processing first {DEBUG_N_FILES} files")
        audio_files = audio_files[:DEBUG_N_FILES]

    total_files = len(audio_files)
    print(f"✅ Found {total_files} audio files")
    print(f"📊 Batches needed: {(total_files + BATCH_SIZE - 1) // BATCH_SIZE}")

    all_data = []

    # Process in batches
    for start_idx in range(0, total_files, BATCH_SIZE):
        end_idx = min(start_idx + BATCH_SIZE, total_files)
        batch_num = (start_idx // BATCH_SIZE) + 1
        batch_files = audio_files[start_idx:end_idx]

        print(f"\n=== Processing files {start_idx+1} to {end_idx} of {total_files} ===")
        batch_data = process_batch(batch_files, batch_num)
        all_data.extend(batch_data)

        # Progress update
        progress = (len(all_data) / total_files) * 100
        print(f"\n📈 Progress: {progress:.1f}% ({len(all_data)}/{total_files})")

        # If in debug mode, stop after first batch
        if DEBUG_LIMIT_FILES:
            print("\n🧪 DEBUG MODE: stopping after first batch.")
            break

    # Save FINAL combined JSON (for training)
    with OUT_JSON.open("w", encoding="utf-8") as fp:
        json.dump(all_data, fp, indent=2, ensure_ascii=False)

    print(f"\n🎉 ALL COMPLETE!")
    print(f"📊 Total: {len(all_data):,} pseudo-labels generated")
    print(f"💾 Final file: {OUT_JSON}")
    if not DEBUG_LIMIT_FILES:
        print("📁 Batch files: ted_pseudo_labels_batch_01.json, 02, ...")


if __name__ == "__main__":
    print("Starting generate_pseudo_labels.py")
    main()
