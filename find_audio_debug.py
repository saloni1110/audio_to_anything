#!/usr/bin/env python3
"""
DEBUG: Find ALL audio files + check dataset paths
"""

from pathlib import Path
import glob
from datasets import load_from_disk

print("🔍 FINDING ALL AUDIO FILES...")
audio_files = []
for ext in ['*.mp3', '*.wav', '*.m4a', '*.flac']:
    audio_files.extend(glob.glob(f"**/{ext}", recursive=True))
    audio_files.extend(glob.glob(f"**/**/{ext}", recursive=True))

print(f"📁 Found {len(audio_files)} audio files:")
for f in audio_files[:10]:
    print(f"  {f}")
print("  ...")

print("\n🔍 CHECKING DATASET PATHS...")
try:
    ds = load_from_disk("ted_dataset_hf_clean")
    print(f"📊 Dataset: {len(ds)} examples")
    print("📋 First 5 dataset paths:")
    for i in range(min(5, len(ds))):
        path = ds[i]["audio_path"]
        exists = Path(path).exists()
        print(f"  {i}: '{path}' → {'✅' if exists else '❌'}")
        
    print("\n💡 SUGGESTED AUDIO_ROOT:")
    common_prefix = Path(audio_files[0]).parent if audio_files else Path(".")
    print(f"  AUDIO_ROOT = '{common_prefix}'")
    
except Exception as e:
    print(f"❌ Dataset error: {e}")

print("\n🎯 NEXT: Run 'find_audio_debug.py'")
