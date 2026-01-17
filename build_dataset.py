#!/usr/bin/env python3
"""
Build HF Dataset from batch JSONs - WITH AUDIO CHUNKING
Splits long TED talks into 30-second chunks with aligned text segments

KEY CHANGES:
- Chunks audio into 30-second segments
- Estimates text alignment based on audio duration
- Creates multiple training examples from each TED talk
"""

from datasets import Dataset
from pathlib import Path
import json
import glob
from typing import List, Dict, Tuple
import sys
import librosa
import numpy as np

AUDIO_ROOT = Path(".")
OUT_DIR = Path("ted_dataset_hf")

# Chunking parameters
CHUNK_LENGTH_SEC = 30  # Split into 30-second chunks
SAMPLE_RATE = 16000
MIN_TEXT_LENGTH = 50  # Minimum characters per chunk
MAX_TEXT_LENGTH = 1000  # Maximum characters per chunk (reasonable for 30 sec)


def get_audio_duration(audio_path: Path) -> float:
    """Get duration of audio file in seconds."""
    try:
        duration = librosa.get_duration(path=str(audio_path))
        return duration
    except Exception as e:
        print(f"⚠️  Error getting duration for {audio_path}: {e}")
        return 0.0


def split_text_by_time(text: str, duration: float, chunk_duration: float) -> List[str]:
    """
    Split text into chunks proportional to audio duration.
    Simple approach: split by character count proportional to time.
    """
    if duration <= 0:
        return []
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    num_chunks = int(np.ceil(duration / chunk_duration))
    chars_per_chunk = len(text) / num_chunks
    
    chunks = []
    words = text.split()
    current_chunk = []
    current_length = 0
    target_length = chars_per_chunk
    
    for word in words:
        current_chunk.append(word)
        current_length += len(word) + 1  # +1 for space
        
        # If we've reached target length, start new chunk
        if current_length >= target_length and len(chunks) < num_chunks - 1:
            chunk_text = ' '.join(current_chunk)
            if len(chunk_text) >= MIN_TEXT_LENGTH:
                chunks.append(chunk_text)
            current_chunk = []
            current_length = 0
            target_length = chars_per_chunk
    
    # Add remaining words as last chunk
    if current_chunk:
        chunk_text = ' '.join(current_chunk)
        if len(chunk_text) >= MIN_TEXT_LENGTH:
            chunks.append(chunk_text)
    
    # Ensure we have the right number of chunks
    while len(chunks) < num_chunks and chunks:
        # If fewer chunks than expected, duplicate the last one
        chunks.append(chunks[-1])
    
    return chunks[:num_chunks]  # Trim if we have too many


def create_chunked_entries(entries: List[Dict], audio_root: Path) -> List[Dict]:
    """
    Convert full TED talks into 30-second chunks with aligned text.
    Returns list of chunked entries ready for training.
    """
    chunked_entries = []
    skipped_count = 0
    
    print("\n🔪 Chunking long TED talks into 30-second segments...")
    
    for i, entry in enumerate(entries):
        if (i + 1) % 10 == 0:
            print(f"  Processing {i + 1}/{len(entries)}...", end="\r")
        
        audio_path = audio_root / entry["path"]
        
        # Validate audio file exists
        if not audio_path.exists():
            skipped_count += 1
            continue
        
        # Get audio duration
        duration = get_audio_duration(audio_path)
        if duration <= 0:
            skipped_count += 1
            continue
        
        # Split text into chunks
        text_chunks = split_text_by_time(entry["text"], duration, CHUNK_LENGTH_SEC)
        
        if not text_chunks:
            skipped_count += 1
            continue
        
        # Create chunked entries
        num_chunks = len(text_chunks)
        for chunk_idx, text_chunk in enumerate(text_chunks):
            # Skip chunks that are too short or too long
            if len(text_chunk) < MIN_TEXT_LENGTH or len(text_chunk) > MAX_TEXT_LENGTH:
                continue
            
            # Create chunk metadata
            chunk_entry = {
                "audio_path": entry["path"],
                "text": text_chunk,
                "chunk_index": chunk_idx,
                "total_chunks": num_chunks,
                "start_time": chunk_idx * CHUNK_LENGTH_SEC,
                "end_time": min((chunk_idx + 1) * CHUNK_LENGTH_SEC, duration),
                "duration": duration
            }
            
            chunked_entries.append(chunk_entry)
    
    print(f"  Processing {len(entries)}/{len(entries)}... Done!")
    print(f"✅ Created {len(chunked_entries)} training chunks from {len(entries)} talks")
    print(f"⏭️  Skipped {skipped_count} invalid talks")
    
    return chunked_entries


def validate_entry(entry: Dict, audio_root: Path) -> Tuple[bool, str]:
    """Validate a single dataset entry."""
    if "path" not in entry or "text" not in entry:
        return False, "Missing 'path' or 'text' key"
    
    if not isinstance(entry["path"], str) or not isinstance(entry["text"], str):
        return False, "Path or text not string"
    
    audio_path = audio_root / entry["path"]
    if not audio_path.exists():
        return False, f"Audio file not found: {audio_path}"
    
    if audio_path.suffix.lower() not in ['.mp3', '.wav', '.flac', '.m4a']:
        return False, f"Unsupported format: {audio_path.suffix}"
    
    text_len = len(entry["text"].strip())
    if text_len < 100:  # Very short talks probably errors
        return False, f"Text too short: {text_len} chars"
    
    return True, ""


def load_batch_files() -> List[Dict]:
    """Load all batch JSON files."""
    json_files = sorted(glob.glob("ted_pseudo_labels_batch_*.json"))
    
    if not json_files:
        print("❌ No ted_pseudo_labels_batch_*.json files found!")
        return []
    
    print(f"📁 Found {len(json_files)} batch files:")
    for jf in json_files:
        print(f"  📄 {jf}")
    
    all_entries = []
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as fp:
                batch_entries = json.load(fp)
            
            if not isinstance(batch_entries, list):
                print(f"⚠️  {jf} not a list, skipping")
                continue
            
            print(f"  → Loaded {len(batch_entries)} entries from {jf}")
            all_entries.extend(batch_entries)
        except Exception as e:
            print(f"❌ Error loading {jf}: {e}")
            continue
    
    return all_entries


def deduplicate_entries(entries: List[Dict]) -> List[Dict]:
    """Remove duplicates by audio path."""
    seen_paths = set()
    unique_entries = []
    duplicates = 0
    
    for entry in entries:
        path = entry.get("path")
        if path and path not in seen_paths:
            seen_paths.add(path)
            unique_entries.append(entry)
        else:
            duplicates += 1
    
    if duplicates > 0:
        print(f"🔄 Removed {duplicates} duplicate entries")
    
    return unique_entries


def validate_entries(entries: List[Dict], audio_root: Path) -> Tuple[List[Dict], Dict]:
    """Validate all entries."""
    valid_entries = []
    stats = {
        "total": len(entries),
        "valid": 0,
        "invalid_reasons": {}
    }
    
    print("\n🔍 Validating entries...")
    
    for i, entry in enumerate(entries):
        if (i + 1) % 50 == 0:
            print(f"  Validated {i + 1}/{len(entries)}...", end="\r")
        
        is_valid, reason = validate_entry(entry, audio_root)
        
        if is_valid:
            valid_entries.append(entry)
            stats["valid"] += 1
        else:
            stats["invalid_reasons"][reason] = stats["invalid_reasons"].get(reason, 0) + 1
    
    print(f"  Validated {len(entries)}/{len(entries)}... Done!")
    
    return valid_entries, stats


def print_statistics(chunked_entries: List[Dict]):
    """Print dataset statistics."""
    print("\n" + "="*70)
    print("📊 CHUNKED DATASET STATISTICS")
    print("="*70)
    print(f"Total training chunks:    {len(chunked_entries)}")
    
    if chunked_entries:
        text_lengths = [len(e['text']) for e in chunked_entries]
        durations = [e['end_time'] - e['start_time'] for e in chunked_entries]
        
        print(f"\n📝 Text length per chunk:")
        print(f"  • Min:     {min(text_lengths)} chars")
        print(f"  • Max:     {max(text_lengths)} chars")
        print(f"  • Average: {sum(text_lengths)/len(text_lengths):.0f} chars")
        print(f"  • Median:  {sorted(text_lengths)[len(text_lengths)//2]} chars")
        
        print(f"\n⏱️  Chunk duration:")
        print(f"  • Min:     {min(durations):.1f} sec")
        print(f"  • Max:     {max(durations):.1f} sec")
        print(f"  • Average: {sum(durations)/len(durations):.1f} sec")
        
        # Count unique talks
        unique_talks = len(set(e['audio_path'] for e in chunked_entries))
        print(f"\n🎤 Unique TED talks: {unique_talks}")
        print(f"📊 Avg chunks per talk: {len(chunked_entries)/unique_talks:.1f}")
    
    print("="*70)


def main():
    print("🚀 Building CHUNKED TED Dataset for Whisper Fine-tuning")
    print(f"📁 Working directory: {Path.cwd()}")
    print(f"📁 Audio root: {AUDIO_ROOT}")
    print(f"💾 Output directory: {OUT_DIR}")
    print(f"⏱️  Chunk length: {CHUNK_LENGTH_SEC} seconds\n")
    
    # 1) Load batch files
    entries = load_batch_files()
    if not entries:
        print("❌ No entries loaded. Exiting.")
        sys.exit(1)
    
    print(f"\n📊 Total raw entries: {len(entries)}")
    
    # 2) Deduplicate
    entries = deduplicate_entries(entries)
    print(f"✅ Unique audio paths: {len(entries)}")
    
    # 3) Validate (basic checks only - we'll chunk next)
    valid_entries, stats = validate_entries(entries, AUDIO_ROOT)
    
    if not valid_entries:
        print("\n❌ No valid entries!")
        sys.exit(1)
    
    print(f"✅ Valid TED talks: {len(valid_entries)}")
    if stats["invalid_reasons"]:
        print("\n⚠️  Skipped:")
        for reason, count in list(stats["invalid_reasons"].items())[:5]:
            print(f"  • {reason}: {count}")
    
    # 4) Chunk audio and text
    chunked_entries = create_chunked_entries(valid_entries, AUDIO_ROOT)
    
    if not chunked_entries:
        print("\n❌ No chunks created!")
        sys.exit(1)
    
    # 5) Print statistics
    print_statistics(chunked_entries)
    
    # 6) Create dataset (simplified schema without chunk metadata for now)
    audio_paths = [e["audio_path"] for e in chunked_entries]
    texts = [e["text"] for e in chunked_entries]
    chunk_indices = [e["chunk_index"] for e in chunked_entries]
    start_times = [e["start_time"] for e in chunked_entries]
    end_times = [e["end_time"] for e in chunked_entries]
    
    ds = Dataset.from_dict({
        "audio_path": audio_paths,
        "text": texts,
        "chunk_index": chunk_indices,
        "start_time": start_times,
        "end_time": end_times,
    })
    
    # 7) Save to disk
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(OUT_DIR))
    
    print(f"\n✅ SUCCESS!")
    print(f"💾 Dataset saved to: {OUT_DIR}")
    print(f"📊 Total examples: {len(ds)}")
    print(f"📋 Columns: {list(ds.column_names)}")
    
    # 8) Show samples
    print(f"\n📝 Sample chunks:")
    for i in range(min(3, len(ds))):
        print(f"\n  Chunk {i}:")
        print(f"    audio: {ds[i]['audio_path']}")
        print(f"    time: {ds[i]['start_time']:.1f}s - {ds[i]['end_time']:.1f}s")
        print(f"    text: {ds[i]['text'][:80]}...")
    
    print(f"\n🎯 Next step: Run finetune_whisper_ted.py")


if __name__ == "__main__":
    main()