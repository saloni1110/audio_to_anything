#!/usr/bin/env python3
"""
PERFECT MATCH: REAL MP3s + REAL transcripts from JSONs
"""

from datasets import Dataset
from pathlib import Path
import json
import glob

def main():
    # 1. Get ALL real MP3s
    mp3_files = {p.name: str(p) for p in Path("ted_audio").glob("*.mp3")}
    print(f"📁 {len(mp3_files)} real MP3s")
    
    # 2. Load ALL JSON transcripts
    all_transcripts = {}
    json_files = glob.glob("ted_pseudo_labels_batch_*.json")
    for jf in json_files:
        with open(jf, "r") as f:
            for entry in json.load(f):
                filename = Path(entry["path"]).name
                if filename in mp3_files:
                    all_transcripts[filename] = entry["text"]
    
    print(f"📝 {len(all_transcripts)} MP3s with transcripts")
    
    # 3. Perfect dataset
    perfect_data = []
    for filename, audio_path in mp3_files.items():
        if filename in all_transcripts:
            perfect_data.append({
                "audio_path": audio_path,
                "text": all_transcripts[filename]
            })
    
    print(f"✅ MATCHED: {len(perfect_data)}")
    
    ds = Dataset.from_list(perfect_data)
    ds.save_to_disk("ted_dataset_hf_perfect_final")
    
    print(f"💾 ted_dataset_hf_perfect_final: {len(ds)}")
    print(f"📋 Sample: {ds[0]['audio_path']} → {len(ds[0]['text'])} chars")

if __name__ == "__main__":
    main()
