#!/usr/bin/env python3
"""
NUCLEAR DEBUG: Find EXACT bad paths in ted_dataset_hf_perfect
"""

from datasets import load_from_disk
from pathlib import Path

DATASET_DIR = "ted_dataset_hf_perfect"

def main():
    ds = load_from_disk(DATASET_DIR)
    print(f"🔍 Dataset: {len(ds)} examples")
    
    bad_paths = []
    good_paths = []
    
    for i, row in enumerate(ds):
        path = row["audio_path"]
        
        # DEBUG all paths
        exists = Path(path).exists()
        is_mp3 = path.endswith('.mp3')
        has_ted_audio = path.startswith('ted_audio/')
        
        if not (exists and is_mp3 and has_ted_audio):
            bad_paths.append((i, path, exists, is_mp3, has_ted_audio))
        else:
            good_paths.append((i, path))
    
    print(f"\n❌ BAD PATHS ({len(bad_paths)}):")
    for i, path, exists, is_mp3, has_ted in bad_paths[:20]:
        print(f"  {i}: '{path}' → exists:{exists} mp3:{is_mp3} ted_audio:{has_ted}")
    
    print(f"\n✅ GOOD PATHS: {len(good_paths)}")
    if good_paths:
        print(f"  Example: {good_paths[0][1]}")
    
    # Create REALLY clean dataset
    really_good = [ds[i] for i, _ in good_paths]
    from datasets import Dataset
    final_ds = Dataset.from_list(really_good)
    final_ds.save_to_disk("ted_dataset_hf_final")
    print(f"\n💾 SAVED ted_dataset_hf_final: {len(final_ds)}")

if __name__ == "__main__":
    main()
