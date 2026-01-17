from datasets import Dataset
from pathlib import Path
files = list(Path('ted_audio').glob('*.mp3'))[:10]
ds = Dataset.from_dict({
    'audio_path': [str(f) for f in files],
    'text': ['test']*10
})
ds.save_to_disk('tiny_dataset')
print(f'✅ Saved {len(ds)} files!')
