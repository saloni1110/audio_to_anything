from datasets import load_from_disk
import librosa
from transformers import WhisperProcessor, pipeline
ds = load_from_disk('tiny_dataset')
processor = WhisperProcessor.from_pretrained('openai/whisper-tiny.en')
for i in range(2):
    audio, _ = librosa.load(ds[i]['audio_path'], sr=16000, duration=10)
    print(f'{i}: {len(audio)/16000:.1f}s')
print('✅ READY!')
