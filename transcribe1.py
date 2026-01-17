#!/usr/bin/env python3
"""
Enhanced transcription with model switching:
- Base Whisper models (tiny, base, small, medium, large)
- Fine-tuned TED model
- Compatible with audio_to_anything.py pipeline
"""

import whisper
import numpy as np
import librosa
import os
import torch
from pathlib import Path
from typing import Optional, Dict, Union
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# Model paths
FINETUNED_MODEL_DIR = "./models/whisper-small-ted-finetuned"
SAMPLE_RATE = 16000
CHUNK_LENGTH = 30  # seconds for fine-tuned model


def load_audio_pure_python(file_path: str, sr: int = 16000) -> np.ndarray:
    """Load ANY audio file WITHOUT FFmpeg using librosa"""
    print(f"🔊 Loading audio: {file_path}")
    audio, _ = librosa.load(file_path, sr=sr, mono=True)
    print(f"✅ Audio loaded: {len(audio)/sr:.1f} seconds")
    return audio


def transcribe_with_base_whisper(audio: np.ndarray, model_size: str = "tiny") -> str:
    """
    Transcribe using base OpenAI Whisper models.
    
    Args:
        audio: Audio array (16kHz)
        model_size: "tiny", "base", "small", "medium", "large"
    
    Returns:
        Transcription text
    """
    print(f"📥 Loading Whisper {model_size} model...")
    model = whisper.load_model(model_size)
    
    print("🎤 Transcribing with base Whisper...")
    result = model.transcribe(audio, language="en")
    
    return result["text"]


def transcribe_with_finetuned(audio: np.ndarray, model_dir: str = FINETUNED_MODEL_DIR) -> str:
    """
    Transcribe using fine-tuned TED model.
    Automatically chunks long audio into 30-second segments.
    Uses the SAME generation settings as training.
    
    Args:
        audio: Audio array (16kHz)
        model_dir: Path to fine-tuned model
    
    Returns:
        Transcription text (all chunks combined)
    """
    # Check if model exists
    if not Path(model_dir).exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {model_dir}\n"
            f"Please run finetune_whisper_ted.py first!"
        )
    
    print(f"📥 Loading fine-tuned TED model from {model_dir}...")
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(model_dir)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    print(f"✅ Fine-tuned model loaded on {device}")
    
    # Calculate number of chunks
    duration = len(audio) / SAMPLE_RATE
    num_chunks = int(np.ceil(duration / CHUNK_LENGTH))
    
    print(f"🎤 Transcribing with fine-tuned model ({num_chunks} chunks)...")
    
    transcriptions = []
    
    for i in range(num_chunks):
        start_sample = i * CHUNK_LENGTH * SAMPLE_RATE
        end_sample = min((i + 1) * CHUNK_LENGTH * SAMPLE_RATE, len(audio))
        
        chunk = audio[start_sample:end_sample]
        
        # Pad to exactly 30 seconds (SAME as training)
        target_length = CHUNK_LENGTH * SAMPLE_RATE
        if len(chunk) < target_length:
            chunk = np.pad(
                chunk,
                (0, target_length - len(chunk)),
                mode='constant'
            )
        elif len(chunk) > target_length:
            chunk = chunk[:target_length]
        
        chunk = chunk.astype(np.float32)
        
        # Transcribe chunk
        try:
            # Extract features (SAME as training)
            input_features = processor.feature_extractor(
                chunk,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt"
            ).input_features
            
            # Ensure correct shape: (1, 80, 3000)
            if input_features.ndim == 4 and input_features.shape[1] == 1:
                input_features = input_features.squeeze(1)
            
            input_features = input_features.to(device)
            
            # DEBUG: Print shapes
            print(f"  🔍 Input shape: {input_features.shape}")
            
            # Generate with settings matching training
            # Note: max_new_tokens must be <= 446 (448 total - 2 special tokens)
            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    max_new_tokens=400,  # FIXED: Reduced from 448 to avoid overflow
                    do_sample=False,
                    num_beams=1,
                )
                
                # DEBUG: Print generated IDs
                print(f"  🔍 Generated IDs shape: {predicted_ids.shape}")
                print(f"  🔍 First 10 tokens: {predicted_ids[0, :10].tolist()}")
                
                # Decode
                text = processor.batch_decode(
                    predicted_ids,
                    skip_special_tokens=True
                )[0]
            
            # DEBUG: Check if text is empty
            if not text.strip():
                print(f"  ⚠️  WARNING: Empty transcript for chunk {i+1}")
                print(f"      Generated tokens: {predicted_ids[0].tolist()}")
                # Try decoding without skipping special tokens
                text_with_special = processor.batch_decode(
                    predicted_ids,
                    skip_special_tokens=False
                )[0]
                print(f"      With special tokens: '{text_with_special}'")
                
                # If still empty, use placeholder
                if not text.strip():
                    text = ""  # Empty chunk, will be skipped in join
            
            transcriptions.append(text)
            
            # Progress
            start_time = i * CHUNK_LENGTH
            end_time = min((i + 1) * CHUNK_LENGTH, duration)
            preview = text[:80] + "..." if len(text) > 80 else text
            print(f"  ✓ Chunk {i+1}/{num_chunks} [{start_time:.1f}s-{end_time:.1f}s]: '{preview}'")
        
        except Exception as e:
            print(f"  ✗ Chunk {i+1}/{num_chunks} failed: {e}")
            import traceback
            traceback.print_exc()
            transcriptions.append("")
    
    # Combine all chunks (filter out empty ones)
    non_empty = [t for t in transcriptions if t.strip()]
    full_text = " ".join(non_empty)
    
    # Final check
    if not full_text.strip():
        print("⚠️  WARNING: All chunks produced empty transcripts!")
        print("   This suggests a model loading or generation issue.")
        return "[ERROR: Model produced no output]"
    
    return full_text


def transcribe_audio(
    audio_path: str,
    model_type: str = "base_whisper",
    model_size: str = "tiny"
) -> str:
    """
    Main transcription function with model switching.
    Compatible with audio_to_anything.py pipeline.
    
    Args:
        audio_path: Path to audio file
        model_type: "base_whisper" or "finetuned"
        model_size: For base_whisper: "tiny", "base", "small", "medium", "large"
    
    Returns:
        Transcription text (string)
    """
    print(f"\n{'='*60}")
    print(f"🎤 TRANSCRIPTION")
    print(f"{'='*60}")
    print(f"📁 File: {audio_path}")
    
    if model_type == "base_whisper":
        print(f"🤖 Model: Base Whisper ({model_size})")
    elif model_type == "finetuned":
        print(f"🤖 Model: Fine-tuned TED (small.en)")
    
    print(f"{'='*60}\n")
    
    # Load audio
    audio = load_audio_pure_python(audio_path)
    
    # Transcribe based on model type
    try:
        if model_type == "finetuned":
            transcript = transcribe_with_finetuned(audio)
        else:  # base_whisper
            transcript = transcribe_with_base_whisper(audio, model_size)
        
        # Print result
        print("\n" + "="*60)
        print("✅ FULL TRANSCRIPT:")
        print("="*60)
        print(transcript)
        print("="*60 + "\n")
        
        return transcript
    
    except Exception as e:
        print(f"\n❌ Transcription failed: {e}")
        import traceback
        traceback.print_exc()
        raise


def is_finetuned_model_available() -> bool:
    """Check if fine-tuned model exists."""
    return Path(FINETUNED_MODEL_DIR).exists()


def get_available_models() -> Dict[str, list]:
    """
    Get list of available models.
    
    Returns:
        Dict with 'base_whisper' and 'finetuned' model info
    """
    available = {
        'base_whisper': ['tiny', 'base', 'small', 'medium', 'large'],
        'finetuned': {
            'available': is_finetuned_model_available(),
            'path': FINETUNED_MODEL_DIR,
            'name': 'TED Fine-tuned (small.en)'
        }
    }
    
    return available


if __name__ == "__main__":
    import sys
    
    # Default audio file
    audio_file = "1.mp3"
    
    # Parse command line args
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    
    model_type = "base_whisper"
    model_size = "tiny"
    
    if len(sys.argv) > 2:
        model_type = sys.argv[2]
    
    if len(sys.argv) > 3:
        model_size = sys.argv[3]
    
    # Check if file exists
    if not os.path.exists(audio_file):
        print(f"❌ {audio_file} not found!")
        print("\nUsage:")
        print("  python transcribe.py <audio_file> [model_type] [model_size]")
        print("\nExamples:")
        print("  python transcribe.py 1.mp3")
        print("  python transcribe.py 1.mp3 base_whisper small")
        print("  python transcribe.py 1.mp3 finetuned")
        sys.exit(1)
    
    # Run transcription
    transcript = transcribe_audio(audio_file, model_type, model_size)
    print(f"🎉 SUCCESS! Transcript ready ({len(transcript)} chars)")