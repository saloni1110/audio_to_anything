#!/usr/bin/env python3
"""
Fine-tune Whisper-small.en on CHUNKED TED dataset
Handles 30-second audio chunks with aligned text segments

KEY CHANGES:
- Loads audio chunks from specific time ranges
- Handles chunk metadata (start_time, end_time)
- Properly extracts 30-second segments from full talks
"""

import re
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Union
from pathlib import Path

import librosa
import numpy as np
import torch
from datasets import load_from_disk
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
import evaluate

# ============================================================================
# CONFIGURATION
# ============================================================================
DATASET_DIR = "ted_dataset_hf"
MODEL_NAME = "openai/whisper-small.en"
OUT_DIR = "./models/whisper-small-ted-finetuned"

# Training hyperparameters
BATCH_SIZE = 4
GRADIENT_ACCUM_STEPS = 4
LEARNING_RATE = 1e-4
NUM_EPOCHS = 5
WARMUP_STEPS = 100
MAX_AUDIO_LENGTH = 30  # seconds
MAX_LABEL_LENGTH = 448

# Dataset split
TEST_SIZE = 0.1
RANDOM_SEED = 42

# ============================================================================
# GLOBALS
# ============================================================================
processor: WhisperProcessor = None
model: WhisperForConditionalGeneration = None
wer_metric = None


# ============================================================================
# TEXT NORMALIZATION
# ============================================================================
def normalize_ted_text(text: str) -> str:
    """TED-specific text normalization."""
    if not text:
        return ""
    
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)  # Remove [applause], etc.
    text = re.sub(r"[^a-z0-9\s\.\,\!\?]", " ", text)
    text = re.sub(r"\s+", " ", text)
    
    return text.strip()


# ============================================================================
# AUDIO LOADING WITH CHUNKING
# ============================================================================
def load_audio_chunk(audio_path: str, start_time: float = 0.0, 
                     end_time: float = 30.0, target_sr: int = 16000) -> np.ndarray:
    """
    Load a specific time chunk from audio file.
    
    Args:
        audio_path: Path to audio file
        start_time: Start time in seconds
        end_time: End time in seconds
        target_sr: Target sample rate
    
    Returns:
        Audio array of exactly 30 seconds (480,000 samples at 16kHz)
    """
    target_length = MAX_AUDIO_LENGTH * target_sr  # 480,000 samples
    
    try:
        full_path = Path.cwd() / audio_path
        
        if not full_path.exists():
            print(f"⚠️  File not found: {full_path}")
            return np.zeros(target_length, dtype=np.float32)
        
        # Load full audio
        audio, sr = librosa.load(str(full_path), sr=target_sr, mono=True)
        
        # Calculate sample indices
        start_sample = int(start_time * target_sr)
        end_sample = int(end_time * target_sr)
        
        # Extract chunk
        if start_sample < len(audio):
            audio_chunk = audio[start_sample:end_sample]
        else:
            audio_chunk = np.array([], dtype=np.float32)
        
        # Pad or truncate to exactly target_length
        if len(audio_chunk) > target_length:
            audio_chunk = audio_chunk[:target_length]
        elif len(audio_chunk) < target_length:
            audio_chunk = np.pad(
                audio_chunk, 
                (0, target_length - len(audio_chunk)), 
                mode="constant"
            )
        
        return audio_chunk.astype(np.float32)
        
    except Exception as e:
        print(f"⚠️  Error loading chunk {audio_path} [{start_time:.1f}s-{end_time:.1f}s]: {e}")
        return np.zeros(target_length, dtype=np.float32)


# ============================================================================
# DATA PREPROCESSING
# ============================================================================
def prepare_dataset(batch):
    """
    Preprocess batch: load audio chunks → mel spectrograms + tokenize text.
    """
    audio_paths = batch["audio_path"]
    if isinstance(audio_paths, str):
        audio_paths = [audio_paths]
    
    texts = batch["text"]
    if isinstance(texts, str):
        texts = [texts]
    
    # Get chunk timing info (if available)
    has_timing = "start_time" in batch and "end_time" in batch
    if has_timing:
        start_times = batch["start_time"]
        end_times = batch["end_time"]
        if isinstance(start_times, (int, float)):
            start_times = [start_times]
            end_times = [end_times]
    else:
        # Default: use first 30 seconds
        start_times = [0.0] * len(audio_paths)
        end_times = [30.0] * len(audio_paths)
    
    # Load audio chunks
    audio_arrays = []
    valid_count = 0
    
    for audio_path, start_t, end_t in zip(audio_paths, start_times, end_times):
        if not isinstance(audio_path, str):
            print(f"⏭️  Skipping non-string audio_path: {audio_path}")
            audio_arrays.append(np.zeros(MAX_AUDIO_LENGTH * 16000, dtype=np.float32))
            continue
        
        audio = load_audio_chunk(audio_path, start_t, end_t, target_sr=16000)
        audio_arrays.append(audio)
        
        # Check if loaded successfully (not all zeros)
        if np.any(audio != 0):
            valid_count += 1
    
    # Extract mel spectrograms
    try:
        feats = processor.feature_extractor(
            audio_arrays,
            sampling_rate=16000,
            padding=True,
            return_tensors="pt",
        )
        input_features = feats.input_features
        
        # Ensure shape is (B, 80, T)
        if input_features.ndim == 4 and input_features.shape[1] == 1:
            input_features = input_features.squeeze(1)
        
        batch["input_features"] = input_features
    except Exception as e:
        print(f"⚠️  Feature extraction error: {e}")
        batch["input_features"] = torch.zeros((len(audio_arrays), 80, 3000))
    
    # Tokenize text
    normalized_texts = [normalize_ted_text(t) for t in texts]
    
    try:
        # Tokenize WITHOUT return_tensors to avoid dimension issues
        tokenized = processor.tokenizer(
            normalized_texts,
            padding=False,
            truncation=True,
            max_length=MAX_LABEL_LENGTH,
        )
        
        # Extract input_ids as list (not tensors yet)
        # The collator will handle tensor conversion and padding
        batch["labels"] = tokenized["input_ids"]
        
    except Exception as e:
        print(f"⚠️  Tokenization error: {e}")
        # Return list of lists for compatibility with collator
        batch["labels"] = [[0] for _ in texts]
    
    return batch


# ============================================================================
# DATA COLLATOR
# ============================================================================
@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    """Custom collator for Whisper ASR."""
    processor: Any

    def __call__(
        self, features: List[Dict[str, Union[List[int], torch.Tensor]]]
    ) -> Dict[str, torch.Tensor]:
        
        # Pad input features
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(
            input_features,
            return_tensors="pt",
        )
        
        # Ensure (B, 80, T) shape
        input_feats = batch["input_features"]
        if input_feats.ndim == 4 and input_feats.shape[1] == 1:
            input_feats = input_feats.squeeze(1)
        batch["input_features"] = input_feats
        
        # Pad labels - handle both list and tensor formats
        label_features = []
        for f in features:
            labels = f["labels"]
            # Convert to list if it's a tensor
            if isinstance(labels, torch.Tensor):
                labels = labels.tolist()
            # Ensure it's a flat list
            if isinstance(labels, list) and len(labels) > 0:
                if isinstance(labels[0], list):
                    # If nested, take first element
                    labels = labels[0]
            label_features.append({"input_ids": labels})
        
        labels_batch = self.processor.tokenizer.pad(
            label_features,
            padding=True,
            return_tensors="pt",
        )
        
        labels = labels_batch["input_ids"]
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        batch["labels"] = labels
        return batch


# ============================================================================
# CUSTOM TRAINER
# ============================================================================
class WhisperTrainer(Trainer):
    """Custom Trainer for Whisper."""
    
    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        """Override to pass only required inputs."""
        clean_inputs = {}
        if "input_features" in inputs:
            clean_inputs["input_features"] = inputs["input_features"]
        if "labels" in inputs:
            clean_inputs["labels"] = inputs["labels"]
        
        outputs = model(**clean_inputs)
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]
        
        return (loss, outputs) if return_outputs else loss


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================
def main():
    global processor, model, wer_metric
    
    print("="*70)
    print("🎯 WHISPER FINE-TUNING FOR TED TALKS (CHUNKED)")
    print("="*70)
    print(f"📁 Dataset: {DATASET_DIR}")
    print(f"🤖 Base model: {MODEL_NAME}")
    print(f"💾 Output: {OUT_DIR}")
    print(f"🎛️  Batch size: {BATCH_SIZE} × {GRADIENT_ACCUM_STEPS} = {BATCH_SIZE * GRADIENT_ACCUM_STEPS}")
    print(f"📚 Epochs: {NUM_EPOCHS}")
    print(f"⚡ Learning rate: {LEARNING_RATE}")
    print("="*70 + "\n")
    
    # 1) Load dataset
    print("📥 Loading chunked TED dataset...")
    if not Path(DATASET_DIR).exists():
        print(f"❌ Dataset not found: {DATASET_DIR}")
        print("🔧 Run build_dataset.py first!")
        return
    
    try:
        ds = load_from_disk(DATASET_DIR)
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return
    
    if len(ds) == 0:
        print("❌ Empty dataset!")
        return
    
    print(f"✅ Loaded {len(ds)} training chunks")
    print(f"📋 Columns: {ds.column_names}")
    
    # Check if dataset has chunking info
    has_chunking = "start_time" in ds.column_names and "end_time" in ds.column_names
    if has_chunking:
        print("✅ Dataset contains chunk timing information")
    else:
        print("⚠️  Dataset missing chunk timing - will use first 30 seconds")
    
    # 2) Split dataset
    print(f"\n🔀 Splitting dataset (test_size={TEST_SIZE})...")
    ds = ds.train_test_split(test_size=TEST_SIZE, seed=RANDOM_SEED)
    print(f"✅ Train: {len(ds['train'])} | Test: {len(ds['test'])}")
    
    # 3) Filter valid examples
    def is_valid_example(example):
        """Check if audio path is valid."""
        p = example["audio_path"]
        if not isinstance(p, str):
            return False
        full_path = Path.cwd() / p
        return full_path.exists() and full_path.suffix.lower() in ['.mp3', '.wav', '.flac', '.m4a']
    
    print("\n🧹 Filtering invalid audio paths...")
    ds["train"] = ds["train"].filter(is_valid_example)
    ds["test"] = ds["test"].filter(is_valid_example)
    print(f"✅ After filter - Train: {len(ds['train'])} | Test: {len(ds['test'])}")
    
    if len(ds["train"]) == 0:
        print("❌ No valid training examples!")
        return
    
    # 4) Load model and processor
    print(f"\n🔄 Loading {MODEL_NAME}...")
    try:
        processor = WhisperProcessor.from_pretrained(MODEL_NAME)
        model = WhisperForConditionalGeneration.from_pretrained(
            MODEL_NAME,
            low_cpu_mem_usage=True,
            use_cache=False,
        )
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Force eager attention
    if hasattr(model.config, "attn_implementation"):
        model.config.attn_implementation = "eager"
    
    # Freeze encoder
    for param in model.model.encoder.parameters():
        param.requires_grad = False
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✅ Model loaded")
    print(f"🔒 Encoder frozen (decoder-only training)")
    print(f"📊 Trainable params: {trainable_params:,} / {total_params:,} ({trainable_params/total_params*100:.1f}%)")
    
    # 5) Preprocess dataset
    print("\n🔄 Preprocessing dataset (extracting 30s chunks + tokenizing)...")
    
    # Determine columns to keep
    keep_columns = ["audio_path", "text"]
    if has_chunking:
        keep_columns.extend(["start_time", "end_time"])
    
    remove_cols = [c for c in ds["train"].column_names if c not in keep_columns]
    
    try:
        ds = ds.map(
            prepare_dataset,
            remove_columns=remove_cols,
            num_proc=1,
            batch_size=8,
            desc="Processing audio chunks + text",
        )
        print("✅ Preprocessing complete!")
    except Exception as e:
        print(f"❌ Preprocessing error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 6) Setup collator
    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)
    wer_metric = evaluate.load("wer")
    
    # 7) Training arguments
    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        overwrite_output_dir=True,
        
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=WARMUP_STEPS,
        num_train_epochs=NUM_EPOCHS,
        
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        logging_steps=10,
        logging_first_step=True,
        save_strategy="epoch",
        eval_strategy="epoch",
        save_total_limit=2,
        
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=0,
        
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        
        report_to=None,
        remove_unused_columns=False,
        push_to_hub=False,
    )
    
    # 8) Create trainer
    trainer = WhisperTrainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        data_collator=data_collator,
        tokenizer=processor.tokenizer,
    )
    
    # 9) Train!
    print("\n" + "="*70)
    print("🚀 STARTING TRAINING")
    print("="*70)
    
    try:
        trainer.train()
        print("\n✅ Training complete!")
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 10) Save model
    print("\n💾 Saving model...")
    try:
        trainer.save_model(OUT_DIR)
        processor.save_pretrained(OUT_DIR)
        print(f"✅ Model saved to: {OUT_DIR}")
    except Exception as e:
        print(f"⚠️  Error saving model: {e}")
    
    # 11) Test inference
    print("\n🧪 Testing model inference...")
    if len(ds["test"]) > 0:
        try:
            test_sample = ds["test"][0]
            input_features = test_sample["input_features"].unsqueeze(0)
            
            device = next(model.parameters()).device
            input_features = input_features.to(device)
            
            model.eval()
            with torch.no_grad():
                predicted_ids = model.generate(
                    input_features,
                    max_new_tokens=MAX_LABEL_LENGTH,
                    do_sample=False,
                )
                transcription = processor.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )[0]
            
            print(f"✅ Sample transcription:")
            print(f"   '{transcription[:150]}...'")
        except Exception as e:
            print(f"⚠️  Inference test failed: {e}")
    
    print("\n" + "="*70)
    print("✅ FINE-TUNING COMPLETE!")
    print("="*70)
    print(f"📁 Model location: {OUT_DIR}")


if __name__ == "__main__":
    main()