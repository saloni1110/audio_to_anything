#!/usr/bin/env python3
"""
Audio to Anything v2.0: 20+ Outputs from ANY Audio File
Whisper ASR → OpenAI GPT → Enterprise Content Pipeline
"""

import os
import json
import sys
from datetime import datetime
from openai import OpenAI

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("dotenv not installed - using env vars")
    
# Modular: Calls your transcribe.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcribe1 import transcribe_audio, is_finetuned_model_available

def generate_content(transcript: str, options: dict):
    """Generate 20+ output types with OpenAI GPT"""
    client = OpenAI()
    outputs = {}
    
    # 🎯 COMPREHENSIVE PROMPTS LIBRARY
    prompts = {
        # 📋 CORE
        "summary": "Summarize in 3-5 bullet points (200 words max): ",
        "quiz": "Create 5 multiple-choice questions (4 options each):\nFormat:\nQ1. Question?\nA) B) C) D)\nAnswer: A\n\n",
        
        # 🎓 EDUCATION
        "glossary": "List 10 key terms with 1-sentence definitions:\nTerm: Definition\n\n",
        "blog": "1500-word blog post with SEO title, intro, sections, conclusion:\n\n",
        "slides": "25-slide PowerPoint outline:\nSlide 1: Title\nSlide 2: Bullet 1\n\n",
        
        # 💼 BUSINESS
        "todos": "Action items with owners/deadlines:\n[ ] Task (Owner) - Due: DATE\n\n",
        "notes": "Meeting notes: decisions, next steps, owners:\n\n",
        
        # 📱 SOCIAL MEDIA
        "twitter": "Twitter thread (8 tweets max, 280 chars each):\n1/8: Hook\n2/8: ...\n\n",
        "linkedin": "LinkedIn post (400 words, professional tone):\n\n",

        
        # 🔍 ANALYTICS
        "quotes": "Top 10 memorable quotes with context:\n\"Quote\" - Speaker (context)\n\n",
        

    }
    
    for key in options:
        if key in prompts and options[key]:
            print(f"🧠 Generating {key}...")
            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",  # ✅ Cheaper + faster
                    messages=[{"role": "user", "content": prompts[key] + transcript[:4500]}],
                    max_tokens=800,
                    temperature=0.2  # Consistent outputs
                )
                outputs[key] = response.choices[0].message.content.strip()
                print(f"✅ {key} ({len(outputs[key])} chars)")
            except Exception as e:
                print(f"❌ {key}: {e}")
                outputs[key] = f"[Error: {e}]"
    
    return outputs

def main():
    """Production CLI with 20+ outputs"""
    print("🎙️  Audio-to-Anything v2.0 (20+ Outputs)")
    
    audio_file = input("🎵 Audio file (default: 1.mp3): ").strip() or "1.mp3"
    
    if not os.path.exists(audio_file):
        print(f"❌ {audio_file} not found!")
        return
    
    # 🤖 MODEL SELECTION (NEW)
    print("\n🤖 Select Whisper Model:")
    print("  1. Base Whisper - tiny (fastest)")
    print("  2. Base Whisper - base")
    print("  3. Base Whisper - small")
    print("  4. Base Whisper - medium")
    print("  5. Base Whisper - large (best quality)")
    
    if is_finetuned_model_available():
        print("  6. Fine-tuned TED Model (optimized for TED-style speech)")
    
    model_choice = input("Choose model (1-6, default: 1): ").strip() or "1"
    
    model_map = {
        "1": ("base_whisper", "tiny"),
        "2": ("base_whisper", "base"),
        "3": ("base_whisper", "small"),
        "4": ("base_whisper", "medium"),
        "5": ("base_whisper", "large"),
        "6": ("finetuned", "small")
    }
    
    model_type, model_size = model_map.get(model_choice, ("base_whisper", "tiny"))
    
    if model_type == "finetuned" and not is_finetuned_model_available():
        print("⚠️  Fine-tuned model not found, using base Whisper tiny instead")
        model_type, model_size = "base_whisper", "tiny"
    
    # 🎯 SHOW ALL OPTIONS
    print("\n📋 Available outputs:")
    print("  🎓 Education: summary, quiz, chapters, glossary, flashcards, blog, slides")
    print("  💼 Business: todos, notes, sentiment")
    print("  📱 Social: twitter, linkedin, youtube")
    print("  🔍 Analytics: entities, quotes, keywords")
    print("  🚀 Advanced: email, press")
    print("\n💡 Example: 'quiz,summary,todos,chapters,twitter'")
    
    choices = input("🎯 Your outputs (comma-separated or 'demo'): ").strip().lower()
    
    if choices == "demo":
        options = {"summary": True, "quiz": True, "todos": True, "chapters": True, "twitter": True}
    elif choices in ["all", ""]:
        options = {k: True for k in ["summary", "quiz", "todos", "chapters", "twitter", "sentiment"]}
    else:
        options = {item.strip(): True for item in choices.split(",")}
    
    print(f"\n🚀 Processing {audio_file} → {len([k for k,v in options.items() if v])} outputs...")
    
    # STEP 1: ASR (with model selection)
    print("\n" + "="*80)
    transcript = transcribe_audio(audio_file, model_type, model_size)
    print("="*80)
    
    # STEP 2: Generate ALL selected outputs
    outputs = generate_content(transcript, options)
    
    # STEP 3: Professional JSON export
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result = {
        "timestamp": timestamp,
        "pipeline": "Audio-to-Anything v2.0",
        "audio_file": audio_file,
        "model_type": model_type,
        "model_size": model_size,
        "transcript_length": len(transcript),
        "model": "gpt-4o-mini",
        "outputs_generated": len(outputs),
        "outputs": outputs
    }
    
    filename = f"audio_to_anything_v2_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(result, f, indent=2)
    
    # 📊 Rich Preview
    print(f"\n🎉 EXPORTED: {filename} ({sum(len(v) for v in outputs.values())} total chars)")
    print("\n📊 PREVIEW (Top 3):")
    
    preview_keys = list(outputs.keys())[:3]
    for key in preview_keys:
        print(f"\n{key.upper()}:")
        print("-" * 50)
        content = outputs[key][:250] + "..." if len(outputs[key]) > 250 else outputs[key]
        print(content)
    
    if len(outputs) > 3:
        print(f"\n... + {len(outputs)-3} more outputs in {filename}")
    
    print(f"\n💎 Portfolio ready: {audio_file} → {len(outputs)} content types!")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ MISSING: export OPENAI_API_KEY='sk-...'")
        print("   👉 https://platform.openai.com/api-keys")
    else:
        main()