#!/usr/bin/env python3
"""
Quality Validation for Audio-to-Anything Pipeline
- Validates transcription quality
- Compares Base Whisper vs Fine-tuned model
- Computes metrics (WER, accuracy, speed)
- Generates quality report
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from transcribe1 import transcribe_audio, is_finetuned_model_available

try:
    import evaluate
    WER_AVAILABLE = True
except ImportError:
    WER_AVAILABLE = False
    print("⚠️  'evaluate' library not found. Install with: pip install evaluate")


def calculate_text_metrics(text1: str, text2: str) -> Dict:
    """
    Calculate basic similarity metrics between two texts.
    """
    words1 = text1.lower().split()
    words2 = text2.lower().split()
    
    # Length comparison
    length_diff = abs(len(text1) - len(text2))
    length_ratio = min(len(text1), len(text2)) / max(len(text1), len(text2)) if text1 and text2 else 0
    
    # Word count comparison
    word_diff = abs(len(words1) - len(words2))
    word_ratio = min(len(words1), len(words2)) / max(len(words1), len(words2)) if words1 and words2 else 0
    
    # Common words
    common_words = len(set(words1) & set(words2))
    total_unique = len(set(words1) | set(words2))
    jaccard_similarity = common_words / total_unique if total_unique > 0 else 0
    
    return {
        'length_diff': length_diff,
        'length_ratio': length_ratio,
        'word_diff': word_diff,
        'word_ratio': word_ratio,
        'jaccard_similarity': jaccard_similarity,
        'common_words': common_words,
        'text1_length': len(text1),
        'text2_length': len(text2),
        'text1_words': len(words1),
        'text2_words': len(words2)
    }


def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate if evaluate library is available.
    """
    if not WER_AVAILABLE:
        return None
    
    try:
        wer_metric = evaluate.load("wer")
        wer = wer_metric.compute(predictions=[hypothesis], references=[reference])
        return wer
    except Exception as e:
        print(f"⚠️  WER calculation failed: {e}")
        return None


def transcribe_with_timing(audio_path: str, model_type: str, model_size: str) -> Tuple[str, float]:
    """
    Transcribe audio and measure time taken.
    """
    start_time = time.time()
    transcript = transcribe_audio(audio_path, model_type, model_size)
    elapsed_time = time.time() - start_time
    return transcript, elapsed_time


def compare_models(audio_path: str, ground_truth: str = None) -> Dict:
    """
    Compare Base Whisper vs Fine-tuned model on same audio.
    
    Args:
        audio_path: Path to audio file
        ground_truth: Optional reference transcript for WER calculation
    
    Returns:
        Dict with comparison results
    """
    print("="*70)
    print("🔬 MODEL COMPARISON & QUALITY VALIDATION")
    print("="*70)
    print(f"📁 Audio: {audio_path}")
    if ground_truth:
        print(f"📝 Ground truth: {len(ground_truth)} chars")
    print("="*70 + "\n")
    
    results = {
        'audio_file': audio_path,
        'has_ground_truth': ground_truth is not None,
        'models': {}
    }
    
    # Test Base Whisper (small)
    print("1️⃣  TESTING BASE WHISPER (small)")
    print("-"*70)
    try:
        base_transcript, base_time = transcribe_with_timing(audio_path, "base_whisper", "small")
        results['models']['base_whisper'] = {
            'transcript': base_transcript,
            'time': base_time,
            'length': len(base_transcript),
            'words': len(base_transcript.split()),
            'chars_per_second': len(base_transcript) / base_time if base_time > 0 else 0
        }
        print(f"✅ Base Whisper: {len(base_transcript)} chars in {base_time:.2f}s")
        
        if ground_truth:
            wer = calculate_wer(ground_truth, base_transcript)
            if wer is not None:
                results['models']['base_whisper']['wer'] = wer
                print(f"   WER: {wer:.2%}")
    
    except Exception as e:
        print(f"❌ Base Whisper failed: {e}")
        results['models']['base_whisper'] = {'error': str(e)}
    
    print()
    
    # Test Fine-tuned model (if available)
    if is_finetuned_model_available():
        print("2️⃣  TESTING FINE-TUNED TED MODEL")
        print("-"*70)
        try:
            finetuned_transcript, finetuned_time = transcribe_with_timing(audio_path, "finetuned", "small")
            results['models']['finetuned'] = {
                'transcript': finetuned_transcript,
                'time': finetuned_time,
                'length': len(finetuned_transcript),
                'words': len(finetuned_transcript.split()),
                'chars_per_second': len(finetuned_transcript) / finetuned_time if finetuned_time > 0 else 0
            }
            print(f"✅ Fine-tuned: {len(finetuned_transcript)} chars in {finetuned_time:.2f}s")
            
            if ground_truth:
                wer = calculate_wer(ground_truth, finetuned_transcript)
                if wer is not None:
                    results['models']['finetuned']['wer'] = wer
                    print(f"   WER: {wer:.2%}")
        
        except Exception as e:
            print(f"❌ Fine-tuned failed: {e}")
            results['models']['finetuned'] = {'error': str(e)}
    else:
        print("⚠️  Fine-tuned model not available")
        results['models']['finetuned'] = {'error': 'Model not found'}
    
    print()
    
    # Compare the two models
    if 'error' not in results['models']['base_whisper'] and 'error' not in results['models']['finetuned']:
        print("📊 COMPARISON ANALYSIS")
        print("-"*70)
        
        base = results['models']['base_whisper']
        finetuned = results['models']['finetuned']
        
        # Text similarity
        metrics = calculate_text_metrics(base['transcript'], finetuned['transcript'])
        results['comparison'] = metrics
        
        print(f"\n📏 Length Comparison:")
        print(f"   Base:       {base['length']:,} chars, {base['words']:,} words")
        print(f"   Fine-tuned: {finetuned['length']:,} chars, {finetuned['words']:,} words")
        print(f"   Difference: {metrics['length_diff']:,} chars, {metrics['word_diff']:,} words")
        print(f"   Similarity: {metrics['length_ratio']:.1%} (length), {metrics['jaccard_similarity']:.1%} (Jaccard)")
        
        print(f"\n⏱️  Speed Comparison:")
        print(f"   Base:       {base['time']:.2f}s ({base['chars_per_second']:.1f} chars/s)")
        print(f"   Fine-tuned: {finetuned['time']:.2f}s ({finetuned['chars_per_second']:.1f} chars/s)")
        speed_diff = ((finetuned['time'] - base['time']) / base['time'] * 100) if base['time'] > 0 else 0
        print(f"   Difference: {speed_diff:+.1f}% (positive = slower)")
        
        if ground_truth:
            print(f"\n🎯 Accuracy (WER):")
            if base.get('wer') is not None:
                print(f"   Base:       {base['wer']:.2%}")
            if finetuned.get('wer') is not None:
                print(f"   Fine-tuned: {finetuned['wer']:.2%}")
            
            if base.get('wer') is not None and finetuned.get('wer') is not None:
                improvement = ((base['wer'] - finetuned['wer']) / base['wer'] * 100) if base['wer'] > 0 else 0
                print(f"   Improvement: {improvement:+.1f}% (positive = better)")
                results['comparison']['wer_improvement'] = improvement
    
    print("\n" + "="*70)
    return results


def generate_quality_report(results: Dict, output_file: str = None):
    """
    Generate a detailed quality report.
    """
    if output_file is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"quality_report_{timestamp}.json"
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Quality report saved: {output_file}")
    
    # Generate summary
    print("\n" + "="*70)
    print("📋 QUALITY SUMMARY")
    print("="*70)
    
    if 'error' not in results['models'].get('base_whisper', {}) and \
       'error' not in results['models'].get('finetuned', {}):
        
        print("\n✅ Both models working")
        
        base = results['models']['base_whisper']
        finetuned = results['models']['finetuned']
        
        print(f"\n🏆 Winner by metric:")
        
        # Length (closer to ground truth if available, otherwise longer is often better)
        if results['has_ground_truth']:
            print(f"   Length accuracy: TBD (need manual inspection)")
        else:
            winner = "Base" if base['length'] > finetuned['length'] else "Fine-tuned"
            print(f"   Length: {winner} ({max(base['length'], finetuned['length']):,} chars)")
        
        # Speed
        winner = "Base" if base['time'] < finetuned['time'] else "Fine-tuned"
        print(f"   Speed: {winner} ({min(base['time'], finetuned['time']):.2f}s)")
        
        # WER (lower is better)
        if base.get('wer') is not None and finetuned.get('wer') is not None:
            winner = "Base" if base['wer'] < finetuned['wer'] else "Fine-tuned"
            print(f"   Accuracy (WER): {winner} ({min(base['wer'], finetuned['wer']):.2%})")
        
        print(f"\n💡 Recommendation:")
        if 'comparison' in results and 'wer_improvement' in results['comparison']:
            improvement = results['comparison']['wer_improvement']
            if improvement > 5:
                print(f"   ✅ Use Fine-tuned model ({improvement:.1f}% WER improvement)")
            elif improvement < -5:
                print(f"   ✅ Use Base Whisper (better accuracy)")
            else:
                print(f"   ⚖️  Models perform similarly (choose by speed preference)")
        else:
            print(f"   ℹ️  Need ground truth transcript for accuracy comparison")
    
    print("\n" + "="*70)
    return output_file


def main():
    """
    Main validation workflow.
    """
    print("🎙️  Audio-to-Anything Quality Validation")
    print()
    
    # Get audio file
    if len(sys.argv) > 1:
        audio_file = sys.argv[1]
    else:
        audio_file = input("🎵 Audio file to validate: ").strip()
    
    if not os.path.exists(audio_file):
        print(f"❌ File not found: {audio_file}")
        return
    
    # Optional: Get ground truth
    ground_truth = None
    if len(sys.argv) > 2:
        gt_file = sys.argv[2]
        if os.path.exists(gt_file):
            with open(gt_file, 'r') as f:
                ground_truth = f.read().strip()
            print(f"✅ Ground truth loaded: {len(ground_truth)} chars\n")
    else:
        gt_input = input("📝 Ground truth transcript file (optional, press Enter to skip): ").strip()
        if gt_input and os.path.exists(gt_input):
            with open(gt_input, 'r') as f:
                ground_truth = f.read().strip()
            print(f"✅ Ground truth loaded: {len(ground_truth)} chars\n")
    
    # Run comparison
    results = compare_models(audio_file, ground_truth)
    
    # Generate report
    report_file = generate_quality_report(results)
    
    print(f"\n🎉 Validation complete! Report: {report_file}")


if __name__ == "__main__":
    main()