#!/usr/bin/env python3
"""
Simple Audio Processor - Process audio files with command line arguments
"""

import torch
import whisper
import sys
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForTokenClassification
import librosa

# Label definitions
LABELS = ['O', 'B-FILLER', 'I-FILLER', 'B-REP', 'I-REP', 'B-SUB', 'I-SUB']
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

def process_audio(audio_path):
    """Process audio file through complete pipeline"""
    
    print("="*80)
    print("AUDIO DISFLUENCY DETECTION PIPELINE")
    print("="*80)
    print(f"Processing: {audio_path}")
    print("="*80)
    
    # Load models
    print("\nLoading models...")
    print("  - Loading Whisper ASR model...")
    asr_model = whisper.load_model("base")
    print("  [OK] ASR model loaded")
    
    print("  - Loading Disfluency Detection model...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertForTokenClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=len(LABELS)
    )
    
    # Load checkpoint
    model_path = "models/best_model/best_model.pt"
    checkpoint = torch.load(model_path, map_location="cuda" if torch.cuda.is_available() else "cpu")
    state_dict = checkpoint['model_state_dict']
    
    # Handle key mapping
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("transformer."):
            new_k = k[len("transformer."):]
            new_state_dict[new_k] = v
        else:
            new_state_dict[k] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    print("  [OK] Disfluency model loaded")
    print(f"Using device: {device}")
    
    # Step 1: ASR
    print("\nSTEP 1: SPEECH RECOGNITION")
    print("-" * 50)
    try:
        audio, sr = librosa.load(audio_path, sr=16000)
        result = asr_model.transcribe(audio)
        transcription = result['text'].strip()
        print(f"Transcription: {transcription}")
        
        if not transcription:
            print("No speech detected in audio file!")
            return None
            
    except Exception as e:
        print(f"Error in speech recognition: {e}")
        return None
    
    # Step 2: Disfluency Detection
    print("\nSTEP 2: DISFLUENCY DETECTION")
    print("-" * 50)
    words = transcription.split()
    
    inputs = tokenizer(
        words, is_split_into_words=True, 
        return_tensors="pt", truncation=True, 
        padding='max_length', max_length=128
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.argmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
    
    labels = [ID2LABEL[p] for p in preds[:len(words)]]
    disfluency_results = list(zip(words, labels))
    
    # Step 3: Results
    print("\nSTEP 3: RESULTS")
    print("-" * 50)
    
    print("Disfluency Analysis:")
    disfluencies = []
    for word, label in disfluency_results:
        if label != "O":
            disfluencies.append((word, label))
            print(f"  {word}: {label}")
    
    if not disfluencies:
        print("  No disfluencies detected")
    
    # Statistics
    total_words = len(words)
    disfluency_count = len(disfluencies)
    disfluency_rate = (disfluency_count / total_words) * 100 if total_words > 0 else 0
    
    print(f"\nStatistics:")
    print(f"  Total words: {total_words}")
    print(f"  Disfluencies found: {disfluency_count}")
    print(f"  Disfluency rate: {disfluency_rate:.1f}%")
    
    # Clean text
    clean_words = [word for word, label in disfluency_results if label == "O"]
    clean_text = " ".join(clean_words)
    
    print(f"\nClean Text (Disfluencies Removed):")
    print(f"  {clean_text}")
    
    print("\n" + "="*80)
    print("PROCESSING COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    return {
        'transcription': transcription,
        'disfluencies': disfluencies,
        'clean_text': clean_text,
        'stats': {
            'total_words': total_words,
            'disfluency_count': disfluency_count,
            'disfluency_rate': disfluency_rate
        }
    }

def main():
    if len(sys.argv) != 2:
        print("Usage: python simple_audio_processor.py <audio_file_path>")
        print("\nSupported formats: .wav, .mp3, .m4a, .flac, .ogg")
        print("\nExample:")
        print("  python simple_audio_processor.py my_audio.wav")
        print("  python simple_audio_processor.py C:\\Users\\Me\\audio.mp3")
        sys.exit(1)
    
    audio_path = sys.argv[1]
    
    # Check if file exists
    if not Path(audio_path).exists():
        print(f"Error: File not found: {audio_path}")
        sys.exit(1)
    
    # Check file extension
    valid_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    if not any(audio_path.lower().endswith(ext) for ext in valid_extensions):
        print(f"Warning: File extension not recognized. Supported: {', '.join(valid_extensions)}")
        print("Proceeding anyway...")
    
    try:
        result = process_audio(audio_path)
        if result:
            # Save results to file
            output_file = f"results_{Path(audio_path).stem}.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"Audio File: {audio_path}\n")
                f.write(f"Transcription: {result['transcription']}\n")
                f.write(f"Clean Text: {result['clean_text']}\n")
                f.write(f"Disfluencies Found: {result['stats']['disfluency_count']}\n")
                f.write(f"Disfluency Rate: {result['stats']['disfluency_rate']:.1f}%\n")
                f.write("\nDisfluency Details:\n")
                for word, label in result['disfluencies']:
                    f.write(f"  {word}: {label}\n")
            print(f"\nResults saved to: {output_file}")
        else:
            print("Failed to process audio file")
            sys.exit(1)
            
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
