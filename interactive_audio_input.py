#!/usr/bin/env python3
"""
Interactive Audio Input - Asks user for audio file path and processes it
"""

import torch
import whisper
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForTokenClassification
import librosa

# Label definitions
LABELS = ['O', 'B-FILLER', 'I-FILLER', 'B-REP', 'I-REP', 'B-SUB', 'I-SUB']
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

def load_models():
    """Load ASR and disfluency detection models"""
    print("Loading models...")
    
    # Load ASR model
    print("  - Loading Whisper ASR model...")
    asr_model = whisper.load_model("base")
    print("  [OK] ASR model loaded")
    
    # Load disfluency detection model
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
    
    return asr_model, tokenizer, model, device

def process_audio_file(audio_path, asr_model, tokenizer, model, device):
    """Process audio file through complete pipeline"""
    print("\n" + "="*80)
    print(f"PROCESSING: {audio_path}")
    print("="*80)
    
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

def get_audio_file_path():
    """Ask user for audio file path with helpful prompts"""
    print("\n" + "-"*60)
    print("AUDIO FILE INPUT")
    print("-"*60)
    print("Please provide the path to your audio file.")
    print("\nSupported formats: .wav, .mp3, .m4a, .flac, .ogg")
    print("\nExamples:")
    print("  - my_audio.wav")
    print("  - C:\\Users\\YourName\\Desktop\\recording.mp3")
    print("  - \"C:\\Users\\YourName\\My Audio\\speech.m4a\"")
    
    while True:
        print("\n" + "-"*40)
        audio_path = input("Enter audio file path: ").strip()
        
        # Remove quotes if user added them
        audio_path = audio_path.strip('"').strip("'")
        
        if not audio_path:
            print("Please enter a valid file path.")
            continue
        
        # Check if file exists
        if not Path(audio_path).exists():
            print(f"\n[ERROR] File not found: {audio_path}")
            print("Please check the path and try again.")
            retry = input("Try again? (y/n): ").strip().lower()
            if retry != 'y':
                return None
            continue
        
        # Check file extension
        valid_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
        if not any(audio_path.lower().endswith(ext) for ext in valid_extensions):
            print(f"\n[WARNING] File extension not recognized.")
            print(f"Supported formats: {', '.join(valid_extensions)}")
            proceed = input("Do you want to try anyway? (y/n): ").strip().lower()
            if proceed != 'y':
                continue
        
        return audio_path

def main():
    print("="*80)
    print("AUDIO DISFLUENCY DETECTION PIPELINE")
    print("="*80)
    print("This script processes audio files through:")
    print("1. Speech Recognition (Whisper ASR)")
    print("2. Disfluency Detection (Your trained model)")
    print("3. Clean text generation")
    print("="*80)
    
    # Load models
    asr_model, tokenizer, model, device = load_models()
    print(f"\nUsing device: {device}")
    
    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("1. Process audio file")
        print("2. Exit")
        
        choice = input("\nEnter your choice (1 or 2): ").strip()
        
        if choice == "1":
            # Get audio file path from user
            audio_path = get_audio_file_path()
            
            if audio_path is None:
                print("Skipping audio processing.")
                continue
            
            # Process the audio file
            try:
                result = process_audio_file(audio_path, asr_model, tokenizer, model, device)
                
                if result:
                    print("\n[SUCCESS] Audio processing completed!")
                    
                    # Ask if user wants to save results
                    save = input("\nDo you want to save results to a text file? (y/n): ").strip().lower()
                    if save == 'y':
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
                        print(f"[OK] Results saved to: {output_file}")
                    
                    # Ask if user wants to process another file
                    another = input("\nDo you want to process another audio file? (y/n): ").strip().lower()
                    if another != 'y':
                        break
                else:
                    print("\n[ERROR] Failed to process audio file")
                    
            except Exception as e:
                print(f"\n[ERROR] An error occurred: {e}")
                print("Please check your audio file and try again.")
        
        elif choice == "2":
            print("\nGoodbye!")
            break
        
        else:
            print("\nInvalid choice. Please enter 1 or 2.")

if __name__ == "__main__":
    main()
