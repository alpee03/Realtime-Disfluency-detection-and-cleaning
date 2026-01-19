#!/usr/bin/env python3
"""
Complete End-to-End Audio Pipeline: Audio → ASR → Disfluency Detection → Tagging
"""

import torch
import whisper
import argparse
from pathlib import Path
from transformers import DistilBertTokenizer, DistilBertForTokenClassification
import librosa
import soundfile as sf

# Label definitions
LABELS = ['O', 'B-FILLER', 'I-FILLER', 'B-REP', 'I-REP', 'B-SUB', 'I-SUB']
ID2LABEL = {i: l for i, l in enumerate(LABELS)}

class CompleteAudioPipeline:
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model_path = Path(model_path)
        
        print("🚀 Initializing Complete Audio Pipeline...")
        
        # Load ASR model
        print("📢 Loading Whisper ASR model...")
        self.asr_model = whisper.load_model("base")
        print("[OK] ASR model loaded")
        
        # Load disfluency detection model
        print("🧠 Loading Disfluency Detection model...")
        self.load_disfluency_model()
        print("[OK] Disfluency model loaded")
        
        print("✅ Pipeline ready!")
    
    def load_disfluency_model(self):
        """Load the trained disfluency detection model"""
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.model = DistilBertForTokenClassification.from_pretrained(
            "distilbert-base-uncased", num_labels=len(LABELS)
        )
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Handle key mapping for model compatibility
        state_dict = checkpoint['model_state_dict']
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("transformer."):
                new_k = k[len("transformer."):]
                new_state_dict[new_k] = v
            else:
                new_state_dict[k] = v
        
        self.model.load_state_dict(new_state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
    
    def transcribe_audio(self, audio_path):
        """Step 1: Transcribe audio to text using Whisper ASR"""
        print(f"🎵 Processing audio: {audio_path}")
        
        # Load and preprocess audio
        audio, sr = librosa.load(audio_path, sr=16000)
        
        # Transcribe using Whisper
        result = self.asr_model.transcribe(audio)
        transcription = result['text'].strip()
        
        print(f"📝 ASR Transcription: {transcription}")
        return transcription
    
    def detect_disfluencies(self, text):
        """Step 2: Detect disfluencies in the transcribed text"""
        print("🔍 Detecting disfluencies...")
        
        words = text.split()
        if not words:
            return []
        
        # Tokenize input
        inputs = self.tokenizer(
            words, 
            is_split_into_words=True, 
            return_tensors="pt", 
            truncation=True, 
            padding='max_length', 
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            preds = torch.argmax(outputs.logits, dim=-1).squeeze().cpu().numpy()
        
        # Map predictions to labels
        labels = [ID2LABEL[p] for p in preds[:len(words)]]
        return list(zip(words, labels))
    
    def process_audio_file(self, audio_path):
        """Complete pipeline: Audio → ASR → Disfluency Detection → Results"""
        print("=" * 80)
        print("🎯 COMPLETE AUDIO PIPELINE")
        print("=" * 80)
        
        # Step 1: ASR Transcription
        print("\n📢 STEP 1: AUTOMATIC SPEECH RECOGNITION")
        print("-" * 50)
        transcription = self.transcribe_audio(audio_path)
        
        # Step 2: Disfluency Detection
        print("\n🧠 STEP 2: DISFLUENCY DETECTION")
        print("-" * 50)
        disfluency_results = self.detect_disfluencies(transcription)
        
        # Step 3: Analysis and Results
        print("\n📊 STEP 3: ANALYSIS & RESULTS")
        print("-" * 50)
        self.analyze_results(transcription, disfluency_results)
        
        return {
            'audio_path': audio_path,
            'transcription': transcription,
            'disfluency_results': disfluency_results
        }
    
    def analyze_results(self, transcription, disfluency_results):
        """Analyze and display the results"""
        words = transcription.split()
        
        print("📝 Original Transcription:")
        print(f"   {transcription}")
        
        print("\n🏷️  Word-level Disfluency Tags:")
        disfluencies = []
        for word, label in disfluency_results:
            if label != "O":
                disfluencies.append((word, label))
                print(f"   {word}: {label}")
        
        print("\n📈 Statistics:")
        total_words = len(words)
        disfluency_count = len(disfluencies)
        disfluency_rate = (disfluency_count / total_words) * 100 if total_words > 0 else 0
        
        print(f"   Total words: {total_words}")
        print(f"   Disfluencies detected: {disfluency_count}")
        print(f"   Disfluency rate: {disfluency_rate:.1f}%")
        
        # Show disfluency types
        disfluency_types = {}
        for word, label in disfluencies:
            disfluency_types[label] = disfluency_types.get(label, 0) + 1
        
        if disfluency_types:
            print("\n🎯 Disfluency Types:")
            for dtype, count in disfluency_types.items():
                print(f"   {dtype}: {count}")
        
        # Generate clean text
        clean_words = [word for word, label in disfluency_results if label == "O"]
        clean_text = " ".join(clean_words)
        
        print(f"\n✨ Clean Text (Disfluencies Removed):")
        print(f"   {clean_text}")
        
        print("\n" + "=" * 80)

def main():
    parser = argparse.ArgumentParser(description="Complete Audio Pipeline: ASR + Disfluency Detection")
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file")
    parser.add_argument("--model", type=str, default="models/best_model/best_model.pt", help="Path to trained model")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    
    args = parser.parse_args()
    
    # Check if audio file exists
    if not Path(args.audio).exists():
        print(f"❌ Error: Audio file not found: {args.audio}")
        return
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Error: Model file not found: {args.model}")
        return
    
    # Initialize pipeline
    pipeline = CompleteAudioPipeline(args.model, args.device)
    
    # Process audio file
    results = pipeline.process_audio_file(args.audio)
    
    print("\n🎉 Pipeline completed successfully!")

if __name__ == "__main__":
    main()
