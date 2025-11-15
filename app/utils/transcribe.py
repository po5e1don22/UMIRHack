"""
Audio transcription using Whisper
"""
import os
from typing import List, Tuple

try:
    import whisper
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False
    print("[WARN] Whisper not installed. Run: pip install openai-whisper")

_whisper_model = None


def _init_whisper(model_size: str = "base"):
    """
    Initialize Whisper model
    model_size: tiny, base, small, medium, large
    """
    global _whisper_model
    
    if _whisper_model is not None:
        return True
    
    if not WHISPER_AVAILABLE:
        return False
    
    try:
        print(f"[WHISPER] Loading {model_size} model...")
        _whisper_model = whisper.load_model(model_size)
        print(f"[OK] Whisper {model_size} loaded!")
        return True
    except Exception as e:
        print(f"[ERROR] Whisper init failed: {e}")
        return False


def transcribe_audio(audio_path: str, language: str = "ru") -> List[Tuple[float, float, str]]:
    """
    Transcribe audio file to text with timestamps
    
    Returns: List of (start_time, end_time, text) tuples
    """
    if not WHISPER_AVAILABLE:
        print("[ERROR] Whisper not available")
        return []
    
    if not _init_whisper("base"):  # base model is good balance
        return []
    
    try:
        print(f"[WHISPER] Transcribing {audio_path}...")
        print(f"[WHISPER] Language: {language}")
        print(f"[WHISPER] File exists: {os.path.exists(audio_path)}")
        
        if os.path.exists(audio_path):
            file_size = os.path.getsize(audio_path) / (1024 * 1024)  # MB
            print(f"[WHISPER] File size: {file_size:.2f} MB")
        
        # Whisper needs FFmpeg to load audio, but it doesn't find it on Windows
        # Workaround: load audio manually with librosa and pass numpy array
        print(f"[WHISPER] Loading audio with librosa...")
        
        try:
            import librosa
            import numpy as np
            
            # Load audio using librosa (doesn't need FFmpeg in PATH!)
            # Whisper expects mono 16kHz audio
            audio_array, sr = librosa.load(audio_path, sr=16000, mono=True)
            
            print(f"[WHISPER] Audio loaded: {len(audio_array)} samples at {sr}Hz")
            print(f"[WHISPER] Duration: {len(audio_array) / sr:.1f} seconds")
            
        except ImportError:
            print("[ERROR] librosa not installed! Run: pip install librosa")
            return []
        except Exception as e:
            print(f"[ERROR] Failed to load audio with librosa: {e}")
            import traceback
            traceback.print_exc()
            return []
        
        # Transcribe with word-level timestamps
        print(f"[WHISPER] Starting transcription...")
        result = _whisper_model.transcribe(
            audio_array,  # Pass numpy array instead of file path
            language=language,
            word_timestamps=True,
            verbose=False
        )
        
        print(f"[WHISPER] Raw result keys: {list(result.keys())}")
        print(f"[WHISPER] Detected language: {result.get('language', 'unknown')}")
        print(f"[WHISPER] Text: {result.get('text', '')[:200]}...")
        print(f"[WHISPER] Number of segments: {len(result.get('segments', []))}")
        
        # Extract segments with timestamps
        segments = []
        for i, segment in enumerate(result.get("segments", [])):
            start = segment["start"]
            end = segment["end"]
            text = segment["text"].strip()
            
            print(f"[WHISPER] Segment {i+1}: [{start:.1f}-{end:.1f}] '{text[:50]}...'")
            
            if text:
                segments.append((start, end, text))
        
        print(f"[OK] Transcribed {len(segments)} segments")
        
        if len(segments) == 0:
            print("[WARN] No segments extracted! Check:")
            print("  - Audio file is not empty")
            print("  - Audio contains speech/singing")
            print("  - Audio is not corrupted")
        
        return segments
        
    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")
        import traceback
        traceback.print_exc()
        return []


def get_lyrics_keywords(segments: List[Tuple[float, float, str]], max_keywords: int = 10) -> List[str]:
    """
    Extract keywords from lyrics for image generation
    """
    all_text = " ".join([seg[2] for seg in segments])
    words = all_text.lower().split()
    
    # Remove common words
    stop_words = {
        "и", "в", "на", "с", "по", "для", "как", "это", "мы", "я", "ты", "он", "она", 
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "is", "are", "was", "were"
    }
    
    keywords = [w for w in words if len(w) > 3 and w not in stop_words]
    
    # Get unique keywords (preserve order)
    unique_keywords = []
    seen = set()
    for kw in keywords:
        if kw not in seen:
            unique_keywords.append(kw)
            seen.add(kw)
    
    return unique_keywords[:max_keywords]

