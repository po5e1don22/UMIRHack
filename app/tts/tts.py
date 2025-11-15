import hashlib
import os
from pathlib import Path
from typing import Tuple, Optional, List

from gtts import gTTS
from moviepy.editor import AudioFileClip

try:
    import torch
    import soundfile as sf
    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False

_silero_model = None


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _init_silero():
    global _silero_model
    
    if _silero_model is None and SILERO_AVAILABLE:
        try:
            print("[INFO] Loading Silero TTS model (first time, ~50MB)...")
            device = torch.device('cpu')
            
            model, _ = torch.hub.load(
                repo_or_dir='snakers4/silero-models',
                model='silero_tts',
                language='ru',
                speaker='v3_1_ru'
            )
            _silero_model = model
            _silero_model.to(device)
            
            print("[INFO] Silero model loaded successfully")
        except Exception as e:
            print(f"[WARN] Silero init failed: {e}")
            return False
    
    return _silero_model is not None


def _synthesize_silero(text: str, voice_gender: str, out_path: str, text_lines: Optional[list] = None) -> bool:
    """
    Synthesize speech with natural pauses.
    If text_lines provided, generates each line separately for better pauses.
    """
    if not SILERO_AVAILABLE:
        return False
    
    if not _init_silero():
        return False
    
    try:
        speaker = 'eugene' if voice_gender == "male" else 'baya'
        print(f"[INFO] Silero TTS: gender={voice_gender}, speaker={speaker}")
        
        sample_rate = 48000
        max_length = 500  # Silero limit is around 500-600 characters
        
        # If we have separate lines, generate each with pauses for more natural speech
        if text_lines and len(text_lines) > 1:
            print(f"[INFO] Generating {len(text_lines)} lines separately for natural pauses...")
            import numpy as np
            audio_parts = []
            
            for i, line in enumerate(text_lines):
                line = line.strip()
                if not line:
                    continue
                
                print(f"[INFO] Generating line {i+1}/{len(text_lines)}: {line[:50]}...")
                try:
                    # Add natural pauses to line
                    line_with_pauses = _add_natural_pauses(line)
                    
                    # Generate audio for this line
                    audio = _silero_model.apply_tts(text=line_with_pauses, speaker=speaker, sample_rate=sample_rate)
                    audio_np = audio.cpu().numpy()
                    audio_parts.append(audio_np)
                    
                    # Add pause between lines (natural speech rhythm)
                    if i < len(text_lines) - 1:
                        # Determine pause length based on punctuation
                        if line.endswith(('.', '!', '?')):
                            pause_duration = 0.4  # Longer pause after sentence
                        elif line.endswith((',', ';', ':')):
                            pause_duration = 0.25  # Medium pause
                        else:
                            pause_duration = 0.2  # Short pause
                        
                        pause_samples = int(sample_rate * pause_duration)
                        silence = np.zeros(pause_samples, dtype=np.float32)
                        audio_parts.append(silence)
                        print(f"[INFO] Added {pause_duration:.2f}s pause after line {i+1}")
                        
                except Exception as e:
                    print(f"[WARN] Line {i+1} failed: {e}")
                    # Try to continue with next line
                    continue
            
            if audio_parts:
                final_audio = np.concatenate(audio_parts)
                sf.write(out_path, final_audio, sample_rate)
                print("[INFO] Silero voice generated successfully (with natural pauses)")
                return True
            else:
                print("[ERROR] No audio generated")
                return False
        
        # If text is too long, split into sentences and process separately
        if len(text) > max_length:
            print(f"[INFO] Text too long ({len(text)} chars), splitting into parts...")
            
            # Split by sentences (periods, exclamation, question marks)
            import re
            sentences = re.split(r'([.!?]\s+)', text)
            
            # Recombine sentences into chunks
            chunks = []
            current_chunk = ""
            for i in range(0, len(sentences), 2):
                sentence = sentences[i] + (sentences[i+1] if i+1 < len(sentences) else "")
                if len(current_chunk) + len(sentence) > max_length and current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = sentence
                else:
                    current_chunk += sentence
            
            if current_chunk:
                chunks.append(current_chunk.strip())
            
            print(f"[INFO] Split into {len(chunks)} chunks")
            
            # Generate each chunk with natural pauses between
            audio_parts = []
            import numpy as np
            
            for i, chunk in enumerate(chunks):
                print(f"[INFO] Generating chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
                try:
                    # Add natural pauses to chunk
                    chunk_with_pauses = _add_natural_pauses(chunk)
                    
                    audio = _silero_model.apply_tts(text=chunk_with_pauses, speaker=speaker, sample_rate=sample_rate)
                    audio_np = audio.cpu().numpy()
                    audio_parts.append(audio_np)
                    
                    # Add pause between chunks (0.3 seconds of silence)
                    if i < len(chunks) - 1:
                        pause_samples = int(sample_rate * 0.3)  # 0.3 second pause
                        silence = np.zeros(pause_samples, dtype=np.float32)
                        audio_parts.append(silence)
                        
                except Exception as e:
                    print(f"[WARN] Chunk {i+1} failed: {e}, using gTTS fallback")
                    return False
            
            # Concatenate all audio parts
            final_audio = np.concatenate(audio_parts)
            sf.write(out_path, final_audio, sample_rate)
            
            print("[INFO] Silero voice generated successfully (from chunks)")
            return True
        else:
            # Short text - process normally with natural pauses
            text_with_pauses = _add_natural_pauses(text)
            audio = _silero_model.apply_tts(text=text_with_pauses, speaker=speaker, sample_rate=sample_rate)
            audio_np = audio.cpu().numpy()
            sf.write(out_path, audio_np, sample_rate)
            
            print("[INFO] Silero voice generated successfully")
            return True
        
    except Exception as e:
        print(f"[ERROR] Silero generation failed: {e}")
        return False


def _add_natural_pauses(text: str) -> str:
    """
    Add natural pauses to text for more realistic speech.
    Silero TTS naturally handles punctuation, but we ensure proper spacing.
    """
    import re
    
    # Normalize spacing - ensure single space after punctuation
    text = re.sub(r'([,.!?;:])\s*', r'\1 ', text)  # Space after punctuation
    
    # Ensure proper spacing between words
    text = re.sub(r'\s+', ' ', text)  # Multiple spaces to single
    
    # Remove space before punctuation
    text = re.sub(r'\s+([,.!?;:])', r'\1', text)
    
    # Ensure space after punctuation
    text = re.sub(r'([,.!?;:])([^\s])', r'\1 \2', text)
    
    return text.strip()


def _clean_text_for_russian(text: str) -> str:
    """Clean text to work with Russian TTS - transliterate English words"""
    import re
    
    # Basic transliteration for common English words
    transliterations = {
        'iPhone': 'айфон',
        'Ferrari': 'Феррари',
        'Lamborghini': 'Ламборгини',
        'Porsche': 'Порше',
        'Tesla': 'Тесла',
        'BMW': 'БМВ',
        'Mercedes': 'Мерседес',
        'YouTube': 'ютуб',
        'TikTok': 'тикток',
        'Instagram': 'инстаграм',
        'Google': 'гугл',
        'Apple': 'эпл',
        'Samsung': 'самсунг',
    }
    
    result = text
    for eng, rus in transliterations.items():
        result = re.sub(eng, rus, result, flags=re.IGNORECASE)
    
    return result


def synthesize_tts(
    text_lines: list[str],
    voice_lang: str,
    out_dir: str,
    voice_gender: Optional[str] = None,
    return_line_durations: bool = False,
) -> Tuple[str, float, Optional[List[float]]]:
    """
    Synthesize TTS for text lines.
    If return_line_durations=True, returns durations for each line separately.
    Returns: (audio_path, total_duration, line_durations_or_None)
    """
    os.makedirs(out_dir, exist_ok=True)
    
    # Clean each line for Russian TTS and prepare for natural speech
    cleaned_lines = []
    import re
    for line in text_lines:
        line = line.strip()
        if not line:
            continue
        
        # Clean for Russian TTS
        if voice_lang == "ru":
            line = _clean_text_for_russian(line)
        
        # Add natural pauses to line (proper punctuation spacing)
        line = _add_natural_pauses(line)
        cleaned_lines.append(line)
    
    # Join for hash key (but we'll generate each line separately)
    text = " ".join(cleaned_lines)
    
    key = _hash_text(f"silero::{voice_gender}::{text}")
    out_wav = str(Path(out_dir) / f"voice_{key}.wav")
    out_mp3 = str(Path(out_dir) / f"voice_{key}.mp3")

    final_path = out_wav if os.path.exists(out_wav) else out_mp3
    
    line_durations = None
    
    if not os.path.exists(out_wav) and not os.path.exists(out_mp3):
        # If we need line durations, generate each line separately
        if return_line_durations and voice_lang == "ru" and SILERO_AVAILABLE:
            print(f"[INFO] Generating TTS with line durations for {len(cleaned_lines)} lines...")
            line_durations = []
            line_audio_files = []
            
            if not _init_silero():
                return_line_durations = False  # Fallback to normal generation
            else:
                speaker = 'eugene' if voice_gender == "male" else 'baya'
                sample_rate = 48000
                import numpy as np
                
                for i, line in enumerate(cleaned_lines):
                    print(f"[INFO] Generating line {i+1}/{len(cleaned_lines)}: {line[:50]}...")
                    try:
                        # Generate audio for this line
                        audio = _silero_model.apply_tts(text=line, speaker=speaker, sample_rate=sample_rate)
                        audio_np = audio.cpu().numpy()
                        
                        # Calculate duration
                        duration = len(audio_np) / sample_rate
                        line_durations.append(duration)
                        
                        # Save temporary audio file for this line
                        temp_line_path = str(Path(out_dir) / f"voice_line_{i}_{key}.wav")
                        sf.write(temp_line_path, audio_np, sample_rate)
                        line_audio_files.append(temp_line_path)
                        
                        # Add pause between lines (natural speech rhythm)
                        if i < len(cleaned_lines) - 1:
                            if line.endswith(('.', '!', '?')):
                                pause_duration = 0.4
                            elif line.endswith((',', ';', ':')):
                                pause_duration = 0.25
                            else:
                                pause_duration = 0.2
                            line_durations.append(pause_duration)  # Add pause to previous line's end
                            
                    except Exception as e:
                        print(f"[WARN] Line {i+1} generation failed: {e}, falling back to normal generation")
                        return_line_durations = False
                        break
                
                if return_line_durations and len(line_audio_files) == len(cleaned_lines):
                    # Concatenate all line audio files
                    from moviepy.editor import concatenate_audioclips, AudioFileClip
                    audio_clips = []
                    pause_idx = 0
                    
                    for i, line_audio_path in enumerate(line_audio_files):
                        clip = AudioFileClip(line_audio_path)
                        audio_clips.append(clip)
                        
                        # Add pause between lines
                        if i < len(line_audio_files) - 1:
                            pause_duration = line_durations[i * 2 + 1] if i * 2 + 1 < len(line_durations) else 0.2
                            from moviepy.audio.AudioClip import AudioArrayClip
                            silence = AudioArrayClip(np.zeros((int(sample_rate * pause_duration), 1)), fps=sample_rate)
                            audio_clips.append(silence)
                    
                    final_audio = concatenate_audioclips(audio_clips)
                    final_audio.write_audiofile(out_wav, verbose=False, logger=None)
                    final_audio.close()
                    
                    for clip in audio_clips:
                        clip.close()
                    
                    # Clean up temporary files
                    for temp_file in line_audio_files:
                        try:
                            os.remove(temp_file)
                        except:
                            pass
                    
                    final_path = out_wav
                    print(f"[INFO] Generated audio with line durations: {line_durations}")
                else:
                    return_line_durations = False
        
        if not return_line_durations or line_durations is None:
            # Normal generation (all lines together)
            if voice_lang == "ru" and _synthesize_silero(text, voice_gender or "male", out_wav, text_lines=cleaned_lines):
                final_path = out_wav
            else:
                print(f"[INFO] Using gTTS: lang={voice_lang}, gender={voice_gender}")
                
                actual_tld = "ru"
                if voice_lang == "ru":
                    actual_tld = "com" if voice_gender == "male" else "ru"
                elif voice_lang == "en":
                    actual_tld = "co.uk" if voice_gender == "male" else "com"
                
                tts = gTTS(text=text, lang=voice_lang, tld=actual_tld, slow=False)
                tts.save(out_mp3)
                final_path = out_mp3
                print("[INFO] gTTS voice saved")

    audio = AudioFileClip(final_path)
    duration = float(audio.duration)
    audio.close()
    
    if return_line_durations and line_durations:
        return final_path, duration, line_durations
    else:
        return final_path, duration, None

