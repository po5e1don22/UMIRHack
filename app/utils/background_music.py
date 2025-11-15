import os
import requests
from pathlib import Path
from typing import Optional
import time
import numpy as np

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False
    print("[WARN] soundfile not available")

# Simple music synthesis available (uses numpy/scipy - already installed!)
MUSIC_SYNTH_AVAILABLE = True
print("[MUSIC] Music synthesis available (numpy-based)")

def generate_music_with_ai(
    duration: float,
    mood: str,
    topic: str,
    output_path: str
) -> Optional[str]:
    if not MUSIC_SYNTH_AVAILABLE:
        print("[MUSIC] Music synthesis not available")
        return None
    
    try:
        print(f"[MUSIC] Generating {mood} instrumental music ({duration:.0f}s)...")
        
        sample_rate = 44100
        
        # Musical note frequencies (A4 = 440Hz)
        notes = {
            'C2': 65.41, 'D2': 73.42, 'E2': 82.41, 'F2': 87.31, 'G2': 98.00, 'A2': 110.00, 'B2': 123.47,
            'Db2': 69.30, 'Eb2': 77.78, 'Gb2': 92.50, 'Ab2': 103.83, 'Bb2': 116.54,
            'C3': 130.81, 'D3': 146.83, 'E3': 164.81, 'F3': 174.61, 'G3': 196.00, 'A3': 220.00, 'B3': 246.94,
            'Db3': 138.59, 'Eb3': 155.56, 'Gb3': 185.00, 'Ab3': 207.65, 'Bb3': 233.08,
            'C4': 261.63, 'D4': 293.66, 'E4': 329.63, 'F4': 349.23, 'G4': 392.00, 'A4': 440.00, 'B4': 493.88,
            'Db4': 277.18, 'Eb4': 311.13, 'Gb4': 369.99, 'Ab4': 415.30, 'Bb4': 466.16,
            'C5': 523.25, 'D5': 587.33, 'E5': 659.25, 'F5': 698.46, 'G5': 783.99, 'A5': 880.00, 'B5': 987.77
        }
        
        def generate_tone(frequency, duration, sample_rate, envelope='smooth'):
            """Generate a single musical tone with envelope"""
            t = np.linspace(0, duration, int(sample_rate * duration), False)
            
            # Generate harmonics for richer sound
            tone = np.sin(frequency * 2 * np.pi * t)  # Fundamental
            tone += 0.5 * np.sin(frequency * 4 * np.pi * t)  # 2nd harmonic
            tone += 0.25 * np.sin(frequency * 6 * np.pi * t)  # 3rd harmonic
            
            # Apply envelope
            if envelope == 'smooth':
                # ADSR envelope (Attack, Decay, Sustain, Release)
                attack = int(0.1 * len(tone))
                release = int(0.2 * len(tone))
                envelope_curve = np.ones_like(tone)
                envelope_curve[:attack] = np.linspace(0, 1, attack)
                envelope_curve[-release:] = np.linspace(1, 0, release)
                tone *= envelope_curve
            
            return tone * 0.3  # Volume
        
        def generate_chord(frequencies, duration, sample_rate):
            """Generate a chord (multiple notes played together)"""
            chord = np.zeros(int(sample_rate * duration))
            for freq in frequencies:
                chord += generate_tone(freq, duration, sample_rate)
            return chord / len(frequencies)  # Normalize
        
        # Define chord progressions for each mood
        if mood == "scary":
            # Minor chords with dissonance
            progression = [
                ([notes['C3'], notes['Eb3'], notes['Gb3']], 4.0),  # Diminished
                ([notes['Db3'], notes['F3'], notes['Ab3']], 4.0),  # Minor
                ([notes['C3'], notes['E3'], notes['G3']], 2.0),    # Major (brief relief)
                ([notes['C3'], notes['Eb3'], notes['Gb3']], 4.0),  # Back to tension
            ]
            bass_notes = ['C2', 'Db2', 'C2', 'C2']
            tempo = 0.5  # Slow
            
        elif mood == "calm":
            # Major chords, peaceful
            progression = [
                ([notes['C4'], notes['E4'], notes['G4']], 4.0),  # C major
                ([notes['F4'], notes['A4'], notes['C5']], 4.0),  # F major
                ([notes['G4'], notes['B4'], notes['D5']], 4.0),  # G major
                ([notes['C4'], notes['E4'], notes['G4']], 4.0),  # C major
            ]
            bass_notes = ['C3', 'F3', 'G3', 'C3']
            tempo = 1.0  # Moderate
            
        elif mood == "energetic":
            # Upbeat progression
            progression = [
                ([notes['C4'], notes['E4'], notes['G4']], 2.0),  # C major
                ([notes['G4'], notes['B4'], notes['D5']], 2.0),  # G major
                ([notes['A4'], notes['C5'], notes['E5']], 2.0),  # A minor
                ([notes['F4'], notes['A4'], notes['C5']], 2.0),  # F major
            ]
            bass_notes = ['C3', 'G3', 'A3', 'F3']
            tempo = 1.5  # Fast
            
        elif mood == "sad":
            # Minor chords, melancholic
            progression = [
                ([notes['A3'], notes['C4'], notes['E4']], 4.0),  # A minor
                ([notes['F3'], notes['A3'], notes['C4']], 4.0),  # F major
                ([notes['C4'], notes['E4'], notes['G4']], 4.0),  # C major
                ([notes['G3'], notes['B3'], notes['D4']], 4.0),  # G major
            ]
            bass_notes = ['A2', 'F2', 'C3', 'G2']
            tempo = 0.7  # Slow
            
        else:  # mysterious
            # Ambiguous chords
            progression = [
                ([notes['C4'], notes['Eb4'], notes['Gb4'], notes['A4']], 4.0),  # Diminished 7th
                ([notes['D4'], notes['F4'], notes['Ab4'], notes['B4']], 4.0),
                ([notes['C4'], notes['E4'], notes['G4']], 3.0),
                ([notes['Db4'], notes['F4'], notes['Ab4']], 3.0),
            ]
            bass_notes = ['C2', 'D2', 'C2', 'Db2']
            tempo = 0.8  # Slow-moderate
        
        # Generate music
        music = np.array([])
        loop_duration = sum(chord[1] for chord in progression)
        loops_needed = int(np.ceil(duration / loop_duration))
        
        print(f"[MUSIC] Generating {len(progression)} chords, looping {loops_needed}x...")
        
        for loop in range(loops_needed):
            for i, (chord_freqs, chord_duration) in enumerate(progression):
                # Generate chord
                chord = generate_chord(chord_freqs, chord_duration, sample_rate)
                
                # Add bass note
                if i < len(bass_notes):
                    bass = generate_tone(notes[bass_notes[i]], chord_duration, sample_rate, envelope='smooth')
                    chord += bass * 0.5
                
                music = np.concatenate([music, chord])
        
        # Trim to exact duration
        samples_needed = int(duration * sample_rate)
        music = music[:samples_needed]
        
        # Normalize
        music = music / np.max(np.abs(music)) * 0.7
        
        # Save
        if SOUNDFILE_AVAILABLE:
            import soundfile as sf
            sf.write(output_path, music, sample_rate)
        else:
            from scipy.io import wavfile
            music_int16 = (music * 32767).astype(np.int16)
            wavfile.write(output_path, sample_rate, music_int16)
        
        print(f"[OK] Instrumental music generated: {output_path}")
        return output_path
        
    except Exception as e:
        print(f"[ERROR] Music synthesis failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_ambient_music(
    duration: float,
    mood: str,
    output_path: str,
    sample_rate: int = 22050
) -> Optional[str]:
    if not SOUNDFILE_AVAILABLE:
        print("[WARN] Cannot generate music - soundfile not available")
        return None
    
    print(f"[MUSIC] Generating {mood} ambient music ({duration:.1f}s)...")
    
    # Generate time array
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Helper function to create richer tones with harmonics
    def create_rich_tone(freq, duration_t, harmonics=5):
        """Create richer sound with multiple harmonics"""
        tone = np.zeros_like(duration_t)
        for i in range(1, harmonics + 1):
            amplitude = 1.0 / (i * 1.5)  # Each harmonic is quieter
            tone += amplitude * np.sin(2 * np.pi * freq * i * duration_t)
        return tone
    
    # Simple moving average filter (no scipy needed)
    def apply_smooth_filter(signal, window=50):
        """Simple smoothing filter using moving average"""
        try:
            # Pad signal for edge handling
            padded = np.pad(signal, window//2, mode='edge')
            # Apply moving average
            kernel = np.ones(window) / window
            smoothed = np.convolve(padded, kernel, mode='valid')
            return smoothed[:len(signal)]
        except:
            return signal
    
    # Base frequencies for different moods with BETTER synthesis
    if mood == "scary":
        # Deep atmospheric pad with filtered noise
        base_freq = 55  # A1 - very low
        audio = create_rich_tone(base_freq, t, harmonics=3) * 0.3
        
        # Add filtered white noise for texture
        noise = np.random.randn(len(t)) * 0.03
        audio += noise
        
        # Slow tremolo for tension
        tremolo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t)
        audio = audio * tremolo
        
    elif mood == "mysterious":
        # Soft ethereal pad
        base_freq = 220  # A3
        audio = create_rich_tone(base_freq, t, harmonics=6) * 0.2
        audio += create_rich_tone(base_freq * 1.5, t, harmonics=4) * 0.15  # Perfect fifth
        
        # Slow breathing envelope
        envelope = 0.4 + 0.6 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.08 * t))
        audio = audio * envelope
        
    elif mood == "calm":
        # Gentle piano-like tones with soft attack
        base_freq = 261.63  # C4
        audio = create_rich_tone(base_freq, t, harmonics=7) * 0.25
        audio += create_rich_tone(base_freq * 1.5, t, harmonics=5) * 0.18  # Perfect fifth
        audio += create_rich_tone(base_freq * 2, t, harmonics=4) * 0.12  # Octave
        
        # Gentle decay envelope
        envelope = np.exp(-t / duration * 2) * 0.5 + 0.5
        audio = audio * envelope
        
    elif mood == "energetic":
        # Brighter pad with rhythm
        base_freq = 130.81  # C3
        audio = create_rich_tone(base_freq, t, harmonics=8) * 0.3
        audio += create_rich_tone(base_freq * 1.25, t, harmonics=5) * 0.2  # Major third
        
        # Subtle rhythmic pulse
        pulse = 0.7 + 0.3 * (np.sin(2 * np.pi * 1.5 * t) > 0)
        audio = audio * pulse
        
    else:  # sad or default
        # Melancholic minor pad
        base_freq = 146.83  # D3
        audio = create_rich_tone(base_freq, t, harmonics=6) * 0.28
        audio += create_rich_tone(base_freq * 1.2, t, harmonics=4) * 0.20  # Minor third
        audio += create_rich_tone(base_freq * 1.5, t, harmonics=3) * 0.15  # Perfect fifth
        
        # Slow emotional swell
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.1 * t)
        audio = audio * envelope
    
    # Apply smoothing to make it sound less harsh
    audio = apply_smooth_filter(audio, window=100)
    
    # Normalize to prevent clipping
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.6  # Keep it quiet
    
    # Apply smooth fade in/out to avoid clicks
    fade_samples = int(sample_rate * 1.0)  # 1s fade for smoothness
    fade_in = np.linspace(0, 1, fade_samples) ** 2  # Quadratic fade sounds better
    fade_out = np.linspace(1, 0, fade_samples) ** 2
    
    audio[:fade_samples] *= fade_in
    audio[-fade_samples:] *= fade_out
    
    # Save as WAV
    try:
        sf.write(output_path, audio, sample_rate)
        print(f"[OK] Ambient music saved: {output_path}")
        return output_path
    except Exception as e:
        print(f"[ERROR] Failed to save music: {e}")
        return None


def get_mood_from_topic(topic: str) -> str:
   
    topic_lower = topic.lower()
    
    # Story keywords
    scary_keywords = ["страшн", "ужас", "мистик", "призрак", "кошмар", "жуть", "scary", "horror", "ghost"]
    mysterious_keywords = ["таинств", "загадк", "мистер", "странн", "необъяснимо", "mystery", "strange"]
    sad_keywords = ["груст", "печальн", "трагед", "потер", "расстава", "sad", "tragic"]
    energetic_keywords = ["энергичн", "драйв", "мотивац", "успех", "победа", "energy", "motivation"]
    
    if any(kw in topic_lower for kw in scary_keywords):
        return "scary"
    elif any(kw in topic_lower for kw in mysterious_keywords):
        return "mysterious"
    elif any(kw in topic_lower for kw in sad_keywords):
        return "sad"
    elif any(kw in topic_lower for kw in energetic_keywords):
        return "energetic"
    else:
        return "calm"


def mix_audio_with_background(
    voice_path: str,
    background_path: str,
    output_path: str,
    bg_volume: float = 0.15
) -> bool:
   
    try:
        from moviepy.editor import AudioFileClip, CompositeAudioClip
        
        print(f"[MUSIC] Mixing voice with background (volume: {int(bg_volume*100)}%)...")
        
        # Load audio files
        voice = AudioFileClip(voice_path)
        background = AudioFileClip(background_path)
        
        # Loop background to match voice duration if needed
        if background.duration < voice.duration:
            background = background.audio_loop(duration=voice.duration)
        else:
            background = background.subclip(0, voice.duration)
        
        # Reduce background volume so it doesn't overpower voice
        background = background.volumex(bg_volume)
        
        # Composite both tracks
        final_audio = CompositeAudioClip([voice, background])
        
        # Set fps for audio (required by MoviePy)
        final_audio.fps = voice.fps if hasattr(voice, 'fps') else 44100
        
        # Write to file
        final_audio.write_audiofile(output_path, fps=final_audio.fps, verbose=False, logger=None)
        
        voice.close()
        background.close()
        final_audio.close()
        
        print(f"[OK] Mixed audio saved: {output_path}")
        return True
        
    except Exception as e:
        print(f"[ERROR] Audio mixing failed: {e}")
        return False

