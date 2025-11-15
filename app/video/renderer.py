import os
import shlex
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List

import numpy as np
from moviepy.editor import (
    AudioFileClip,
    ColorClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    VideoFileClip,
    concatenate_videoclips,
)

from app.utils.subtitles import SubtitleLine, to_srt
from app.utils.image_gen import generate_image
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def _ensure_dir(path: str) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def _get_subtitle_for_time(subtitles: List[SubtitleLine], time: float) -> Optional[str]:
    """Get subtitle text for a specific time"""
    for sub in subtitles:
        if sub.start <= time < sub.end:
            return sub.text
    return None


def _draw_subtitles_on_frame(frame: np.ndarray, text: str, width: int, height: int, current_time: float = 0, subtitle_start: float = 0, subtitle_end: float = 0) -> np.ndarray:
    """
    Draw beautiful subtitles on a video frame using PIL.
    NO background, just elegant text with subtle outline.
    Returns frame with subtitles drawn.
    """
    if not text:
        return frame
    
    # Convert numpy array to PIL Image
    # MoviePy returns frames as uint8 RGB arrays
    if frame.dtype != np.uint8:
        frame = (frame * 255).astype(np.uint8)
    
    # Ensure frame is in correct format (H, W, 3)
    if len(frame.shape) == 3 and frame.shape[2] == 3:
        img = Image.fromarray(frame, 'RGB')
    else:
        # Fallback: convert to RGB
        img = Image.fromarray(frame).convert('RGB')
    
    draw = ImageDraw.Draw(img)
    
    # Beautiful subtitle style - larger for better visibility
    font_size = 72  # Larger font for better readability
    try:
        # Try to use a nice font
        font = ImageFont.truetype("arial.ttf", font_size)
        bold_font = ImageFont.truetype("arialbd.ttf", font_size)
    except:
        try:
            # Fallback to default font
            font = ImageFont.load_default()
            bold_font = font
        except:
            font = None
            bold_font = None
    
    # Split text by \N (line breaks) - but keep original text for highlighting
    original_text = text.replace('\\N', ' ').replace('\n', ' ').strip()  # Full text without line breaks for highlighting
    lines = text.split('\\N')
    if len(lines) == 1:
        lines = text.split('\n')  # Also try regular newline
    
    # Filter empty lines
    lines = [line.strip() for line in lines if line.strip()]
    
    if not lines:
        return np.array(img)
    
    # Check if text fits and adjust font size if needed
    max_text_width = int(width * 0.85)  # 85% of screen width (more margin to prevent overflow)
    if font:
        # Check EACH line separately and find the maximum width
        max_text_width_found = 0
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_width = bbox[2] - bbox[0]
            if line_width > max_text_width_found:
                max_text_width_found = line_width
        
        # If any line is too wide, reduce font size but keep minimum size
        min_font_size = 56  # Minimum font size for readability (increased from 44)
        if max_text_width_found > max_text_width:
            scale_factor = max_text_width / max_text_width_found
            new_font_size = int(font_size * scale_factor * 0.90)  # 90% to be safe
            # Don't go below minimum
            font_size = max(min_font_size, new_font_size)
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
                bold_font = ImageFont.truetype("arialbd.ttf", font_size)
            except:
                pass  # Keep default if can't resize
        
        # Re-check after font size adjustment - if still too wide, split into more lines
        new_lines = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_width = bbox[2] - bbox[0]
            if line_width > max_text_width:
                # Split long line into multiple lines instead of truncating
                words = line.split()
                current_line_words = []
                current_line = ""
                
                for word in words:
                    test_line = current_line + (" " if current_line else "") + word
                    bbox_test = draw.textbbox((0, 0), test_line, font=font)
                    test_width = bbox_test[2] - bbox_test[0]
                    
                    if test_width <= max_text_width:
                        # Word fits, add it to current line
                        current_line = test_line
                        current_line_words.append(word)
                    else:
                        # Word doesn't fit, start new line
                        if current_line:
                            new_lines.append(current_line)
                        current_line = word
                        current_line_words = [word]
                
                # Add remaining line
                if current_line:
                    new_lines.append(current_line)
            else:
                # Line fits, keep it as is
                new_lines.append(line)
        
        lines = new_lines
    
    # Calculate text position (bottom center, ~20% from bottom)
    y_start = int(height * 0.60)  # 60% from top = 40% from bottom
    line_height = font_size + 6 if font else 26
    total_height = len(lines) * line_height
    
    # Calculate progress through subtitle for the ENTIRE text (not per line)
    subtitle_duration = subtitle_end - subtitle_start
    if subtitle_duration > 0:
        progress = (current_time - subtitle_start) / subtitle_duration
        progress = max(0.0, min(1.0, progress))  # Clamp to [0, 1]
    else:
        progress = 0.0
    
    # Calculate highlighted characters for the ENTIRE original text
    total_chars_original = len(original_text)
    if total_chars_original > 0:
        highlighted_chars_total = int(total_chars_original * progress)
    else:
        highlighted_chars_total = 0
    
    # Build word-to-char mapping for entire text
    all_words_original = original_text.split()
    char_positions = {}  # word_index -> (start_char, end_char)
    char_pos = 0
    for word_idx, word in enumerate(all_words_original):
        char_positions[word_idx] = (char_pos, char_pos + len(word))
        char_pos += len(word) + 1  # +1 for space
    
    # Draw each line with word-by-word highlighting
    current_word_idx = 0  # Track position in all_words_original
    for i, line in enumerate(lines):
        y_pos = y_start + (i * line_height) - (total_height // 2)
        
        # Split line into words for drawing
        words = line.split()
        if not words:
            continue
        
        # Determine which words in this line should be highlighted
        # based on their position in the original text
        highlighted_words = []
        for word in words:
            if current_word_idx < len(all_words_original):
                word_start, word_end = char_positions[current_word_idx]
                # Word is highlighted if any part of it is within the highlighted range
                # Include word if its start is before highlighted_chars_total
                # OR if progress is very close to 1.0 (near end of subtitle), highlight all words
                is_highlighted = (word_start < highlighted_chars_total) or (progress >= 0.99)
                highlighted_words.append(is_highlighted)
                current_word_idx += 1
            else:
                highlighted_words.append(False)
        
        # Draw words one by one
        x_pos = width // 2  # Start from center, will adjust
        current_x = x_pos
        
        # First, calculate total width to center properly
        total_width = 0
        if font:
            for word in words:
                bbox = draw.textbbox((0, 0), word, font=font)
                word_width = bbox[2] - bbox[0]
                total_width += word_width
                if word != words[-1]:  # Add space width except for last word
                    total_width += font_size // 3  # Approximate space width
        else:
            total_width = len(line) * 7
        
        # Ensure text doesn't exceed screen width
        max_line_width = int(width * 0.85)  # 85% of screen width
        if total_width > max_line_width:
            # Scale down to fit
            scale = max_line_width / total_width
            total_width = max_line_width
        
        # Start position (centered, but ensure it doesn't go negative)
        current_x = max(10, (width - total_width) // 2)  # At least 10px margin from left
        
        # Draw each word
        for word_idx, word in enumerate(words):
            is_highlighted = highlighted_words[word_idx] if word_idx < len(highlighted_words) else False
            
            if font:
                bbox = draw.textbbox((0, 0), word, font=font)
                word_width = bbox[2] - bbox[0]
            else:
                word_width = len(word) * 7
            
            # Draw outline for word
            outline_thickness = 2  # Slightly thicker for better visibility
            for dx in [-outline_thickness, 0, outline_thickness]:
                for dy in [-outline_thickness, 0, outline_thickness]:
                    if dx != 0 or dy != 0:
                        draw.text((current_x + dx, y_pos + dy), word, fill=(0, 0, 0), font=font)
            
            # Draw word with color based on highlighting
            if is_highlighted:
                # Highlighted words: bright yellow/gold
                draw.text((current_x, y_pos), word, fill=(255, 215, 0), font=font)  # Gold color
            else:
                # Not yet spoken: white
                draw.text((current_x, y_pos), word, fill=(255, 255, 255), font=font)
            
            # Move to next word position
            current_x += word_width + (font_size // 3)  # Add space
    
    # Convert back to numpy array
    return np.array(img)


def _burn_subtitles_with_pil(
    video_path: str,
    subtitles: List[SubtitleLine],
    output_path: str,
    fps: int = 30
) -> bool:
    """
    Burn subtitles into video using PIL (no FFmpeg, no ImageMagick needed!).
    This method draws subtitles directly on video frames.
    """
    try:
        print(f"[SUBTITLES PIL] Loading video: {video_path}")
        video = VideoFileClip(video_path)
        width, height = video.size
        
        print(f"[SUBTITLES PIL] Video size: {width}x{height}, duration: {video.duration:.2f}s")
        print(f"[SUBTITLES PIL] Processing {len(subtitles)} subtitle entries...")
        
        # Process each frame - fl() expects function(get_frame, t)
        def make_frame_with_time(get_frame, t):
            # Get frame at time t
            frame = get_frame(t)
            
            # Get subtitle for this time (with timing info)
            subtitle_line = None
            for sub in subtitles:
                if sub.start <= t <= sub.end:
                    subtitle_line = sub
                    break
            
            if subtitle_line:
                # Draw subtitle on frame with timing for word highlighting
                frame = _draw_subtitles_on_frame(
                    frame, 
                    subtitle_line.text, 
                    width, 
                    height,
                    current_time=t,
                    subtitle_start=subtitle_line.start,
                    subtitle_end=subtitle_line.end
                )
            
            return frame.astype(np.uint8)
        
        # Create new video with subtitles
        print(f"[SUBTITLES PIL] Creating video with subtitles...")
        final_video = video.fl(make_frame_with_time)
        
        # Keep original audio
        final_video = final_video.set_audio(video.audio)
        
        # Write output
        print(f"[SUBTITLES PIL] Rendering video to {output_path}...")
        final_video.write_videofile(
            output_path,
            fps=fps,
            codec="libx264",
            audio_codec="aac",
            threads=0,  # Use all cores
            preset="ultrafast",
            bitrate="3000k",  # Lower bitrate for speed
            ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "28", "-bf", "0", "-threads", "0"],  # Fast encoding
            verbose=False,
            logger=None,
        )
        
        final_video.close()
        video.close()
        
        print(f"[SUBTITLES PIL] ✓ Subtitles burned successfully!")
        return True
        
    except Exception as e:
        print(f"[ERROR] PIL subtitle burn failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def _create_gradient_background(width: int, height: int, scene_index: int, output_path: str) -> str:
    """Create beautiful gradient background for a scene"""
    # Beautiful gradient color combinations
    gradient_palettes = [
        [(102, 126, 234), (118, 75, 162)],  # Purple to violet
        [(255, 95, 109), (255, 195, 113)],  # Coral to peach
        [(67, 233, 123), (56, 249, 215)],   # Mint to cyan
        [(250, 208, 196), (255, 209, 255)], # Rose to pink
        [(52, 148, 230), (236, 110, 173)],  # Blue to pink
        [(74, 144, 226), (180, 128, 255)],  # Ocean blue to lavender
        [(255, 119, 115), (255, 180, 128)], # Red to orange
        [(180, 101, 218), (207, 139, 243)], # Purple gradient
        [(52, 211, 153), (168, 237, 234)],  # Teal gradient
        [(251, 176, 59), (255, 224, 102)],  # Gold gradient
    ]
    
    palette = gradient_palettes[scene_index % len(gradient_palettes)]
    
    # Create gradient
    img = Image.new('RGB', (width, height))
    draw = ImageDraw.Draw(img)
    
    # Vertical gradient
    r1, g1, b1 = palette[0]
    r2, g2, b2 = palette[1]
    
    for y in range(height):
        ratio = y / height
        r = int(r1 + (r2 - r1) * ratio)
        g = int(g1 + (g2 - g1) * ratio)
        b = int(b1 + (b2 - b1) * ratio)
        draw.line([(0, y), (width, y)], fill=(r, g, b))
    
    img.save(output_path, quality=95)
    return output_path


def _make_background(
    video_path: Optional[str],
    image_path: Optional[str],
    size: Tuple[int, int],
    duration: float,
) -> CompositeVideoClip:
    W, H = size
    if video_path and Path(video_path).exists():
        bg = VideoFileClip(video_path).without_audio()
        target_ratio = W / H
        vw, vh = bg.size
        vr = vw / vh
        if vr > target_ratio:
            new_w = int(vh * target_ratio)
            x1 = (vw - new_w) // 2
            bg = bg.crop(x1=x1, y1=0, x2=x1 + new_w, y2=vh)
        else:
            new_h = int(vw / target_ratio)
            y1 = (vh - new_h) // 2
            bg = bg.crop(x1=0, y1=y1, x2=vw, y2=y1 + new_h)
        bg = bg.resize((W, H))
        if duration:
            bg = bg.loop(duration=duration)
        return bg

    if image_path and Path(image_path).exists():
        img = ImageClip(image_path).resize(height=H)
        img = img.resize(width=W) if img.w != W else img
        img = img.set_duration(duration).fx(
            lambda clip: clip.resize(lambda t: 1.05 + 0.02 * np.sin(t))
        )
        return img

    bg = ColorClip(size=size, color=(18, 18, 18)).set_duration(duration)
    return bg


def render_vertical_video(
    background_video: Optional[str],
    background_image: Optional[str],
    voice_mp3: str,
    subtitles: List[SubtitleLine],
    output_dir: str,
    base_name: str,
    fps: int = 30,
    scene_prompts: Optional[List[str]] = None,
    burn_subtitles: bool = True,
    model_id: str = "sd15",
    existing_images: Optional[List[str]] = None,
) -> Tuple[str, Optional[str], str]:
    _ensure_dir(output_dir)
    W, H = 1080, 1920

    audio = AudioFileClip(voice_mp3)
    duration = float(audio.duration)

    if not background_video and not background_image and scene_prompts:
        import time
        import gc
        
        clips = []
        scene_duration = duration / len(scene_prompts) if scene_prompts else duration
        colors = [(75, 0, 130), (138, 43, 226), (72, 61, 139), (123, 104, 238)]
        
        for i, prompt in enumerate(scene_prompts):
            # Force cleanup BEFORE each generation
            gc.collect()
            
            img_path = None
            
            # Use existing image if provided, otherwise generate new one
            if existing_images and i < len(existing_images) and existing_images[i]:
                img_path = existing_images[i]
                print(f"Scene {i+1}: Using existing image: {os.path.basename(img_path)}")
            else:
                try:
                    print(f"Scene {i+1}/{len(scene_prompts)}: Generating AI image...")
                    img_path = generate_image(prompt, output_dir, width=W, height=H, model_id=model_id)
                    print(f"Scene {i+1}: Image OK")
                except Exception as e:
                    print(f"Scene {i+1}: Failed - {e}")
            
            if img_path and os.path.exists(img_path):
                # Create VIDEO-LIKE effects from static image (like Sora!)
                img_clip = ImageClip(img_path)
                img_clip = img_clip.resize((int(W * 1.3), int(H * 1.3)))  # Bigger for zoom
                
                # Apply video-like motion effects
                effect_type = i % 4
                
                if effect_type == 0:
                    # Slow zoom in (Ken Burns effect)
                    img_clip = img_clip.resize(lambda t: 1.0 + 0.3 * (t / scene_duration))
                    img_clip = img_clip.set_position(('center', 'center'))
                elif effect_type == 1:
                    # Pan left to right
                    img_clip = img_clip.set_position(
                        lambda t: (int(-W * 0.3 * (1 - t / scene_duration)), 0)
                    )
                elif effect_type == 2:
                    # Zoom out
                    img_clip = img_clip.resize(lambda t: 1.3 - 0.3 * (t / scene_duration))
                    img_clip = img_clip.set_position(('center', 'center'))
                else:
                    # Pan top to bottom
                    img_clip = img_clip.set_position(
                        lambda t: (0, int(-H * 0.3 * (1 - t / scene_duration)))
                    )
                
                # Crop to final size and set duration
                img_clip = img_clip.crop(x_center=W//2, y_center=H//2, width=W, height=H)
                img_clip = img_clip.set_duration(scene_duration)
                
                # Add crossfade transition
                img_clip = img_clip.fadein(0.3).fadeout(0.3)
                
                clips.append(img_clip)
                print(f"Scene {i+1}: Video effect applied (type: {effect_type})")
            else:
                # Gradient fallback with animation
                print(f"Scene {i+1}: Using animated gradient")
                gradient_path = str(Path(output_dir) / f"gradient_{i}.jpg")
                _create_gradient_background(W, H, i, gradient_path)
                
                grad_clip = ImageClip(gradient_path)
                grad_clip = grad_clip.resize((int(W * 1.2), int(H * 1.2)))
                grad_clip = grad_clip.resize(lambda t: 1.0 + 0.2 * np.sin(t * 2))
                grad_clip = grad_clip.set_position(('center', 'center'))
                grad_clip = grad_clip.crop(x_center=W//2, y_center=H//2, width=W, height=H)
                grad_clip = grad_clip.set_duration(scene_duration)
                grad_clip = grad_clip.fadein(0.3).fadeout(0.3)
                clips.append(grad_clip)
            
            # Pause between generations to prevent memory overflow
            if i < len(scene_prompts) - 1:
                time.sleep(2)
        
        print(f"Total video clips created: {len(clips)}")
        
        if clips:
            bg = concatenate_videoclips(clips, method="compose")
        else:
            bg = _make_background(None, None, (W, H), duration)
    elif not background_video and not background_image and not scene_prompts:
        # Fast mode - instant gradients with animation
        print("[INFO] Fast mode: Creating animated gradient backgrounds")
        clips = []
        num_scenes = 10
        scene_duration = duration / num_scenes
        
        for i in range(num_scenes):
            gradient_path = str(Path(output_dir) / f"gradient_{i}.jpg")
            _create_gradient_background(W, H, i, gradient_path)
            
            grad_clip = ImageClip(gradient_path)
            grad_clip = grad_clip.resize((int(W * 1.2), int(H * 1.2)))
            grad_clip = grad_clip.resize(lambda t: 1.0 + 0.2 * np.sin(t * 2))
            grad_clip = grad_clip.set_position(('center', 'center'))
            grad_clip = grad_clip.crop(x_center=W//2, y_center=H//2, width=W, height=H)
            grad_clip = grad_clip.set_duration(scene_duration)
            grad_clip = grad_clip.fadein(0.3).fadeout(0.3)
            clips.append(grad_clip)
        
        bg = concatenate_videoclips(clips, method="compose")
    else:
        bg = _make_background(background_video, background_image, (W, H), duration)

    video = bg.set_audio(CompositeAudioClip([audio]))
    out_no_subs = str(Path(output_dir) / f"{base_name}_nosubs.mp4")
    out_srt = str(Path(output_dir) / f"{base_name}.srt")
    out_with_subs = str(Path(output_dir) / f"{base_name}.mp4")

    # Create SRT with line breaks for long text
    srt_blocks = []
    for line in subtitles:
        # Break long text into 2-3 lines for better readability
        # Smaller max_chars_per_line to ensure text fits on screen
        formatted_text = _break_subtitle_text(line.text, max_chars_per_line=28)
        srt_blocks.append(
            f"{line.index}\n{_format_srt_time(line.start)} --> {_format_srt_time(line.end)}\n{formatted_text}\n"
        )
    srt_text = "\n".join(srt_blocks)
    
    with open(out_srt, "w", encoding="utf-8") as f:
        f.write(srt_text)
    
    print(f"[SUBTITLES] Created SRT file with {len(subtitles)} entries")
    print(f"[SUBTITLES] SRT file path: {out_srt}")
    print(f"[SUBTITLES] SRT file exists: {os.path.exists(out_srt)}")
    print(f"[SUBTITLES] burn_subtitles parameter: {burn_subtitles}")

    video.write_videofile(
        out_no_subs,
        fps=fps,
        codec="libx264",
        audio_codec="aac",
        threads=0,  # Use all cores
        preset="ultrafast",  # Fast rendering
        bitrate="3000k",  # Lower bitrate for speed
        ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "28", "-bf", "0", "-threads", "0"],  # Fast encoding
        verbose=False,
        logger=None,
    )

    burned_ok = False
    print(f"[SUBTITLES] burn_subtitles flag: {burn_subtitles}")
    if burn_subtitles:
        print(f"[SUBTITLES] Starting subtitle burn with PIL (no FFmpeg needed!)...")
        try:
            # Use PIL to burn subtitles - 100% reliable, no FFmpeg needed!
            burned_ok = _burn_subtitles_with_pil(
                video_path=out_no_subs,
                subtitles=subtitles,
                output_path=out_with_subs,
                fps=fps
            )
            
            if burned_ok:
                print(f"[SUBTITLES] ✓ Subtitles burned successfully with PIL!")
            else:
                print(f"[WARN] PIL subtitle burn failed, but video without subs is available")
        except Exception as e:
            print(f"[WARN] Failed to burn subtitles with PIL: {e}")
            import traceback
            traceback.print_exc()

    audio.close()
    bg.close()
    video.close()

    print(f"[SUBTITLES] Final status: burned_ok={burned_ok}")
    print(f"[SUBTITLES] Returning: nosubs={out_no_subs}, burned={out_with_subs if burned_ok else None}, srt={out_srt}")
    
    return out_no_subs, (out_with_subs if burned_ok else None), out_srt


def render_music_video(
    music_path: str,
    scene_prompts: List[str],
    transition_style: str,
    output_dir: str,
    base_name: str,
    fps: int = 30,
    lyrics_segments: List[tuple] = None,
    darken_amount: float = 0.5,
    model_id: str = "sd15",
    existing_images: List[str] = None  # NEW: pre-generated images
) -> str:
    """
    Render music video with transitions, effects, and optional lyrics subtitles
    
    lyrics_segments: List of (start_time, end_time, text) tuples from Whisper
    darken_amount: 0.0-1.0, how much to darken images for subtitle readability
    """
    _ensure_dir(output_dir)
    W, H = 1080, 1920
    
    audio = AudioFileClip(music_path)
    duration = float(audio.duration)
    
    # Use pre-generated images or generate new ones
    if existing_images:
        print(f"[INFO] Using {len(existing_images)} pre-generated images...")
    else:
        print(f"[INFO] Generating {len(scene_prompts)} images...")
    
    clips = []
    scene_duration = duration / len(scene_prompts)
    
    for i, prompt in enumerate(scene_prompts):
        # Use existing image or generate new one
        if existing_images and i < len(existing_images) and existing_images[i]:
            img_path = existing_images[i]
            print(f"[INFO] Using pre-generated image for scene {i+1}")
        else:
            img_path = generate_image(prompt, output_dir, width=W, height=H, model_id=model_id)
        
        if img_path and os.path.exists(img_path):
            # Darken image for subtitle readability
            if lyrics_segments and darken_amount > 0:
                from PIL import Image, ImageEnhance
                img = Image.open(img_path)
                enhancer = ImageEnhance.Brightness(img)
                img = enhancer.enhance(1.0 - darken_amount)  # 0.5 = 50% darker
                darkened_path = img_path.replace(".jpg", "_dark.jpg")
                img.save(darkened_path, quality=95)
                img_clip = ImageClip(darkened_path).set_duration(scene_duration)
            else:
                img_clip = ImageClip(img_path).set_duration(scene_duration)
            
            # Resize image LARGER than screen (1.8x) to avoid black bars during effects
            # This gives us room for zoom/pan without showing edges
            img_clip = img_clip.resize((int(W * 1.8), int(H * 1.8)))
            
            # Apply PROFESSIONAL CINEMATIC effects (no black bars!)
            effect_type = i % 6
            
            if effect_type == 0:
                # Slow zoom in (Ken Burns) - always fills screen
                img_clip = img_clip.resize(lambda t: 1.0 + 0.15 * (t / scene_duration))
                img_clip = img_clip.set_position(('center', 'center'))
                
            elif effect_type == 1:
                # Zoom out - always fills screen
                img_clip = img_clip.resize(lambda t: 1.8 - 0.15 * (t / scene_duration))
                img_clip = img_clip.set_position(('center', 'center'))
                
            elif effect_type == 2:
                # Pan vertical - smooth vertical movement
                img_clip = img_clip.set_position(
                    lambda t: ('center', int(-H * 0.2 + H * 0.2 * (t / scene_duration)))
                )
                
            elif effect_type == 3:
                # Pan horizontal with zoom - dynamic movement
                img_clip = img_clip.resize(lambda t: 1.5 + 0.1 * (t / scene_duration))
                img_clip = img_clip.set_position(
                    lambda t: (int(-W * 0.2 + W * 0.2 * (t / scene_duration)), 'center')
                )
                
            elif effect_type == 4:
                # Diagonal pan - smooth diagonal movement
                img_clip = img_clip.set_position(
                    lambda t: (
                        int(-W * 0.2 + W * 0.2 * (t / scene_duration)),
                        int(-H * 0.15 + H * 0.15 * (t / scene_duration))
                    )
                )
                
            else:
                # Subtle pulse (zoom in-out-in) - breathing effect
                img_clip = img_clip.resize(
                    lambda t: 1.4 + 0.1 * abs(2 * (t / scene_duration) - 1)
                )
                img_clip = img_clip.set_position(('center', 'center'))
            
            # Set duration
            img_clip = img_clip.set_duration(scene_duration)
            
            # Create black background and composite (ensures no black bars)
            bg_clip = ColorClip(size=(W, H), color=(0, 0, 0)).set_duration(scene_duration)
            img_clip = CompositeVideoClip([bg_clip, img_clip], size=(W, H))
            
            # Add smooth fade transitions
            img_clip = img_clip.fadein(0.6).fadeout(0.6)
            
            clips.append(img_clip)
        else:
            # Fallback to colored background with pulsing
            colors = [(138, 43, 226), (72, 61, 139), (123, 104, 238), (75, 0, 130)]
            color = colors[i % len(colors)]
            color_clip = ColorClip(size=(W, H), color=color).set_duration(scene_duration)
            color_clip = color_clip.fadein(0.5).fadeout(0.5)
            clips.append(color_clip)
    
    # Concatenate with PROFESSIONAL crossfade transitions
    print(f"[VIDEO] Creating cinematic montage with {len(clips)} clips...")
    
    # Create smooth crossfade transitions between clips
    crossfade_duration = 0.6  # Оптимальная длительность для плавности
    
    if len(clips) == 0:
        # Fallback: empty video
        final_video = ColorClip(size=(W, H), color=(0, 0, 0), duration=1.0)
        final_video = final_video.set_audio(audio)
    elif len(clips) == 1:
        # Single clip - just add audio
        final_video = clips[0]
        final_video = final_video.set_audio(audio)
    else:
        # Multiple clips - create crossfade transitions
        final_clips = []
        
        for i, clip in enumerate(clips):
            if i == 0:
                # Первый клип - только fade in
                final_clips.append(clip)
            else:
                # Все остальные клипы - crossfade с предыдущим
                # Сдвигаем клип назад на длительность crossfade для overlap
                clip = clip.set_start(final_clips[-1].end - crossfade_duration)
                final_clips.append(clip)
        
        print(f"[VIDEO] Compositing {len(final_clips)} clips with {crossfade_duration}s crossfade...")
        final_video = CompositeVideoClip(final_clips, size=(W, H))
        
        # Trim to audio duration (might be slightly longer due to crossfades)
        final_video = final_video.subclip(0, min(final_video.duration, duration))
        final_video = final_video.set_audio(audio)
    
    # Render video without subtitles first (TextClip requires ImageMagick)
    out_path_nosubs = str(Path(output_dir) / f"{base_name}_nosubs.mp4")
    out_path = str(Path(output_dir) / f"{base_name}.mp4")
    
    print("[INFO] Rendering music video...")
    final_video.write_videofile(
        out_path_nosubs,
        fps=fps,
        codec="libx264",
        audio_codec="aac",
        threads=0,  # Use all cores
        preset="ultrafast",  # Fast encoding
        bitrate="3000k",  # Lower bitrate for speed
        ffmpeg_params=["-pix_fmt", "yuv420p", "-crf", "28", "-bf", "0", "-threads", "0"],  # Fast encoding
        verbose=False,
        logger=None,
    )
    
    audio.close()
    final_video.close()
    
    # Add lyrics subtitles with FFmpeg if provided (avoids ImageMagick requirement)
    print(f"[DEBUG] lyrics_segments: {lyrics_segments}")
    print(f"[DEBUG] lyrics_segments type: {type(lyrics_segments)}")
    print(f"[DEBUG] lyrics_segments length: {len(lyrics_segments) if lyrics_segments else 0}")
    
    srt_path = None  # Initialize outside
    
    if lyrics_segments and len(lyrics_segments) > 0:
        print(f"[INFO] Adding {len(lyrics_segments)} subtitle segments with PIL (same as text mode)...")
        
        # Convert lyrics_segments to SubtitleLine objects for PIL burning
        subtitle_lines = []
        for i, (start, end, text) in enumerate(lyrics_segments):
            # Break long text into 2-3 lines using the same function as text mode
            formatted_text = _break_subtitle_text(text, max_chars_per_line=28)
            subtitle_line = SubtitleLine(
                index=i + 1,
                start=start,
                end=end,
                text=formatted_text
            )
            subtitle_lines.append(subtitle_line)
            print(f"[SUBTITLES] Segment {i+1}: {start:.2f}s-{end:.2f}s: {formatted_text[:60]}")
        
        # Create SRT file for download
        srt_path = str(Path(output_dir) / f"{base_name}.srt")
        with open(srt_path, "w", encoding="utf-8") as srt_file:
            for sub in subtitle_lines:
                srt_file.write(f"{sub.index}\n")
                srt_file.write(f"{_format_srt_time(sub.start)} --> {_format_srt_time(sub.end)}\n")
                srt_file.write(f"{sub.text}\n\n")
        
        print(f"[SUBTITLES] SRT file created: {srt_path}")
        
        # Burn subtitles with PIL (same method as text mode)
        print(f"[SUBTITLES] Starting subtitle burn with PIL (no FFmpeg needed!)...")
        burned_ok = _burn_subtitles_with_pil(
            video_path=out_path_nosubs,
            subtitles=subtitle_lines,
            output_path=out_path,
            fps=fps
        )
        
        if burned_ok:
            print(f"[SUBTITLES] ✓ Subtitles burned successfully with PIL!")
        else:
            print(f"[WARN] PIL subtitle burn failed, using video without subs")
            import shutil
            shutil.copy(out_path_nosubs, out_path)
    else:
        # No subtitles - just copy
        print(f"[INFO] No subtitles requested")
        import shutil
        shutil.copy(out_path_nosubs, out_path)
    
    print(f"[OK] Music video saved: {out_path}")
    print(f"[OK] No-subs video: {out_path_nosubs}")
    if srt_path and os.path.exists(srt_path):
        print(f"[OK] SRT file: {srt_path}")
    
    # Return paths: video_with_subs, video_nosubs, srt_file
    return out_path, out_path_nosubs, srt_path


def _format_srt_time(seconds: float) -> str:
    """Convert seconds to SRT timestamp format: HH:MM:SS,mmm"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds % 1) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _break_subtitle_text(text: str, max_chars_per_line: int = 28) -> str:
    """
    Break subtitle text into 2-3 lines to ensure it fits on screen.
    Uses smaller max_chars_per_line to prevent text from overflowing.
    Tries to break at word boundaries, aiming for roughly equal length lines.
    Returns text with \\N for line breaks (SRT format).
    """
    text = text.strip()
    
    # Split into words
    words = text.split()
    
    # If very short (1-2 words), return as is
    if len(words) <= 2:
        return text
    
    # Calculate target length per line (smaller to ensure fit)
    total_chars = len(text)
    # Use smaller target to ensure text fits - prefer more lines over truncation
    target_per_line = max(18, min(max_chars_per_line - 3, total_chars // 2))  # At least 18, but leave margin
    
    # Find best break point for 2 lines (aim for middle, but respect word boundaries)
    line1_words = []
    best_break = len(words) // 2  # Start from middle
    
    # Try to find break point around middle that gives roughly equal lines
    for i in range(max(1, best_break - 2), min(len(words) - 1, best_break + 3)):
        test_line1 = words[:i]
        test_line1_text = ' '.join(test_line1)
        test_line2_text = ' '.join(words[i:])
        
        # Check if both lines fit within target
        if len(test_line1_text) <= target_per_line + 5 and len(test_line2_text) <= target_per_line + 5:
            # Check if they're roughly balanced
            diff = abs(len(test_line1_text) - len(test_line2_text))
            if diff <= 12:  # Lines are roughly balanced
                line1_words = test_line1
                break
    
    # If we didn't find a balanced break, use middle point
    if not line1_words:
        line1_words = words[:max(1, len(words) // 2)]
    
    # Create lines
    line1 = ' '.join(line1_words)
    line2_words = words[len(line1_words):]
    line2 = ' '.join(line2_words) if line2_words else ""
    
    # Check if second line is still too long - split it too
    if line2 and len(line2) > max_chars_per_line:
        line2_words_split = line2.split()
        if len(line2_words_split) > 2:
            # Split second line in half
            mid = len(line2_words_split) // 2
            line2_part1 = ' '.join(line2_words_split[:mid])
            line2_part2 = ' '.join(line2_words_split[mid:])
            return f"{line1}\\N{line2_part1}\\N{line2_part2}"
    
    # If we have 2 lines, return them
    if line2:
        return f"{line1}\\N{line2}"
    
    # Fallback: if couldn't split, return as is
    return text


