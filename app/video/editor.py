"""
Video editing functions for montage mode:
- Auto-trim video
- Extract subtitles from speech
- Add picture-in-picture overlay
- Apply montage effects
- Auto-generate engaging viral content
"""
import os
from pathlib import Path
from typing import Optional, Tuple, List
import numpy as np

from moviepy.editor import (
    VideoFileClip,
    CompositeVideoClip,
    AudioFileClip,
    ColorClip,
    ImageClip,
)
from app.utils.subtitles import SubtitleLine
from app.utils.transcribe import transcribe_audio
from app.utils.image_gen import generate_image


def auto_trim_video(
    video_path: str,
    output_path: str,
    target_duration: Optional[float] = None,
    start_time: float = 0,
    end_time: Optional[float] = None
) -> str:
    """
    Auto-trim video to optimal length.
    If target_duration is None, uses the entire video or end_time.
    """
    video = VideoFileClip(video_path)
    
    # Determine trim boundaries
    if end_time is None:
        end_time = video.duration
    
    if target_duration:
        # Trim to target duration from start
        end_time = min(start_time + target_duration, video.duration)
    
    # Trim video
    trimmed = video.subclip(start_time, end_time)
    trimmed.write_videofile(output_path, verbose=False, logger=None)
    
    video.close()
    trimmed.close()
    
    return output_path


def extract_subtitles_from_video(
    video_path: str,
    language: str = "ru"
) -> List[SubtitleLine]:
    """
    Extract subtitles from video audio using Whisper.
    Returns list of SubtitleLine objects.
    """
    # Extract audio from video
    video = VideoFileClip(video_path)
    audio_path = str(Path(video_path).with_suffix('.wav'))
    video.audio.write_audiofile(audio_path, verbose=False, logger=None)
    video.close()
    
    # Transcribe audio
    segments = transcribe_audio(audio_path, language=language)
    
    # Convert to SubtitleLine objects
    subtitles = []
    for i, (start, end, text) in enumerate(segments, 1):
        subtitles.append(SubtitleLine(
            index=i,
            start=start,
            end=end,
            text=text
        ))
    
    # Clean up temporary audio file
    if os.path.exists(audio_path):
        os.remove(audio_path)
    
    return subtitles


def add_picture_in_picture(
    main_video_path: str,
    overlay_video_path: str,
    output_path: str,
    position: str = "bottom",  # "top", "bottom", "center"
    overlay_size: Tuple[int, int] = None,  # None = full width split screen
    margin: int = 0
) -> str:
    """
    Add overlay video (split screen or picture-in-picture).
    If overlay_size is None, creates split screen (full width).
    Position: "top", "bottom", "center"
    """
    print(f"[PIP] Loading main video: {main_video_path}")
    main_video = VideoFileClip(main_video_path)
    print(f"[PIP] Loading overlay video: {overlay_video_path}")
    overlay_video = VideoFileClip(overlay_video_path)
    
    # Remove audio from overlay video (viral content should be silent)
    overlay_video = overlay_video.without_audio()
    
    main_w, main_h = main_video.size
    main_duration = main_video.duration
    overlay_duration = overlay_video.duration
    
    print(f"[PIP] Main video: {main_w}x{main_h}, duration: {main_duration:.2f}s")
    print(f"[PIP] Overlay video: {overlay_video.size}, duration: {overlay_duration:.2f}s")
    
    # Determine overlay size and position
    # Store overlay_w and overlay_h for later use in FFmpeg
    if overlay_size is None:
        # Small overlay mode - overlay is small but full width at bottom
        overlay_h = int(main_h * 0.33)  # Overlay takes ~30% of height (increased from 15%)
        overlay_w = main_w  # Full width from left to right
        # Ensure dimensions are even (required for h264 codec)
        overlay_w = overlay_w if overlay_w % 2 == 0 else overlay_w - 1
        overlay_h = overlay_h if overlay_h % 2 == 0 else overlay_h - 1
        overlay_video = overlay_video.resize((overlay_w, overlay_h))
        
        if position == "bottom":
            # Overlay at bottom, main video visible above (full size)
            overlay_video = overlay_video.set_position((0, main_h - overlay_h))
            # Main video stays full size, overlay is on top of it
        elif position == "top":
            overlay_video = overlay_video.set_position((0, 0))
        else:  # center
            overlay_video = overlay_video.set_position((0, (main_h - overlay_h) // 2))
    else:
        # Picture-in-picture mode (small window)
        overlay_w, overlay_h = overlay_size
        # Ensure dimensions are even (required for h264 codec)
        overlay_w = overlay_w if overlay_w % 2 == 0 else overlay_w - 1
        overlay_h = overlay_h if overlay_h % 2 == 0 else overlay_h - 1
        overlay_video = overlay_video.resize((overlay_w, overlay_h))
        
        if position == "top":
            x_pos = margin
            y_pos = margin
        elif position == "bottom":
            x_pos = margin
            y_pos = main_h - overlay_h - margin
        elif position == "center":
            x_pos = (main_w - overlay_w) // 2
            y_pos = (main_h - overlay_h) // 2
        else:
            x_pos = margin
            y_pos = main_h - overlay_h - margin
        
        overlay_video = overlay_video.set_position((x_pos, y_pos))
    
    # Store overlay dimensions for FFmpeg (they're now guaranteed to be defined and even)
    overlay_w_final = overlay_w
    overlay_h_final = overlay_h
    
    # Set durations - ensure both videos match main duration
    overlay_video = overlay_video.set_duration(main_duration)
    main_video = main_video.set_duration(main_duration)
    
    # Note: Looping will be handled by FFmpeg later, so we don't need to loop here
    # Just ensure overlay has correct duration (will be trimmed/looped by FFmpeg)
    if overlay_duration < main_duration:
        print(f"[PIP] Overlay is shorter ({overlay_duration:.2f}s < {main_duration:.2f}s), will loop with FFmpeg...")
    
    # Ensure overlay FPS matches main video FPS to avoid stuttering
    main_fps = main_video.fps if hasattr(main_video, 'fps') and main_video.fps else 30
    overlay_fps = overlay_video.fps if hasattr(overlay_video, 'fps') and overlay_video.fps else 30
    
    # Round FPS to avoid floating point issues
    main_fps = round(main_fps, 2)
    overlay_fps = round(overlay_fps, 2)
    
    if abs(overlay_fps - main_fps) > 0.1:  # Only adjust if difference is significant
        print(f"[PIP] Adjusting overlay FPS from {overlay_fps} to {main_fps}...")
        overlay_video = overlay_video.set_fps(main_fps)
    else:
        print(f"[PIP] FPS match: {overlay_fps} ≈ {main_fps}, no adjustment needed")
    
    # Composite videos - main video full size, overlay on top
    print(f"[PIP] Compositing videos...")
    # Ensure both videos have proper duration and fps before compositing
    overlay_video = overlay_video.set_duration(main_duration)
    
    # Ensure main video has proper size (duration and fps already set above)
    if main_video.size != (main_w, main_h):
        main_video = main_video.resize((main_w, main_h))
    
    # Ensure overlay has proper fps (duration already set above)
    overlay_video = overlay_video.set_fps(main_fps)
    
    # Use FFmpeg directly for more reliable compositing (avoids MoviePy CompositeVideoClip issues)
    print(f"[PIP] Using FFmpeg for compositing (more reliable)...")
    
    # Save temporary files for FFmpeg
    import tempfile
    import subprocess
    import shutil
    temp_dir = tempfile.mkdtemp()
    main_temp = os.path.join(temp_dir, "main.mp4")
    overlay_temp = os.path.join(temp_dir, "overlay.mp4")
    
    # Find FFmpeg
    ffmpeg_path = shutil.which('ffmpeg')
    if not ffmpeg_path:
        try:
            import imageio_ffmpeg
            ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        except:
            raise RuntimeError("FFmpeg not found")
    
    # Write main video to temp file using MoviePy
    print(f"[PIP] Writing main video to temp file...")
    main_video.write_videofile(
        main_temp,
        codec='libx264',
        audio_codec='aac',
        fps=main_fps,
        verbose=False,
        logger=None,
        preset='ultrafast',
        bitrate='3000k',
        ffmpeg_params=['-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0', '-movflags', '+faststart', '-crf', '28', '-threads', '0'],
        threads=0
    )
    
    # Write overlay video using FFmpeg directly (more reliable than MoviePy for problematic clips)
    print(f"[PIP] Writing overlay video to temp file using FFmpeg...")
    # Use original overlay file path - process it directly with FFmpeg
    overlay_source = overlay_video_path
    
    # Use FFmpeg to process overlay: resize, set fps, remove audio
    # Note: The overlay video should already be looped from generate_viral_content_video
    # So we just need to resize and trim to match main video duration
    print(f"[PIP] Processing overlay: resize to {overlay_w_final}x{overlay_h_final}, FPS={main_fps}, duration={main_duration}s")
    
    # Simple approach: just resize and trim (video already looped)
    # Stretch to full width and height (no aspect ratio preservation) to fill entire overlay area
    # Ensure scale filter produces even dimensions
    loop_cmd = [
        ffmpeg_path, '-y',
        '-i', overlay_source,
        '-vf', f'scale={overlay_w_final}:{overlay_h_final}:flags=neighbor,fps={main_fps}',  # Stretch to exact size, no padding
        '-t', str(main_duration),  # Trim to main_duration
        '-an',  # No audio
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-crf', '28',
        '-bf', '0',
        '-pix_fmt', 'yuv420p',
        '-g', '30',
        '-movflags', '+faststart',
        '-threads', '0',
        overlay_temp
    ]
    
    print(f"[PIP] Running FFmpeg command for overlay processing...")
    result = subprocess.run(loop_cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')
    if result.returncode != 0:
        print(f"[ERROR] FFmpeg overlay conversion failed (return code: {result.returncode})")
        print(f"[ERROR] FFmpeg stderr (last 500 chars):\n{result.stderr[-500:]}")
        print(f"[ERROR] FFmpeg stdout (last 500 chars):\n{result.stdout[-500:]}")
        
        # Fallback: even simpler - just scale without pad
        print(f"[PIP] Trying simpler fallback (scale only)...")
        simple_cmd = [
            ffmpeg_path, '-y',
            '-i', overlay_source,
            '-vf', f'scale={overlay_w_final}:{overlay_h_final},fps={main_fps}',
            '-t', str(main_duration),
            '-an',
            '-c:v', 'libx264',
            '-preset', 'ultrafast',
            '-crf', '28',
            '-bf', '0',
            '-pix_fmt', 'yuv420p',
            '-g', '30',
            '-movflags', '+faststart',
            '-threads', '0',
            overlay_temp
        ]
        result = subprocess.run(simple_cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')
        if result.returncode != 0:
            print(f"[ERROR] Simple fallback also failed: {result.stderr[-1000:]}")
            raise RuntimeError(f"Failed to process overlay video. FFmpeg error: {result.stderr[-500:]}")
        else:
            print(f"[PIP] Simple fallback succeeded!")
    
    # Close clips
    main_video.close()
    overlay_video.close()
    
    # Use FFmpeg to composite videos
    print(f"[PIP] Compositing with FFmpeg...")
    
    # Get overlay position
    if position == "bottom":
        overlay_y = main_h - overlay_h
    elif position == "top":
        overlay_y = 0
    else:  # center
        overlay_y = (main_h - overlay_h) // 2
    
    # FFmpeg filter: overlay overlay_video on main_video at position (0, overlay_y)
    # Format: [0:v][1:v]overlay=0:{overlay_y}[v]
    filter_complex = f"[0:v][1:v]overlay=0:{overlay_y}[v]"
    
    # FFmpeg command
    cmd = [
        ffmpeg_path, '-y',
        '-i', main_temp,
        '-i', overlay_temp,
        '-filter_complex', filter_complex,
        '-map', '[v]',
        '-map', '0:a?',  # Map audio from main video if exists
        '-c:v', 'libx264',
        '-preset', 'ultrafast',
        '-crf', '28',
        '-bf', '0',
        '-pix_fmt', 'yuv420p',
        '-g', '30',
        '-movflags', '+faststart',
        '-threads', '0',
        '-c:a', 'aac',
        output_path
    ]
    
    print(f"[PIP] Running FFmpeg command...")
    result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')
    
    if result.returncode != 0:
        print(f"[ERROR] FFmpeg failed: {result.stderr[:500]}")
        raise RuntimeError(f"FFmpeg compositing failed: {result.stderr[:200]}")
    
    print(f"[PIP] ✓ Output written successfully!")
    
    # Clean up temp files
    try:
        os.remove(main_temp)
        os.remove(overlay_temp)
        os.rmdir(temp_dir)
    except:
        pass
    
    return output_path


def apply_montage_effects(
    video_path: str,
    output_path: str,
    effects: List[str] = None
) -> str:
    """
    Apply montage effects to video (zoom, transitions, etc.).
    Effects: ["zoom", "fade", "speed", "color"]
    """
    if effects is None:
        effects = ["zoom", "fade"]
    
    video = VideoFileClip(video_path)
    
    # Apply effects
    if "zoom" in effects:
        # Slow zoom in effect
        def zoom_effect(get_frame, t):
            frame = get_frame(t)
            zoom_factor = 1.0 + (t / video.duration) * 0.1  # 10% zoom over duration
            # This is simplified - actual zoom requires resizing
            return frame
        
        video = video.fl(zoom_effect, apply_to=['video'])
    
    if "fade" in effects:
        # Add fade in/out
        video = video.fadein(0.5).fadeout(0.5)
    
    if "speed" in effects:
        # Slight speed variation (optional)
        pass  # Can be implemented with speedx()
    
    # Write output
    video.write_videofile(output_path, verbose=False, logger=None)
    video.close()
    
    return output_path


def get_viral_content_category(category: str = None) -> str:
    """
    Get viral content category (NOT related to main video theme).
    If category is provided, returns it. Otherwise returns random category.
    Returns search query for downloading real videos from internet.
    """
    import random
    
    # Popular viral content categories (for searching real videos)
    viral_categories = {
        "carpet_cleaning": "carpet cleaning",
        "minecraft_parkour": "minecraft parkour",
        "satisfying_cleaning": "satisfying cleaning",
        "satisfying_crafts": "satisfying crafts",
        "relaxing_asmr": "relaxing ASMR",
        "gaming_parkour": "gaming parkour",
        "satisfying_textures": "satisfying textures",
        "pottery_making": "pottery making",
        "ice_cutting": "ice cutting",
        "wood_carving": "wood carving",
        "paint_mixing": "paint mixing",
        "sand_cutting": "sand cutting",
        "crystal_growing": "crystal growing",
        "farming_simulator": "farming simulator",
        "csgo_bunnyhop": "csgo bunnyhop",
        "csgo_surf": "csgo surf",
        "subway_surfers": "subway surfers",
        "satisfying_slime": "satisfying slime",
        "kinetic_sand": "kinetic sand",
        "soap_cutting": "soap cutting",
        "resin_art": "resin art",
        "diamond_painting": "diamond painting",
        "fidget_toys": "fidget toys",
        "pop_it": "pop it",
        "satisfying_compilation": "satisfying compilation",
        "oddly_satisfying": "oddly satisfying",
        "power_washing": "power washing",
        "pressure_washing": "pressure washing",
        "car_wash": "car wash",
        "satisfying_restoration": "satisfying restoration",
        "paint_pouring": "paint pouring",
        "nail_art": "nail art",
        "makeup_satisfying": "satisfying makeup",
        "hair_cutting": "satisfying hair cutting",
        "clay_satisfying": "satisfying clay",
        "magnetic_slime": "magnetic slime",
        "satisfying_food": "satisfying food",
        "cooking_satisfying": "satisfying cooking",
        "satisfying_animation": "satisfying animation",
        "pixel_art": "pixel art",
        "minecraft_builds": "minecraft builds",
        "roblox_parkour": "roblox parkour",
        "geometry_dash": "geometry dash",
        "satisfying_water": "satisfying water",
        "rain_sounds": "rain sounds",
        "fireplace_sounds": "fireplace sounds"
    }
    
    if category and category in viral_categories:
        return viral_categories[category]
    
    # Return random category
    return random.choice(list(viral_categories.values()))


def download_viral_video_from_youtube(
    query: str,
    duration: float,
    output_path: str
) -> Optional[str]:
    """
    Download real viral video from YouTube based on query.
    Searches for short vertical videos (shorts) matching the query.
    """
    try:
        import yt_dlp
        from pathlib import Path
        import tempfile
        
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Search query for YouTube Shorts (vertical videos)
        search_query = f"{query} shorts"
        
        print(f"[VIRAL] Searching YouTube for: {search_query}...")
        
        # Use temporary directory for download
        temp_dir = tempfile.mkdtemp()
        temp_output = str(Path(temp_dir) / "video.%(ext)s")
        
        # Configure yt-dlp options - prefer formats that work well with MoviePy
        ydl_opts = {
            'format': 'bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',  # Prefer H.264 codec
            'outtmpl': temp_output,
            'quiet': False,
            'no_warnings': False,
            'extract_flat': False,
            'default_search': 'ytsearch1',  # Search and get first result
            'noplaylist': True,
            'ignoreerrors': True,  # Continue on errors
            'no_check_certificate': False,
            'prefer_insecure': False,
            'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'extractor_args': {'youtube': {'player_client': ['android', 'web']}},  # Try different clients
            'postprocessors': [{
                'key': 'FFmpegVideoConvertor',
                'preferedformat': 'mp4',
            }],
        }
        
        print(f"[VIRAL] Starting YouTube download...")
        
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Search and download first result
            search_url = f"ytsearch1:{search_query}"
            try:
                # First, extract info without downloading
                info = ydl.extract_info(search_url, download=False)
                
                if info and 'entries' in info and len(info['entries']) > 0:
                    video_info = info['entries'][0]
                    video_id = video_info.get('id', '')
                    video_title = video_info.get('title', 'Unknown')
                    video_url = video_info.get('url') or f"https://www.youtube.com/watch?v={video_id}"
                    
                    print(f"[VIRAL] Found video: {video_title} (ID: {video_id})")
                    
                    # Now download the specific video
                    try:
                        # Try direct download
                        ydl.download([video_url])
                    except Exception as download_error:
                        # Try with different format/options
                        print(f"[WARN] First download attempt failed: {download_error}")
                        try:
                            # Try simpler format without merging
                            ydl_opts_simple = ydl_opts.copy()
                            ydl_opts_simple['format'] = 'worst[ext=mp4]/worst'  # Try worst quality first
                            ydl_opts_simple['extractor_args'] = {'youtube': {'player_client': ['ios', 'android']}}
                            
                            with yt_dlp.YoutubeDL(ydl_opts_simple) as ydl2:
                                ydl2.download([video_url])
                            print(f"[OK] Download succeeded with fallback options")
                        except Exception as fallback_error:
                            print(f"[WARN] Fallback download also failed: {fallback_error}")
                            # Even if download raises error, file might be downloaded
                            pass
                    
                    # Find downloaded file (check immediately after download attempt)
                    downloaded_file = None
                    
                    # Check all files in temp dir
                    if os.path.exists(temp_dir):
                        temp_files = list(Path(temp_dir).glob('*'))
                        # Filter out directories
                        temp_files = [f for f in temp_files if f.is_file()]
                        
                        if temp_files:
                            # Prefer .mp4 files
                            mp4_files = [f for f in temp_files if f.suffix.lower() == '.mp4']
                            if mp4_files:
                                downloaded_file = str(mp4_files[0])
                            else:
                                # Use first file found
                                downloaded_file = str(temp_files[0])
                            print(f"[VIRAL] Found downloaded file: {downloaded_file}")
                    
                    if downloaded_file and os.path.exists(downloaded_file):
                        # Check file size (should be > 0)
                        file_size = os.path.getsize(downloaded_file)
                        if file_size > 0:
                            # Move directly to output path - we'll re-encode it in generate_viral_content_video
                            print(f"[VIRAL] Downloaded file found: {downloaded_file} ({file_size / 1024 / 1024:.2f} MB)")
                            print(f"[VIRAL] File will be processed and re-encoded to ensure compatibility...")
                            import shutil
                            # Move to final location - we'll process it there
                            shutil.move(downloaded_file, output_path)
                            
                            # Cleanup temp directory
                            try:
                                shutil.rmtree(temp_dir)
                            except:
                                pass
                            
                            print(f"[OK] Video downloaded from YouTube: {output_path} ({file_size / 1024 / 1024:.2f} MB)")
                            return output_path
                        else:
                            print(f"[WARN] Downloaded file is empty: {downloaded_file}")
                    else:
                        print(f"[WARN] Downloaded file not found in {temp_dir}")
                        # List files for debugging
                        if os.path.exists(temp_dir):
                            files = list(Path(temp_dir).glob('*'))
                            print(f"[DEBUG] Files in temp dir: {files}")
                        return None
                else:
                    print("[WARN] No videos found on YouTube")
                    return None
                    
            except Exception as e:
                # Check if file was downloaded despite error
                if os.path.exists(temp_dir):
                    temp_files = list(Path(temp_dir).glob('*'))
                    temp_files = [f for f in temp_files if f.is_file()]
                    if temp_files:
                        downloaded_file = str(temp_files[0])
                        file_size = os.path.getsize(downloaded_file)
                        if file_size > 0:
                            print(f"[VIRAL] File downloaded despite error, using it: {downloaded_file}")
                            import shutil
                            shutil.move(downloaded_file, output_path)
                            try:
                                shutil.rmtree(temp_dir)
                            except:
                                pass
                            print(f"[OK] Video downloaded from YouTube: {output_path}")
                            return output_path
                
                print(f"[ERROR] YouTube extraction failed: {e}")
                import traceback
                traceback.print_exc()
                return None
                
    except ImportError:
        print("[ERROR] yt-dlp not installed. Install with: pip install yt-dlp")
        print("[WARN] Falling back to image generation...")
        return None
    except Exception as e:
        print(f"[WARN] YouTube download failed: {e}")
        import traceback
        traceback.print_exc()
        print("[WARN] Falling back to image generation...")
        return None


def generate_viral_content_video(
    query: str,
    duration: float,
    output_path: str
) -> Optional[str]:
    """
    Download real viral content video from YouTube.
    If download fails, creates animated video from generated image as fallback.
    """
    print(f"[VIRAL] generate_viral_content_video called with query='{query}', duration={duration}, output_path='{output_path}'")
    from pathlib import Path
    from moviepy.editor import VideoFileClip, concatenate_videoclips
    
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[VIRAL] Output directory: {output_dir}")
    
    # Try to download from YouTube
    print(f"[VIRAL] Attempting to download from YouTube...")
    downloaded = download_viral_video_from_youtube(query, duration, output_path)
    print(f"[VIRAL] download_viral_video_from_youtube returned: {downloaded}")
    
    if downloaded and os.path.exists(downloaded):
        # Always re-encode downloaded video to fix any codec/compatibility issues
        print(f"[VIRAL] Re-encoding downloaded video to ensure compatibility...")
        
        # First, verify the downloaded file is valid
        try:
            test_video = VideoFileClip(downloaded)
            test_duration = test_video.duration
            test_fps = test_video.fps if hasattr(test_video, 'fps') and test_video.fps else 30
            test_size = test_video.size
            test_video.close()
            print(f"[VIRAL] Downloaded video verified: {test_duration:.2f}s, FPS: {test_fps}, size: {test_size}")
        except Exception as e:
            print(f"[ERROR] Downloaded video is corrupted: {e}")
            import traceback
            traceback.print_exc()
            # Try to use as-is anyway
            if downloaded != output_path:
                if os.path.exists(downloaded):
                    try:
                        import shutil
                        shutil.move(downloaded, output_path)
                    except PermissionError:
                        # File might be in use, try copy instead
                        import time
                        time.sleep(0.5)
                        try:
                            shutil.copy(downloaded, output_path)
                            os.remove(downloaded)
                        except:
                            print(f"[WARN] Could not move/copy file, using downloaded path")
                            return downloaded
            return output_path
        
        # Use FFmpeg directly for more reliable re-encoding
        try:
            import subprocess
            import time
            
            # Get FFmpeg executable path
            try:
                import imageio_ffmpeg
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                ffprobe_exe = ffmpeg_exe.replace('ffmpeg.exe', 'ffprobe.exe').replace('ffmpeg', 'ffprobe')
                print(f"[VIRAL] Using FFmpeg from imageio_ffmpeg: {ffmpeg_exe}")
            except:
                # Fallback to system FFmpeg
                ffmpeg_exe = 'ffmpeg'
                ffprobe_exe = 'ffprobe'
                print(f"[VIRAL] Using system FFmpeg (may not be found)")
            
            # First, get video info using ffprobe
            print(f"[VIRAL] Getting video info using ffprobe...")
            probe_cmd = [
                ffprobe_exe, '-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', downloaded
            ]
            try:
                probe_result = subprocess.run(probe_cmd, capture_output=True, text=True, check=True)
                import json
                probe_data = json.loads(probe_result.stdout)
                
                # Extract video info
                video_stream = next((s for s in probe_data.get('streams', []) if s.get('codec_type') == 'video'), None)
                if video_stream:
                    original_fps = eval(video_stream.get('r_frame_rate', '30/1'))
                    video_duration = float(probe_data.get('format', {}).get('duration', 0))
                    width = int(video_stream.get('width', 1080))
                    height = int(video_stream.get('height', 1920))
                    print(f"[VIRAL] Video info: {width}x{height}, {video_duration:.2f}s, FPS: {original_fps:.2f}")
                else:
                    original_fps = 30
                    video_duration = 0
            except:
                # Fallback: use MoviePy to get info
                print(f"[VIRAL] FFprobe failed, using MoviePy to get info...")
                temp_video = VideoFileClip(downloaded)
                video_duration = temp_video.duration
                original_fps = temp_video.fps if hasattr(temp_video, 'fps') and temp_video.fps else 30
                temp_video.close()
                time.sleep(0.2)
            
            print(f"[VIRAL] Original video: {video_duration:.2f}s, FPS: {original_fps:.2f}")
            
            # Use FFmpeg for reliable re-encoding
            print(f"[VIRAL] Re-encoding with FFmpeg for maximum compatibility...")
            
            # Create temp output for FFmpeg processing
            temp_output = str(Path(output_path).with_suffix('.tmp.mp4'))
            
            # Build FFmpeg command based on duration
            if video_duration < duration:
                # Need to loop - use FFmpeg concat
                print(f"[VIRAL] Looping video ({video_duration:.2f}s -> {duration:.2f}s) with FFmpeg...")
                # Create concat file
                concat_file = str(Path(output_path).with_suffix('.concat.txt'))
                loops_needed = int(duration / video_duration) + 1
                with open(concat_file, 'w') as f:
                    for _ in range(loops_needed):
                        f.write(f"file '{downloaded.replace(chr(92), '/')}'\n")
                
                # Use FFmpeg concat demuxer
                ffmpeg_cmd = [
                    ffmpeg_exe, '-f', 'concat', '-safe', '0', '-i', concat_file,
                    '-t', str(duration),
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '28',  # ultrafast + higher CRF for speed
                    '-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0',  # No B-frames for speed
                    '-r', str(int(original_fps)),
                    '-an',  # No audio
                    '-movflags', '+faststart',
                    '-threads', '0',  # Use all CPU cores
                    '-y', temp_output
                ]
            elif video_duration > duration:
                # Trim video
                print(f"[VIRAL] Trimming video ({video_duration:.2f}s -> {duration:.2f}s) with FFmpeg...")
                ffmpeg_cmd = [
                    ffmpeg_exe, '-i', downloaded,
                    '-t', str(duration),
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '28',  # ultrafast + higher CRF for speed
                    '-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0',  # No B-frames for speed
                    '-r', str(int(original_fps)),
                    '-an',  # No audio
                    '-movflags', '+faststart',
                    '-threads', '0',  # Use all CPU cores
                    '-y', temp_output
                ]
            else:
                # Just re-encode without trimming/looping
                print(f"[VIRAL] Re-encoding video with FFmpeg (duration matches)...")
                ffmpeg_cmd = [
                    ffmpeg_exe, '-i', downloaded,
                    '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '28',  # ultrafast + higher CRF for speed
                    '-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0',  # No B-frames for speed
                    '-r', str(int(original_fps)),
                    '-an',  # No audio
                    '-movflags', '+faststart',
                    '-threads', '0',  # Use all CPU cores
                    '-y', temp_output
                ]
            
            # Run FFmpeg
            print(f"[VIRAL] Running FFmpeg command...")
            result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
            
            if result.returncode == 0 and os.path.exists(temp_output):
                # Move temp file to final location
                import shutil
                shutil.move(temp_output, output_path)
                
                # Cleanup
                if 'concat_file' in locals() and os.path.exists(concat_file):
                    os.remove(concat_file)
                if downloaded != output_path and os.path.exists(downloaded):
                    time.sleep(0.5)
                    try:
                        os.remove(downloaded)
                    except:
                        pass
                
                print(f"[OK] Viral content video ready (no audio, FFmpeg): {output_path}")
                return output_path
            else:
                print(f"[WARN] FFmpeg failed, falling back to MoviePy...")
                print(f"[WARN] FFmpeg error: {result.stderr[:500] if result.stderr else 'No error message'}")
                # Fall through to MoviePy method
        
        except Exception as e:
            print(f"[WARN] FFmpeg processing failed: {e}, falling back to MoviePy...")
            import traceback
            traceback.print_exc()
        
        # Fallback to MoviePy method
        try:
            video = VideoFileClip(downloaded)
            video_duration = video.duration
            original_fps = video.fps if hasattr(video, 'fps') and video.fps else 30
            
            print(f"[VIRAL] Using MoviePy fallback: {video_duration:.2f}s, FPS: {original_fps}, size: {video.size}")
            
            # Remove audio from viral content video
            video = video.without_audio()
            
            if video_duration < duration:
                # Loop video to match duration
                print(f"[VIRAL] Looping video ({video_duration:.2f}s -> {duration:.2f}s)...")
                loops_needed = int(duration / video_duration) + 1
                clips = [video] * loops_needed
                looped = concatenate_videoclips(clips, method="compose")
                looped = looped.subclip(0, duration)
                looped.write_videofile(
                    output_path,
                    fps=original_fps,  # Keep original FPS
                    codec='libx264',
                    audio=False,
                    preset='ultrafast',  # Fast rendering
                    bitrate='3000k',  # Lower bitrate for speed
                    ffmpeg_params=['-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0', '-movflags', '+faststart', '-crf', '28', '-threads', '0'],  # Fast encoding
                    verbose=False,
                    logger=None,
                    threads=0  # Use all cores
                )
                looped.close()
                video.close()
                # Wait a bit to ensure file handles are released
                import time
                time.sleep(0.5)
                if downloaded != output_path and os.path.exists(downloaded):
                    try:
                        os.remove(downloaded)
                    except PermissionError:
                        # File might still be in use, try again after a delay
                        time.sleep(1)
                        try:
                            os.remove(downloaded)
                        except:
                            print(f"[WARN] Could not remove temp file: {downloaded}")
            elif video_duration > duration:
                # Trim video to match duration - use subclip with proper frame handling
                print(f"[VIRAL] Trimming video ({video_duration:.2f}s -> {duration:.2f}s)...")
                # Ensure we don't exceed video duration
                trim_end = min(duration, video_duration - 0.1)  # Leave small margin
                trimmed = video.subclip(0, trim_end)
                trimmed.write_videofile(
                    output_path,
                    fps=original_fps,  # Keep original FPS
                    codec='libx264',
                    audio=False,
                    preset='ultrafast',  # Fast rendering
                    bitrate='3000k',  # Lower bitrate for speed
                    ffmpeg_params=['-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0', '-crf', '28', '-threads', '0'],  # Fast encoding
                    verbose=False,
                    logger=None,
                    threads=0  # Use all cores
                )
                trimmed.close()
                video.close()
                # Wait a bit to ensure file handles are released
                import time
                time.sleep(0.5)
                if downloaded != output_path and os.path.exists(downloaded):
                    try:
                        os.remove(downloaded)
                    except PermissionError:
                        # File might still be in use, try again after a delay
                        time.sleep(1)
                        try:
                            os.remove(downloaded)
                        except:
                            print(f"[WARN] Could not remove temp file: {downloaded}")
            else:
                # Perfect duration, save without audio - but re-encode to fix any issues
                print(f"[VIRAL] Duration matches, re-encoding without audio to fix compatibility...")
                video.write_videofile(
                    output_path,
                    fps=original_fps,  # Keep original FPS
                    codec='libx264',
                    audio=False,
                    preset='ultrafast',  # Fast rendering
                    bitrate='3000k',  # Lower bitrate for speed
                    ffmpeg_params=['-pix_fmt', 'yuv420p', '-g', '30', '-bf', '0', '-movflags', '+faststart', '-crf', '28', '-threads', '0'],  # Fast encoding
                    verbose=False,
                    logger=None,
                    threads=0  # Use all cores
                )
                video.close()
                # Wait a bit to ensure file handles are released
                import time
                time.sleep(0.5)
                if downloaded != output_path and os.path.exists(downloaded):
                    try:
                        os.remove(downloaded)
                    except PermissionError:
                        # File might still be in use, try again after a delay
                        time.sleep(1)
                        try:
                            os.remove(downloaded)
                        except:
                            print(f"[WARN] Could not remove temp file: {downloaded}")
            
            # Verify output file
            try:
                verify_video = VideoFileClip(output_path)
                verify_duration = verify_video.duration
                verify_video.close()
                print(f"[OK] Viral content video ready (no audio): {output_path}, verified: {verify_duration:.2f}s")
            except Exception as e:
                print(f"[WARN] Output video verification failed: {e}, but file exists")
            
            return output_path
        except Exception as e:
            print(f"[WARN] Video processing failed: {e}")
            import traceback
            traceback.print_exc()
            # Try to use downloaded file as-is (might work despite error)
            if downloaded != output_path:
                if os.path.exists(downloaded):
                    try:
                        # Try to at least remove audio using ffmpeg directly
                        import subprocess
                        print(f"[VIRAL] Attempting to remove audio using FFmpeg directly...")
                        subprocess.run([
                            'ffmpeg', '-i', downloaded, '-c:v', 'copy', '-an', '-y', output_path
                        ], check=False, capture_output=True)
                        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
                            print(f"[OK] Audio removed using FFmpeg directly")
                            os.remove(downloaded)
                            return output_path
                    except:
                        pass
                    os.rename(downloaded, output_path)
            return output_path
    
    # Fallback: generate from image (old method)
    print("[WARN] Could not download video from YouTube, generating from image as fallback...")
    return _generate_viral_video_fallback(query, duration, output_path)


def _generate_viral_video_fallback(
    query: str,
    duration: float,
    output_path: str
) -> Optional[str]:
    """
    Fallback: Generate viral content video from image (if download fails).
    """
    from pathlib import Path
    from moviepy.editor import ImageClip, CompositeVideoClip, ColorClip
    
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Generate image
        from app.utils.image_gen import generate_image
        
        prompt = f"{query}, satisfying, viral content, vertical 9:16"
        print(f"[VIRAL] Generating image for fallback: {prompt[:80]}...")
        img_path = generate_image(
            prompt=prompt,
            out_dir=str(output_dir),
            model_id="sd15"  # Fast model for fallback
        )
        
        if not img_path or not os.path.exists(img_path):
            print("[ERROR] Failed to generate viral content image")
            return None
        
        # Create video from image with zoom effect
        print(f"[VIRAL] Creating video from image...")
        
        # Load image
        img_clip = ImageClip(img_path)
        img_clip = img_clip.set_duration(duration)
        
        # Resize to vertical 9:16
        target_width = 1080
        target_height = 1920
        img_clip = img_clip.resize((target_width, target_height))
        
        # Apply slow zoom effect
        img_clip = img_clip.resize(lambda t: 1.0 + 0.15 * (t / duration))
        img_clip = img_clip.set_position(('center', 'center'))
        
        # Create black background
        bg = ColorClip(size=(target_width, target_height), color=(0, 0, 0), duration=duration)
        
        # Composite image on background
        video = CompositeVideoClip([bg, img_clip])
        video = video.set_fps(30)
        
        # Write video
        video.write_videofile(
            output_path,
            fps=30,
            codec='libx264',
            audio=False,
            preset='ultrafast',  # Fast rendering
            bitrate='3000k',  # Lower bitrate for speed
            ffmpeg_params=['-pix_fmt', 'yuv420p', '-crf', '28', '-bf', '0', '-threads', '0'],  # Fast encoding
            verbose=False,
            logger=None,
            threads=0  # Use all cores
        )
        
        img_clip.close()
        bg.close()
        video.close()
        
        print(f"[OK] Viral content video created (fallback): {output_path}")
        return output_path
        
    except Exception as e:
        print(f"[ERROR] Failed to generate viral content video: {e}")
        import traceback
        traceback.print_exc()
        return None


def render_edited_video(
    video_path: str,
    subtitles: List[SubtitleLine],
    overlay_video_path: Optional[str] = None,
    overlay_position: str = "bottom",
    output_path: str = None,
    burn_subtitles: bool = True,
    auto_viral_content: bool = True,
    viral_category: str = None
) -> Tuple[str, str, str]:
    """
    Render final edited video with subtitles and optional overlay.
    Returns: (video_with_subs, video_nosubs, srt_file)
    """
    from app.video.renderer import _burn_subtitles_with_pil
    
    # Create output paths
    if output_path is None:
        output_path = str(Path(video_path).with_name("edited_video.mp4"))
    
    base_name = Path(output_path).stem
    output_dir = Path(output_path).parent
    
    nosubs_path = str(output_dir / f"{base_name}_nosubs.mp4")
    with_subs_path = str(output_dir / f"{base_name}.mp4")
    srt_path = str(output_dir / f"{base_name}.srt")
    
    # Step 1: Generate or use overlay video
    main_video = VideoFileClip(video_path)
    main_duration = main_video.duration
    main_video.close()
    
    if overlay_video_path and os.path.exists(overlay_video_path):
        # Use provided overlay
        print(f"[EDITOR] Using provided overlay video...")
        overlay_to_use = overlay_video_path
    elif auto_viral_content:
        # Auto-download viral content from internet
        print(f"[EDITOR] Auto-downloading viral content from internet...")
        viral_query = get_viral_content_category(viral_category)
        print(f"[EDITOR] Viral content category: {viral_query}...")
        
        viral_video_path = str(output_dir / f"{base_name}_viral.mp4")
        generated_viral = generate_viral_content_video(
            query=viral_query,
            duration=main_duration,
            output_path=viral_video_path
        )
        
        if generated_viral and os.path.exists(generated_viral):
            overlay_to_use = generated_viral
            print(f"[EDITOR] ✓ Viral content downloaded successfully!")
        else:
            overlay_to_use = None
            print(f"[EDITOR] ✗ Failed to download viral content, skipping overlay")
    else:
        overlay_to_use = None
    
    # Step 2: Add overlay if available (small overlay at bottom, full width)
    if overlay_to_use:
        print(f"[EDITOR] Adding small overlay at bottom (full width, small height)...")
        print(f"[EDITOR] Main video: {video_path}")
        print(f"[EDITOR] Overlay video: {overlay_to_use}")
        try:
            add_picture_in_picture(
                video_path,
                overlay_to_use,
                nosubs_path,
                position=overlay_position,
                overlay_size=None  # None = small overlay at bottom (full width, ~15% height)
            )
            print(f"[EDITOR] ✓ Overlay added successfully to {nosubs_path}")
            # Verify output file exists and has content
            if os.path.exists(nosubs_path):
                file_size = os.path.getsize(nosubs_path)
                print(f"[EDITOR] Output file size: {file_size / 1024 / 1024:.2f} MB")
            else:
                print(f"[ERROR] Output file not created!")
        except Exception as e:
            print(f"[ERROR] Failed to add overlay: {e}")
            import traceback
            traceback.print_exc()
            # Fallback: just copy original
            import shutil
            shutil.copy(video_path, nosubs_path)
    else:
        # Just copy original
        import shutil
        shutil.copy(video_path, nosubs_path)
        print(f"[EDITOR] No overlay, using original video")
    
    # Step 3: Burn subtitles if requested
    if burn_subtitles and subtitles:
        print(f"[EDITOR] Burning subtitles into video...")
        print(f"[EDITOR] Input: {nosubs_path}, Output: {with_subs_path}")
        try:
            success = _burn_subtitles_with_pil(
                nosubs_path,
                subtitles,
                with_subs_path,
                fps=30
            )
            if success and os.path.exists(with_subs_path):
                file_size = os.path.getsize(with_subs_path)
                print(f"[EDITOR] ✓ Subtitles burned! File size: {file_size / 1024 / 1024:.2f} MB")
            else:
                print(f"[ERROR] Failed to burn subtitles, copying nosubs version")
                import shutil
                shutil.copy(nosubs_path, with_subs_path)
        except Exception as e:
            print(f"[ERROR] Subtitle burning failed: {e}")
            import traceback
            traceback.print_exc()
            import shutil
            shutil.copy(nosubs_path, with_subs_path)
    else:
        import shutil
        shutil.copy(nosubs_path, with_subs_path)
        print(f"[EDITOR] Subtitles not burned, using nosubs version")
    
    # Step 4: Create SRT file
    if subtitles:
        from app.utils.subtitles import to_srt
        srt_content = to_srt(subtitles)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(srt_content)
        print(f"[EDITOR] ✓ SRT file created: {srt_path}")
    else:
        srt_path = None
        print(f"[EDITOR] No subtitles, skipping SRT file")
    
    print(f"[EDITOR] ✓ Rendering complete!")
    print(f"[EDITOR] With subs: {with_subs_path}")
    print(f"[EDITOR] No subs: {nosubs_path}")
    print(f"[EDITOR] SRT: {srt_path}")
    
    return with_subs_path, nosubs_path, srt_path

