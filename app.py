import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from flask import Flask, render_template, request, send_from_directory, redirect, url_for, flash, jsonify
from dotenv import load_dotenv

from app.llm.gemini_client import generate_script_sync, generate_script_with_visuals_sync
from app.tts.tts import synthesize_tts, _hash_text
from app.utils.subtitles import allocate_timings
from app.video.renderer import render_vertical_video, render_music_video


load_dotenv()

BASE_DIR = Path(__file__).parent
ASSETS_DIR = BASE_DIR / "assets"
BG_DIR = ASSETS_DIR / "backgrounds"
OUT_DIR = ASSETS_DIR / "output"
BG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "umirhack-secret")


def _enhance_image_prompt(prompt: str, text_line: str) -> str:
    """
    Enhance image prompt by extracting key objects/characters from text line.
    Ensures all mentioned objects are included in the prompt.
    """
    import re
    
    translations = {
        'колобок': 'gingerbread man, round bread character',
        'лиса': 'fox, red fox',
        'волк': 'wolf, gray wolf',
        'медведь': 'bear, brown bear',
        'заяц': 'rabbit, hare',
        'мышь': 'mouse',
        'кот': 'cat',
        'собака': 'dog',
        'птица': 'bird',
        'дерево': 'tree',
        'лес': 'forest',
        'дом': 'house',
        'дорога': 'road, path',
        'река': 'river',
        'озеро': 'lake',
        'гора': 'mountain',
        'солнце': 'sun',
        'луна': 'moon',
        'звезды': 'stars',
    }
    
    russian_words = re.findall(r'\b[А-ЯЁа-яё]{3,}\b', text_line.lower())
    
    additional_objects = []
    for word in russian_words:
        if word in translations:
            translated = translations[word]
            if translated.lower() not in prompt.lower():
                additional_objects.append(translated)
    
    if additional_objects:
        objects_str = ", ".join(additional_objects)
        prompt = f"{objects_str}, {prompt}"
    
    return prompt


def _save_upload(file_storage, to_dir: Path) -> Optional[str]:
    if not file_storage:
        return None
    filename = file_storage.filename
    if not filename:
        return None
    to_dir.mkdir(parents=True, exist_ok=True)
    dest = to_dir / filename
    file_storage.save(dest)
    return str(dest)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/generate_script")
def generate_script_endpoint():
    """Generate script only, return for editing (Groq only with improved prompts)"""
    from flask import jsonify
    data = request.get_json()
    topic = data.get("topic", "").strip()
    api_key = data.get("api_key", "")
    model = data.get("model", "llama-3.3-70b-versatile")
    base_url = data.get("base_url", "https://api.groq.com/openai/v1")
    
    try:
        lines = generate_script_sync(topic, model=model, base_url=base_url, api_key=api_key)
        return jsonify({"script": lines})
    except Exception as e:
        return jsonify({"error": f"Ошибка LLM: {str(e)}"}), 500


@app.post("/generate_video")
def generate_video():
    """
    Generate video from pre-edited script.
    Extracts form data outside generator to avoid request context errors.
    """
    script_json = request.form.get("script", "[]")
    topic = request.form.get("topic", "").strip()
    import json
    try:
        lines = json.loads(script_json)
    except:
        lines = []
    
    if not lines:
        from flask import Response
        def error_gen():
            yield "ERROR Пустой сценарий\n"
        return Response(error_gen(), mimetype="text/plain")
    
    voice_lang = request.form.get("voice_lang", "ru")
    voice_gender = request.form.get("voice_gender", "female")
    show_subtitles = request.form.get("show_subtitles") == "1"
    add_background_music = request.form.get("add_background_music") == "1"
    visual_mode = request.form.get("visual_mode", "gradient")
    fps = int(request.form.get("fps", "30"))
    image_model = request.form.get("image_model", "sd15")
    auto_viral_content = request.form.get("auto_viral_content") == "1"
    viral_category = request.form.get("viral_category", "")
    
    print(f"[DEBUG] auto_viral_content from form: {request.form.get('auto_viral_content')}")
    print(f"[DEBUG] auto_viral_content parsed: {auto_viral_content}")
    print(f"[DEBUG] viral_category from form: {viral_category}")

    bg_video_file = request.files.get("bg_video")
    bg_image_file = request.files.get("bg_image")
    bg_video_path = _save_upload(bg_video_file, BG_DIR)
    bg_image_path = _save_upload(bg_image_file, BG_DIR)
    
    groq_api_key = request.form.get("api_key", "")
    groq_model = request.form.get("llm_model", "llama-3.3-70b-versatile")

    def runner():
        try:
            yield "PROGRESS 5 Генерируем детальный сценарий с IMAGE промптами...\n"
            visual_descriptions = []
            try:
                from app.llm.gemini_client import generate_script_with_visuals_sync
                text_lines, visual_descriptions = generate_script_with_visuals_sync(
                    topic, 
                    model=groq_model,
                    base_url="https://api.groq.com/openai/v1",
                    api_key=groq_api_key
                )
                print(f"[GROQ] Generated {len(text_lines)} TEXT lines with {len(visual_descriptions)} IMAGE descriptions")
                
                while len(visual_descriptions) < len(lines):
                    visual_descriptions.append(f"Visual scene: {lines[len(visual_descriptions)]}")
            except Exception as e:
                print(f"[WARN] Visual generation failed: {e}")
                yield f"PROGRESS 10 Ошибка LLM: {str(e)}\n"
                yield "PROGRESS 15 Используем базовые промпты без LLM...\n"
                visual_descriptions = []
                for line in lines:
                    import re
                    words = re.findall(r'\b[А-ЯЁа-яё]{4,}\b', line)
                    if words:
                        key_objects = ", ".join(words[:3])
                        desc = f"{key_objects}, {line}, detailed scene, cinematic, vertical 9:16"
                    else:
                        desc = f"{line}, detailed scene, cinematic, vertical 9:16"
                    visual_descriptions.append(desc)
            
            yield "PROGRESS 10 Озвучиваем текст ({} фраз, голос: {})...\n".format(len(lines), voice_gender)
            result = synthesize_tts(
                lines, 
                voice_lang=voice_lang, 
                out_dir=str(OUT_DIR),
                voice_gender=voice_gender,
                return_line_durations=True
            )
            
            if len(result) == 3:
                voice_mp3, voice_dur, line_durations = result
            else:
                voice_mp3, voice_dur = result[0], result[1]
                line_durations = None
            
            yield "PROGRESS 25 Озвучка готова ({:.1f} сек)!\n".format(voice_dur)
            
            if add_background_music:
                yield "PROGRESS 26 Генерируем музыку AI...\n"
                from app.utils.background_music import generate_music_with_ai, get_mood_from_topic, mix_audio_with_background
                mood = get_mood_from_topic(topic)
                
                import hashlib
                topic_hash = hashlib.md5(topic.encode()).hexdigest()[:8]
                bg_music_path = str(Path(OUT_DIR) / f"bg_music_{mood}_{topic_hash}.wav")
                
                if not os.path.exists(bg_music_path):
                    yield f"PROGRESS 27 Генерируем {mood} мелодию с помощью AI (30-60 сек)...\n"
                    generated = generate_music_with_ai(voice_dur, mood, topic, bg_music_path)
                    
                    if not generated:
                        yield f"PROGRESS 27 AI недоступна, пробуем скачать...\n"
                        from app.utils.background_music import download_music_from_pixabay
                        bg_music_path = str(Path(OUT_DIR) / f"bg_music_{mood}.mp3")
                        if not os.path.exists(bg_music_path):
                            downloaded = download_music_from_pixabay(mood, bg_music_path)
                            if not downloaded:
                                yield f"PROGRESS 27 Используем простую фоновую музыку...\n"
                                from app.utils.background_music import generate_ambient_music
                                bg_music_path = str(Path(OUT_DIR) / f"bg_music_{mood}.wav")
                                if not os.path.exists(bg_music_path):
                                    generate_ambient_music(voice_dur, mood, bg_music_path)
                else:
                    yield f"PROGRESS 27 Используем кэшированную музыку ({mood})...\n"
                
                if os.path.exists(bg_music_path):
                    yield f"PROGRESS 28 Добавляем музыку на фон (очень тихо)...\n"
                    mixed_audio_path = voice_mp3.replace(".wav", "_with_music.wav")
                    if mix_audio_with_background(voice_mp3, bg_music_path, mixed_audio_path, bg_volume=0.06):
                        voice_mp3 = mixed_audio_path
                        yield "PROGRESS 30 Музыка добавлена! Создаём субтитры...\n"
                    else:
                        yield "PROGRESS 30 Создаём субтитры...\n"
                else:
                    yield "PROGRESS 30 Создаём субтитры...\n"
            else:
                yield "PROGRESS 30 Создаём субтитры...\n"
            
            subs = allocate_timings(lines, total_duration=voice_dur, line_durations=line_durations)
            
            session_id = None
            if auto_viral_content:
                import time
                session_id = _hash_text(topic + str(time.time()))

            scene_prompts = None
            scene_videos = []
            if not bg_video_path and not bg_image_path:
                if visual_mode == "ai_images":
                    total_scenes = len(lines)
                    yield "PROGRESS 40 ГЕНЕРАЦИЯ AI ИЗОБРАЖЕНИЙ: {} сцен (это займет 5-10 минут)\n".format(total_scenes)
                    scene_prompts = []
                    
                    for i, visual_desc in enumerate(visual_descriptions[:len(lines)]):
                        scene_num = i + 1
                        progress_val = 40 + int(scene_num / total_scenes * 25)
                        
                        line = lines[i] if i < len(lines) else ""
                        enhanced_prompt = _enhance_image_prompt(visual_desc, line)
                        
                        yield "PROGRESS {} [Сцена {}/{}] Генерируем AI картинку...\n".format(progress_val, scene_num, total_scenes)
                        yield "PROGRESS {} Описание: {}...\n".format(progress_val, enhanced_prompt[:70])
                        
                        scene_prompts.append(enhanced_prompt)
                        
                        yield "PROGRESS {} [Сцена {}/{}] Готово!\n".format(progress_val, scene_num, total_scenes)
                    
                    yield "PROGRESS 65 Все AI изображения готовы!\n"
                    
                    yield "PROGRESS 68 ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЙ\n"
                    import json
                    from app.utils.image_gen import generate_image
                    
                    generated_images = []
                    total_images = len(scene_prompts)
                    
                    for i, prompt in enumerate(scene_prompts):
                        img_num = i + 1
                        progress_percent = 68 + int((i / total_images) * 27)
                        
                        yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images}: Начинаем генерацию...\n"
                        yield f"PROGRESS {progress_percent} Промпт: {prompt[:80]}...\n"
                        
                        start_time = time.time()
                        img_path = generate_image(prompt, str(OUT_DIR), width=1080, height=1920, model_id=image_model)
                        generation_time = time.time() - start_time
                        
                        if img_path:
                            generated_images.append(os.path.basename(img_path))
                            yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images} готова за {generation_time:.1f}с!\n"
                        else:
                            generated_images.append(None)
                            yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images} не удалась\n"
                        
                        overall_percent = int((img_num / total_images) * 100)
                        yield f"PROGRESS {progress_percent} Готово картинок: {img_num}/{total_images} ({overall_percent}%)\n"
                    
                    session_id = _hash_text(topic + str(time.time()))
                    
                    subs_dict = [
                        {"index": sub.index, "start": sub.start, "end": sub.end, "text": sub.text}
                        for sub in subs
                    ]
                    
                    session_data = {
                        "session_id": session_id,
                        "scene_prompts": scene_prompts,
                        "generated_images": generated_images,
                        "voice_mp3": os.path.basename(voice_mp3),
                        "subs": subs_dict,
                        "image_model": image_model,
                        "visual_mode": visual_mode,
                        "topic": topic,
                        "show_subtitles": show_subtitles,
                        "fps": fps,
                        "auto_viral_content": auto_viral_content,
                        "viral_category": viral_category if auto_viral_content else None,
                        "viral_video": None
                    }
                    session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
                    with open(session_path, "w", encoding="utf-8") as f:
                        json.dump(session_data, f, ensure_ascii=False, indent=2)
                    
                    preview_data = {
                        "session_id": session_id,
                        "images": generated_images,
                        "prompts": scene_prompts
                    }
                    yield f"PREVIEW {json.dumps(preview_data)}\n"
                    return  # Stop here, wait for user to confirm or regenerate
                    
                else:
                    yield "PROGRESS 40 Используем быстрый режим ({}) - генерация мгновенная!\n".format(visual_mode)
                    yield "PROGRESS 65 Фон готов!\n"
                    scene_prompts = None

            import re
            import random
            import string
            random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
            base_name = f"clip_{random_id}"
            
            if not session_id and auto_viral_content:
                session_id = _hash_text(topic + str(time.time()))
            
            yield "PROGRESS 65 Фоны готовы! Рендерим финальное видео...\n"
            yield "PROGRESS 70 Рендерим видео (это займёт 20-40 сек)...\n"
            nosubs_path, burned_path, srt_path = render_vertical_video(
                background_video=bg_video_path,
                background_image=bg_image_path,
                voice_mp3=voice_mp3,
                subtitles=subs,
                output_dir=str(OUT_DIR),
                base_name=base_name,
                fps=fps,
                scene_prompts=scene_prompts,
                burn_subtitles=show_subtitles,
                model_id=image_model,
            )
            
            if auto_viral_content:
                print(f"[VIRAL] auto_viral_content is enabled, starting viral content generation...")
                if not session_id:
                    session_id = _hash_text(topic + str(time.time()))
                    print(f"[VIRAL] Created session_id: {session_id}")
                
                import json
                subs_dict = [
                    {"index": sub.index, "start": sub.start, "end": sub.end, "text": sub.text}
                    for sub in subs
                ]
                session_data = {
                    "session_id": session_id,
                    "voice_mp3": os.path.basename(voice_mp3),
                    "subs": subs_dict,
                    "image_model": image_model,
                    "visual_mode": visual_mode,
                    "topic": topic,
                    "show_subtitles": show_subtitles,
                    "fps": fps,
                    "auto_viral_content": True,
                    "viral_category": viral_category if viral_category else None,
                    "viral_video": None
                }
                session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
                with open(session_path, "w", encoding="utf-8") as f:
                    json.dump(session_data, f, ensure_ascii=False, indent=2)
                print(f"[VIRAL] Saved session data to {session_path}")
                
                yield "PROGRESS 85 Генерируем залипательный контент...\n"
                try:
                    from app.video.editor import get_viral_content_category, generate_viral_content_video
                    import random
                    import string
                    
                    # Get category (use form value or random)
                    viral_query = get_viral_content_category(viral_category if viral_category else None)
                    print(f"[VIRAL] Selected category: {viral_query}")
                    yield f"PROGRESS 86 Скачиваем видео: {viral_query}...\n"
                    
                    # Generate/download viral video
                    viral_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
                    viral_output = str(Path(OUT_DIR) / f"viral_{viral_id}.mp4")
                    print(f"[VIRAL] Calling generate_viral_content_video with query='{viral_query}', duration={voice_dur}, output={viral_output}")
                    viral_video_path = generate_viral_content_video(viral_query, voice_dur, viral_output)
                    print(f"[VIRAL] generate_viral_content_video returned: {viral_video_path}")
                    
                    if viral_video_path and os.path.exists(viral_video_path):
                        print(f"[VIRAL] Viral video exists at: {viral_video_path}")
                        viral_filename = os.path.basename(viral_video_path)
                        
                        # Save viral video to session
                        session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
                        if os.path.exists(session_path):
                            import json
                            with open(session_path, "r", encoding="utf-8") as f:
                                session_data = json.load(f)
                            session_data["viral_video"] = viral_filename
                            with open(session_path, "w", encoding="utf-8") as f:
                                json.dump(session_data, f, ensure_ascii=False, indent=2)
                            print(f"[VIRAL] Updated session with viral_video: {viral_filename}")
                        
                        yield "PROGRESS 95 ✅ Залипательное видео готово!\n"
                        yield f"VIRAL_PREVIEW {viral_filename}\n"
                        print(f"[VIRAL] Sent VIRAL_PREVIEW: {viral_filename}")
                        # Wait for user confirmation - final render happens after user confirms
                        return  # Exit here, final render happens after user confirms
                    else:
                        print(f"[VIRAL] Viral video not found or generation failed. Path: {viral_video_path}, exists: {os.path.exists(viral_video_path) if viral_video_path else False}")
                        yield "PROGRESS 90 ⚠️ Не удалось скачать залипательное видео, продолжаем без него...\n"
                except Exception as e:
                    print(f"[ERROR] Viral content failed: {e}")
                    import traceback
                    traceback.print_exc()
                    yield f"PROGRESS 90 ⚠️ Ошибка при добавлении залипательного видео: {e}\n"
            
            yield "PROGRESS 100 Готово!\n"
            
            nos = os.path.basename(nosubs_path)
            bur = os.path.basename(burned_path) if burned_path else ""
            srt = os.path.basename(srt_path)
            
            # Always send: nosubs|burned|srt (consistent order)
            yield f"RESULT {nos}|{bur}|{srt}\n"
        except Exception as e:
            yield f"ERROR {e}\n"

    from flask import Response
    return Response(runner(), mimetype="text/plain")


@app.post("/generate")
def generate():
    topic = request.form.get("topic", "").strip()
    voice_lang = request.form.get("voice_lang", "ru")
    base_url = request.form.get("base_url", os.getenv("OPENAI_BASE_URL", ""))
    model = request.form.get("model", os.getenv("LLM_MODEL", "gemini-2.5-flash"))
    api_key = request.form.get("api_key", os.getenv("GEMINI_API_KEY", ""))
    fps = int(request.form.get("fps", "30"))

    if not topic:
        flash("Введите тему ролика", "error")
        return redirect(url_for("index"))

    bg_video_file = request.files.get("bg_video")
    bg_image_file = request.files.get("bg_image")
    bg_video_path = _save_upload(bg_video_file, BG_DIR)
    bg_image_path = _save_upload(bg_image_file, BG_DIR)

    try:
        lines = generate_script_sync(topic, model=model, base_url=base_url, api_key=api_key)
        if not lines:
            flash("LLM вернул пустой сценарий", "error")
            return redirect(url_for("index"))
    except Exception as e:
        flash(f"Ошибка LLM: {e}", "error")
        return redirect(url_for("index"))

    try:
        result = synthesize_tts(lines, voice_lang=voice_lang, out_dir=str(OUT_DIR), return_line_durations=False)
        voice_mp3, voice_dur = result[0], result[1]
        subs = allocate_timings(lines, total_duration=voice_dur)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"clip_{ts}"
        nosubs_path, burned_path, srt_path = render_vertical_video(
            background_video=bg_video_path,
            background_image=bg_image_path,
            voice_mp3=voice_mp3,
            subtitles=subs,
            output_dir=str(OUT_DIR),
            base_name=base_name,
            fps=fps,
        )
    except Exception as e:
        flash(f"Ошибка рендера: {e}", "error")
        return redirect(url_for("index"))

    return render_template(
        "result.html",
        nosubs=os.path.basename(nosubs_path),
        burned=os.path.basename(burned_path) if burned_path else None,
        srt=os.path.basename(srt_path),
    )


@app.get("/download/<path:filename>")
def download(filename: str):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp')):
        # Images: show inline (for preview)
        return send_from_directory(str(OUT_DIR), filename, as_attachment=False)
    else:
        # Videos/SRT: download as attachment
        return send_from_directory(str(OUT_DIR), filename, as_attachment=True)


@app.post("/generate_music_video")
def generate_music_video():
    """Generate video with music visualization"""
    music_file = request.files.get("music_file")
    music_theme = request.form.get("music_theme", "abstract art").strip()
    start_time = float(request.form.get("start_time", 0))
    end_time = float(request.form.get("end_time", 30))
    num_scenes = int(request.form.get("num_scenes", 12))
    transition_style = request.form.get("transition_style", "mix")
    extract_lyrics = request.form.get("extract_lyrics") == "1"
    darken_amount = float(request.form.get("darken_amount", 0.5))
    image_model = request.form.get("image_model", "sd15")
    groq_api_key = request.form.get("api_key", "")
    
    if not music_file:
        from flask import Response
        def error_gen():
            yield "ERROR Загрузите музыкальный файл\n"
        return Response(error_gen(), mimetype="text/plain")
    
    music_path = _save_upload(music_file, OUT_DIR)
    
    def runner():
        nonlocal music_theme  # Access outer scope variable
        
        try:
            yield "PROGRESS 5 Загружаем и обрабатываем музыку...\n"
            
            # Trim audio to selected fragment
            from moviepy.editor import AudioFileClip
            full_audio = AudioFileClip(music_path)
            duration = min(end_time, full_audio.duration) - start_time
            
            if duration <= 0:
                yield "ERROR Неверный интервал времени\n"
                return
            
            trimmed_audio = full_audio.subclip(start_time, start_time + duration)
            trimmed_path = str(Path(OUT_DIR) / f"music_trimmed_{_hash_text(music_theme)}.mp3")
            trimmed_audio.write_audiofile(trimmed_path, verbose=False, logger=None)
            
            yield f"PROGRESS 15 Музыка обработана ({duration:.1f} сек)\n"
            
            # Extract lyrics if requested
            lyrics_segments = None
            if extract_lyrics:
                yield "PROGRESS 20 Извлекаем текст песни (Whisper AI)...\n"
                from app.utils.transcribe import transcribe_audio, get_lyrics_keywords
                lyrics_segments = transcribe_audio(trimmed_path, language="ru")
                
                if lyrics_segments:
                    yield f"PROGRESS 30 Найдено {len(lyrics_segments)} строк текста!\n"
                    
                    # Extract keywords for image generation
                    keywords = get_lyrics_keywords(lyrics_segments, max_keywords=15)
                    music_theme = f"{music_theme}, " + ", ".join(keywords[:5])
                    yield f"PROGRESS 35 Ключевые слова: {', '.join(keywords[:10])}\n"
                else:
                    yield "PROGRESS 30 Текст не найден, используем тему\n"
            
            yield f"PROGRESS 40 Генерируем {num_scenes} визуальных сцен...\n"
            
            scene_prompts = []
            
            print(f"[DEBUG] lyrics_segments found: {len(lyrics_segments) if lyrics_segments else 0}")
            print(f"[DEBUG] groq_api_key present: {bool(groq_api_key)}")
            print(f"[DEBUG] groq_api_key length: {len(groq_api_key) if groq_api_key else 0}")
            
            if lyrics_segments:
                from app.llm.gemini_client import generate_script_with_visuals_sync
                
                lyrics_with_time = []
                for i, (start, end, text) in enumerate(lyrics_segments[:num_scenes]):
                    lyrics_with_time.append(f"{i+1}. '{text}' ({start:.1f}s)")
                lyrics_text = "\n".join(lyrics_with_time)
                
                theme_for_prompt = music_theme if music_theme else "abstract art"
                
                # Detailed prompt for better image prompts
                prompt_for_llm = f"""Создай {num_scenes} ДЕТАЛЬНЫХ промптов для генерации изображений по тексту песни.

ТЕКСТ ПЕСНИ (с временными метками):
{lyrics_text}

ТЕМА/НАСТРОЕНИЕ: {theme_for_prompt}

ВАЖНО:
- Каждый промпт должен быть на АНГЛИЙСКОМ языке
- Каждый промпт должен описывать КОНКРЕТНУЮ визуальную сцену из текста
- Включай детали: объекты, цвета, настроение, композицию, стиль
- Формат: "detailed scene description, mood, lighting, style, vertical composition"
- Примеры хороших промптов:
  * "sad woman looking out rainy window, melancholic mood, blue tones, cinematic, close-up portrait, vertical 9:16"
  * "dark night city street with neon lights, lonely figure walking, noir atmosphere, dramatic shadows, vertical shot"
  * "two hands reaching for each other, emotional connection, warm golden light, romantic, soft focus, vertical composition"

Сгенерируй {num_scenes} таких промптов, каждый соответствующий своей строке песни."""
                
                try:
                    if not groq_api_key:
                        print("[WARN] Groq API key not provided!")
                        yield f"PROGRESS 48 API ключ Groq не указан, используем базовые промпты...\n"
                        scene_prompts = []
                    else:
                        yield "PROGRESS 45 Анализируем текст песни с помощью LLM (Groq)...\n"
                        print(f"[LLM] Sending prompt to Groq ({len(prompt_for_llm)} chars)...")
                        
                        _, visual_descriptions = generate_script_with_visuals_sync(
                            prompt_for_llm,
                            model="llama-3.3-70b-versatile",
                            base_url="https://api.groq.com/openai/v1",
                            api_key=groq_api_key
                        )
                        
                        print(f"[LLM] Received {len(visual_descriptions) if visual_descriptions else 0} descriptions")
                        
                        if visual_descriptions:
                            scene_prompts = visual_descriptions[:num_scenes]
                            yield f"PROGRESS 50 ✓ LLM сгенерировал {len(scene_prompts)} детальных промптов\n"
                            
                            # Log first few prompts for debugging
                            for i, prompt in enumerate(scene_prompts[:3]):
                                print(f"[MUSIC] Scene {i+1} prompt: {prompt[:100]}...")
                        else:
                            print("[WARN] LLM returned empty visual_descriptions")
                            yield f"PROGRESS 48 LLM вернул пустой результат, используем базовые промпты...\n"
                            scene_prompts = []
                        
                except Exception as e:
                    print(f"[ERROR] LLM generation failed: {e}")
                    import traceback
                    traceback.print_exc()
                    yield f"PROGRESS 48 ⚠️ LLM ошибка ({str(e)[:50]}...), используем базовые промпты...\n"
                    scene_prompts = []
            
            # Fallback to simple prompts if LLM failed or no lyrics
            if not scene_prompts:
                print("[WARN] Using fallback prompts (LLM not available or no lyrics)")
                yield f"PROGRESS 52 Используем базовые промпты (без анализа текста)...\n"
                for i in range(num_scenes):
                    # Short prompts to avoid CLIP truncation (max 77 tokens)
                    scene_desc = f"{music_theme} mood, scene {i+1}, abstract colors, cinematic, vertical 9:16"
                    
                    # Enhance with lyrics if available
                    if lyrics_segments and i < len(lyrics_segments):
                        _, _, lyrics_text = lyrics_segments[i]
                        scene_desc = _enhance_image_prompt(scene_desc, lyrics_text)
                    
                    scene_prompts.append(scene_desc)
                    print(f"[FALLBACK] Scene {i+1}: {scene_desc}")
            
            yield "PROGRESS 55 === ГЕНЕРАЦИЯ ИЗОБРАЖЕНИЙ ===\n"
            from app.utils.image_gen import generate_image
            
            generated_images = []
            total_images = len(scene_prompts)
            
            for i, prompt in enumerate(scene_prompts):
                img_num = i + 1
                progress_percent = 55 + int((i / total_images) * 35)  # 55% to 90%
                
                if lyrics_segments and i < len(lyrics_segments):
                    _, _, lyrics_text = lyrics_segments[i]
                    prompt = _enhance_image_prompt(prompt, lyrics_text)
                
                yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images}: Генерация для текста...\n"
                yield f"PROGRESS {progress_percent} Промпт: {prompt[:80]}...\n"
                
                gen_start = time.time()
                img_path = generate_image(prompt, str(OUT_DIR), width=1080, height=1920, model_id=image_model)
                generation_time = time.time() - gen_start
                
                if img_path:
                    generated_images.append(img_path)
                    yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images} готова за {generation_time:.1f}с!\n"
                else:
                    generated_images.append(None)
                    yield f"PROGRESS {progress_percent} Картинка {img_num}/{total_images} не удалась\n"
                
                overall_percent = int((img_num / total_images) * 100)
                yield f"PROGRESS {progress_percent} Готово: {img_num}/{total_images} ({overall_percent}%)\n"
            
            yield "PROGRESS 90 Все картинки готовы! Рендерим видео с переходами...\n"
            
            import random
            import string
            random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
            base_name = f"music_{random_id}"
            
            from app.video.renderer import render_music_video
            video_with_subs, video_nosubs, srt_file = render_music_video(
                music_path=trimmed_path,
                scene_prompts=scene_prompts,
                transition_style=transition_style,
                output_dir=str(OUT_DIR),
                base_name=base_name,
                fps=30,
                lyrics_segments=lyrics_segments,
                darken_amount=darken_amount,
                model_id=image_model,
                existing_images=generated_images  # Pass pre-generated images!
            )
            
            yield "PROGRESS 100 Готово!\n"
            
            # Return nosubs|burned|srt
            nos = os.path.basename(video_nosubs)
            bur = os.path.basename(video_with_subs)
            srt = os.path.basename(srt_file) if srt_file else ""
            
            print(f"[RESULT] No-subs: {nos}")
            print(f"[RESULT] With subs: {bur}")
            print(f"[RESULT] SRT: {srt}")
            
            yield f"RESULT {nos}|{bur}|{srt}\n"
            
        except Exception as e:
            yield f"ERROR {e}\n"
    
    from flask import Response
    return Response(runner(), mimetype="text/plain")


# Streaming progress API: returns plain-text lines "PROGRESS <percent> <message>\n"
# and finishes with "RESULT <nosubs>|<burned or empty>|<srt>\n"
@app.post("/generate_stream")
def generate_stream():
    # Extract form data outside generator to avoid "working outside request context"
    topic = request.form.get("topic", "").strip()
    voice_lang = request.form.get("voice_lang", "ru")
    voice_gender = request.form.get("voice_gender", "female")
    show_subtitles = request.form.get("show_subtitles") == "1"
    base_url = request.form.get("base_url", "https://api.groq.com/openai/v1")
    model = request.form.get("model", "llama-3.1-8b-instant")
    api_key = request.form.get("api_key", os.getenv("GEMINI_API_KEY", ""))
    fps = int(request.form.get("fps", "30"))

    bg_video_file = request.files.get("bg_video")
    bg_image_file = request.files.get("bg_image")
    bg_video_path = _save_upload(bg_video_file, BG_DIR)
    bg_image_path = _save_upload(bg_image_file, BG_DIR)

    def runner():
        try:
            if not api_key:
                yield "ERROR API key отсутствует\n"
                return
            
            yield "PROGRESS 1 Подключаемся к LLM...\n"
            yield "PROGRESS 5 Генерируем сценарий (это может занять 10-20 сек)...\n"
            lines = generate_script_sync(topic, model=model, base_url=base_url, api_key=api_key)
            if not lines:
                yield "ERROR Пустой ответ LLM\n"
                return
            
            yield "PROGRESS 20 Сценарий готов! Генерируем озвучку...\n"
            yield "PROGRESS 25 Озвучиваем текст ({} фраз, голос: {})...\n".format(len(lines), voice_gender)
            result = synthesize_tts(
                lines, 
                voice_lang=voice_lang, 
                out_dir=str(OUT_DIR),
                voice_gender=voice_gender,
                return_line_durations=False
            )
            voice_mp3, voice_dur = result[0], result[1]
            
            yield "PROGRESS 40 Озвучка готова ({:.1f} сек)! Создаём субтитры...\n".format(voice_dur)
            yield "PROGRESS 45 Создаём субтитры...\n"
            subs = allocate_timings(lines, total_duration=voice_dur)

            # If no background, generate images per scene
            scene_prompts = None
            if not bg_video_path and not bg_image_path:
                yield "PROGRESS 50 Генерируем визуальные фоны для {} сцен...\n".format(len(lines))
                scene_prompts = []
                for line in lines:
                    enhanced = f"Beautiful cinematic scene: {line}, vibrant colors, high quality, vertical composition"
                    scene_prompts.append(enhanced)
                    progress = 50 + int(len(scene_prompts) / len(lines) * 15)
                    yield "PROGRESS {} Создаём фон {}/{}...\n".format(progress, len(scene_prompts), len(lines))

            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_name = f"clip_{ts}"
            yield "PROGRESS 70 Фоны готовы! Рендерим финальное видео...\n"
            yield "PROGRESS 75 Рендерим видео (это займёт 20-40 сек)...\n"
            nosubs_path, burned_path, srt_path = render_vertical_video(
                background_video=bg_video_path,
                background_image=bg_image_path,
                voice_mp3=voice_mp3,
                subtitles=subs,
                output_dir=str(OUT_DIR),
                base_name=base_name,
                fps=fps,
                scene_prompts=scene_prompts,
                burn_subtitles=show_subtitles,
            )
            yield "PROGRESS 100 Готово! 🎉\n"
            
            # Return video with burned subs if user wanted them, otherwise nosubs version
            main_video = burned_path if (burned_path and show_subtitles) else nosubs_path
            nos = os.path.basename(nosubs_path)
            bur = os.path.basename(burned_path) if burned_path else ""
            srt = os.path.basename(srt_path)
            
            # Always send: nosubs|burned|srt (consistent order)
            yield f"RESULT {nos}|{bur}|{srt}\n"
        except Exception as e:
            yield f"ERROR {e}\n"

    from flask import Response

    return Response(runner(), mimetype="text/plain")


@app.post("/regenerate_image")
def regenerate_image():
    """Regenerate a specific image in a session with optional custom prompt"""
    import json
    from flask import jsonify
    from app.utils.image_gen import generate_image
    
    session_id = request.form.get("session_id")
    scene_index = int(request.form.get("scene_index"))
    custom_prompt = request.form.get("custom_prompt", "").strip()
    
    session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
    if not os.path.exists(session_path):
        return jsonify({"success": False, "error": "Session not found"})
    
    with open(session_path, "r", encoding="utf-8") as f:
        session_data = json.load(f)
    
    # Use custom prompt if provided, otherwise use original
    if custom_prompt:
        prompt = custom_prompt
        print(f"[INFO] Using custom prompt for scene {scene_index}: {prompt[:80]}...")
    else:
        prompt = session_data["scene_prompts"][scene_index]
        print(f"[INFO] Using original prompt for scene {scene_index}: {prompt[:80]}...")
    
    # Regenerate image
    print(f"[REGEN] Generating image with prompt: {prompt[:100]}...")
    img_path = generate_image(prompt, str(OUT_DIR), width=1080, height=1920, model_id=session_data["image_model"])
    
    if img_path:
        img_filename = os.path.basename(img_path)
        print(f"[REGEN] Image generated successfully: {img_filename}")
        print(f"[REGEN] Full path: {img_path}")
        print(f"[REGEN] File exists: {os.path.exists(img_path)}")
        
        session_data["generated_images"][scene_index] = img_filename
        if custom_prompt:
            session_data["scene_prompts"][scene_index] = custom_prompt
        
        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)
        
        print(f"[REGEN] Session updated, returning filename: {img_filename}")
        return jsonify({"success": True, "image": img_filename})
    else:
        print(f"[REGEN] Image generation failed!")
        return jsonify({"success": False, "error": "Generation failed"})


@app.post("/render_final")
def render_final():
    """Render final video from session data"""
    import json
    
    session_id = request.form.get("session_id")
    
    # Get all values from request BEFORE generator starts (to avoid "Working outside of request context")
    use_viral_video = request.form.get("use_viral_video", "")
    viral_video_filename = request.form.get("viral_video_filename", "")
    
    # Load session data
    session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
    if not os.path.exists(session_path):
        from flask import Response
        def error_gen():
            yield "ERROR Session not found\n"
        return Response(error_gen(), mimetype="text/plain")
    
    with open(session_path, "r", encoding="utf-8") as f:
        session_data = json.load(f)
    
    def runner():
        try:
            yield "PROGRESS 70 Рендерим финальное видео...\n"
            
            import random
            import string
            random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
            base_name = f"clip_{random_id}"
            
            # Prepare scene prompts - use existing image paths
            scene_image_paths = [
                str(Path(OUT_DIR) / img) if img else None 
                for img in session_data["generated_images"]
            ]
            
            # Convert subtitle dicts back to SubtitleLine objects
            from app.utils.subtitles import SubtitleLine
            subs = [
                SubtitleLine(
                    index=sub["index"],
                    start=sub["start"],
                    end=sub["end"],
                    text=sub["text"]
                )
                for sub in session_data["subs"]
            ]
            
            from app.video.renderer import render_vertical_video
            voice_path = str(Path(OUT_DIR) / session_data["voice_mp3"])
            
            burn_subtitles_now = session_data["show_subtitles"] and not session_data.get("auto_viral_content", False)
            
            nosubs_path, burned_path, srt_path = render_vertical_video(
                background_video=None,
                background_image=None,
                voice_mp3=voice_path,
                subtitles=subs,
                output_dir=str(OUT_DIR),
                base_name=base_name,
                fps=session_data["fps"],
                scene_prompts=session_data["scene_prompts"],
                burn_subtitles=burn_subtitles_now,
                model_id=session_data["image_model"],
                existing_images=scene_image_paths
            )
            
            if session_data.get("auto_viral_content") and not session_data.get("viral_video"):
                yield "PROGRESS 85 Генерируем залипательный контент...\n"
                try:
                    from app.video.editor import get_viral_content_category, generate_viral_content_video
                    from moviepy.editor import VideoFileClip
                    import random
                    import string
                    
                    # Get video duration
                    video_clip = VideoFileClip(nosubs_path)
                    video_duration = video_clip.duration
                    video_clip.close()
                    
                    # Get category (use session value or random)
                    viral_category = session_data.get("viral_category")
                    viral_query = get_viral_content_category(viral_category if viral_category else None)
                    print(f"[VIRAL] Selected category: {viral_query}")
                    yield f"PROGRESS 86 Скачиваем видео: {viral_query}...\n"
                    
                    # Generate/download viral video
                    viral_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
                    viral_output = str(Path(OUT_DIR) / f"viral_{viral_id}.mp4")
                    print(f"[VIRAL] Calling generate_viral_content_video with query='{viral_query}', duration={video_duration}, output={viral_output}")
                    print(f"[VIRAL] Output directory exists: {os.path.exists(Path(viral_output).parent)}")
                    viral_video_path = generate_viral_content_video(viral_query, video_duration, viral_output)
                    print(f"[VIRAL] generate_viral_content_video returned: {viral_video_path}")
                    print(f"[VIRAL] Returned path exists: {os.path.exists(viral_video_path) if viral_video_path else False}")
                    if viral_video_path:
                        print(f"[VIRAL] File size: {os.path.getsize(viral_video_path) if os.path.exists(viral_video_path) else 'N/A'} bytes")
                    
                    if viral_video_path and os.path.exists(viral_video_path):
                        viral_filename = os.path.basename(viral_video_path)
                        
                        session_data["viral_video"] = viral_filename
                        with open(session_path, "w", encoding="utf-8") as f:
                            json.dump(session_data, f, ensure_ascii=False, indent=2)
                        print(f"[VIRAL] Updated session with viral_video: {viral_filename}")
                        
                        yield "PROGRESS 95 Залипательное видео готово!\n"
                        
                        yield "PROGRESS 96 Добавляем залипательное видео к основному...\n"
                        try:
                            from app.video.editor import add_picture_in_picture
                            from app.video.renderer import _burn_subtitles_with_pil
                            from app.utils.subtitles import SubtitleLine
                            
                            main_video_path = nosubs_path
                            temp_with_overlay = str(Path(OUT_DIR) / f"{base_name}_temp_with_overlay.mp4")
                            
                            add_picture_in_picture(
                                main_video_path=main_video_path,
                                overlay_video_path=viral_video_path,
                                output_path=temp_with_overlay,
                                position="bottom",
                                overlay_size=None
                            )
                            
                            final_output = str(Path(OUT_DIR) / f"{base_name}_with_viral.mp4")
                            
                            if session_data.get("show_subtitles", False):
                                subtitles = []
                                if "subs" in session_data:
                                    for idx, sub_dict in enumerate(session_data["subs"]):
                                        subtitles.append(SubtitleLine(
                                            index=sub_dict.get("index", idx + 1),
                                            start=sub_dict["start"],
                                            end=sub_dict["end"],
                                            text=sub_dict["text"]
                                        ))
                                
                                if subtitles:
                                    print(f"[PIP] Adding subtitles on top of video with overlay ({len(subtitles)} entries)...")
                                    _burn_subtitles_with_pil(
                                        video_path=temp_with_overlay,
                                        subtitles=subtitles,
                                        output_path=final_output
                                    )
                                    
                                    try:
                                        os.remove(temp_with_overlay)
                                    except:
                                        pass
                                    
                                    nosubs_path = final_output
                                    burned_path = final_output
                                else:
                                    print(f"[PIP] No subtitles found, using video with overlay only")
                                    os.rename(temp_with_overlay, final_output)
                                    nosubs_path = final_output
                                    burned_path = final_output
                            else:
                                print(f"[PIP] Subtitles not requested, using video with overlay only")
                                os.rename(temp_with_overlay, final_output)
                                nosubs_path = final_output
                                burned_path = final_output
                            
                            yield "PROGRESS 98 Залипательное видео добавлено!\n"
                        except Exception as e:
                            print(f"[WARN] Failed to add viral video: {e}")
                            import traceback
                            traceback.print_exc()
                            yield f"PROGRESS 98 Ошибка при добавлении залипательного видео: {e}\n"
                    else:
                        print(f"[VIRAL] Viral video not found or generation failed. Path: {viral_video_path}, exists: {os.path.exists(viral_video_path) if viral_video_path else False}")
                        yield "PROGRESS 90 ⚠️ Не удалось скачать залипательное видео, продолжаем без него...\n"
                except Exception as e:
                    print(f"[ERROR] Viral content failed: {e}")
                    import traceback
                    traceback.print_exc()
                    yield f"PROGRESS 90 ⚠️ Ошибка при добавлении залипательного видео: {e}\n"
            
            # Send RESULT with final video (with or without viral content)
            # Viral content is already added above if auto_viral_content was enabled
            yield "PROGRESS 100 Готово!\n"
            
            nos = os.path.basename(nosubs_path)
            bur = os.path.basename(burned_path) if burned_path else ""
            srt = os.path.basename(srt_path)
            
            # Always send: nosubs|burned|srt (consistent order)
            yield f"RESULT {nos}|{bur}|{srt}\n"
                
        except Exception as e:
            yield f"ERROR {e}\n"
    
    from flask import Response
    return Response(runner(), mimetype="text/plain")


@app.post("/upload_video_for_editing")
def upload_video_for_editing():
    """Upload video and extract subtitles automatically"""
    video_file = request.files.get("video_file")
    start_time = float(request.form.get("start_time", 0))
    end_time = float(request.form.get("end_time", 0))
    target_duration = float(request.form.get("target_duration", 0))
    language = request.form.get("language", "ru")
    
    if not video_file:
        return jsonify({"error": "No video file provided"}), 400
    
    video_path = _save_upload(video_file, OUT_DIR)
    
    def runner():
        try:
            yield "PROGRESS 10 Загружаем видео...\n"
            
            from app.video.editor import auto_trim_video, extract_subtitles_from_video
            import json
            import random
            import string
            
            # Trim video if needed
            trimmed_path = video_path
            if target_duration > 0 or end_time > 0:
                yield "PROGRESS 20 Обрезаем видео...\n"
                random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
                trimmed_path = str(Path(OUT_DIR) / f"trimmed_{random_id}.mp4")
                auto_trim_video(
                    video_path,
                    trimmed_path,
                    target_duration=target_duration if target_duration > 0 else None,
                    start_time=start_time,
                    end_time=end_time if end_time > 0 else None
                )
            
            yield "PROGRESS 30 Извлекаем субтитры из речи (Whisper AI)...\n"
            
            # Extract subtitles
            subtitles = extract_subtitles_from_video(trimmed_path, language=language)
            
            if not subtitles:
                yield "PROGRESS 50 Субтитры не найдены. Проверьте, есть ли речь в видео.\n"
                return
            
            yield f"PROGRESS 50 Найдено {len(subtitles)} субтитров!\n"
            
            # Convert to dict for JSON
            subs_dict = [
                {"index": sub.index, "start": sub.start, "end": sub.end, "text": sub.text}
                for sub in subtitles
            ]
            
            session_id = _hash_text(video_path + str(time.time()))
            session_data = {
                "session_id": session_id,
                "video_path": os.path.basename(trimmed_path),
                "original_video": os.path.basename(video_path),
                "subtitles": subs_dict,
                "language": language
            }
            
            session_path = str(Path(OUT_DIR) / f"edit_session_{session_id}.json")
            with open(session_path, "w", encoding="utf-8") as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)
            
            yield f"PROGRESS 100 Готово!\n"
            yield f"SESSION {json.dumps(session_data)}\n"
            
        except Exception as e:
            yield f"ERROR {e}\n"
            import traceback
            traceback.print_exc()
    
    from flask import Response
    return Response(runner(), mimetype="text/plain")


@app.post("/update_subtitles")
def update_subtitles():
    """Update edited subtitles"""
    session_id = request.form.get("session_id")
    subtitles_json = request.form.get("subtitles")  # JSON string
    
    if not session_id or not subtitles_json:
        return jsonify({"error": "Missing session_id or subtitles"}), 400
    
    try:
        import json
        subs_dict = json.loads(subtitles_json)
        
        session_path = str(Path(OUT_DIR) / f"edit_session_{session_id}.json")
        with open(session_path, "r", encoding="utf-8") as f:
            session_data = json.load(f)
        
        session_data["subtitles"] = subs_dict
        
        with open(session_path, "w", encoding="utf-8") as f:
            json.dump(session_data, f, ensure_ascii=False, indent=2)
        
        return jsonify({"success": True, "message": "Subtitles updated"})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.post("/regenerate_viral_content")
def regenerate_viral_content():
    """Regenerate viral content video with new query"""
    session_id = request.form.get("session_id")
    viral_category = request.form.get("viral_category", "")
    
    if not session_id:
        return jsonify({"error": "Missing session_id"}), 400
    
    def runner():
        try:
            import json
            import random
            import string
            
            # Try edit session first, then text session
            session_path = str(Path(OUT_DIR) / f"edit_session_{session_id}.json")
            if not os.path.exists(session_path):
                session_path = str(Path(OUT_DIR) / f"session_{session_id}.json")
            
            if not os.path.exists(session_path):
                yield "ERROR Session not found\n"
                return
            
            with open(session_path, "r", encoding="utf-8") as f:
                session_data = json.load(f)
            
            yield "PROGRESS 10 Загружаем данные...\n"
            
            if "video_path" in session_data:
                video_path = str(Path(OUT_DIR) / session_data["video_path"])
                main_video = VideoFileClip(video_path)
                main_duration = main_video.duration
                main_video.close()
            elif "voice_mp3" in session_data:
                voice_path = str(Path(OUT_DIR) / session_data["voice_mp3"])
                audio = AudioFileClip(voice_path)
                main_duration = audio.duration
                audio.close()
            else:
                yield "ERROR Cannot determine video duration\n"
                return
            
            yield "PROGRESS 20 Ищем новый залипательный контент в интернете...\n"
            
            from app.video.editor import get_viral_content_category, generate_viral_content_video
            
            viral_query = get_viral_content_category(viral_category if viral_category else None)
            yield f"PROGRESS 30 Категория: {viral_query}...\n"
            
            viral_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
            viral_video_path = str(Path(OUT_DIR) / f"viral_{viral_id}.mp4")
            
            # Download from YouTube (no API keys needed)
            generated_viral = generate_viral_content_video(
                query=viral_query,
                duration=main_duration,
                output_path=viral_video_path
            )
            
            if generated_viral and os.path.exists(generated_viral):
                viral_filename = os.path.basename(generated_viral)
                
                # Save viral video to session
                session_data["viral_video"] = viral_filename
                with open(session_path, "w", encoding="utf-8") as f:
                    json.dump(session_data, f, ensure_ascii=False, indent=2)
                
                yield "PROGRESS 100 Готово!\n"
                yield f"VIRAL_PREVIEW {viral_filename}\n"
            else:
                yield "ERROR Не удалось сгенерировать залипательное видео\n"
                
        except Exception as e:
            yield f"ERROR {e}\n"
            import traceback
            traceback.print_exc()
    
    from flask import Response
    return Response(runner(), mimetype="text/plain")


@app.post("/render_edited_video")
def render_edited_video():
    """Render final edited video with subtitles and overlay"""
    session_id = request.form.get("session_id")
    overlay_video_file = request.files.get("overlay_video")
    overlay_position = request.form.get("overlay_position", "bottom")  # "top", "bottom", "center"
    burn_subtitles = request.form.get("burn_subtitles", "1") == "1"
    auto_viral_content = request.form.get("auto_viral_content", "1") == "1"  # Auto-download viral content from YouTube
    
    if not session_id:
        return jsonify({"error": "Missing session_id"}), 400
    
    use_viral_video = request.form.get("use_viral_video", "")
    viral_video_filename = request.form.get("viral_video_filename", "")
    viral_category = request.form.get("viral_category", "")
    
    def runner():
        try:
            import json
            import random
            import string
            
            session_path = str(Path(OUT_DIR) / f"edit_session_{session_id}.json")
            with open(session_path, "r", encoding="utf-8") as f:
                session_data = json.load(f)
            
            yield "PROGRESS 10 Загружаем данные...\n"
            
            # Get video path
            video_path = str(Path(OUT_DIR) / session_data["video_path"])
            
            # Convert subtitle dicts to SubtitleLine objects
            from app.utils.subtitles import SubtitleLine
            subtitles = [
                SubtitleLine(
                    index=sub["index"],
                    start=sub["start"],
                    end=sub["end"],
                    text=sub["text"]
                )
                for sub in session_data["subtitles"]
            ]
            
            # Save overlay video if provided
            overlay_path = None
            if overlay_video_file:
                yield "PROGRESS 20 Загружаем overlay видео...\n"
                overlay_path = _save_upload(overlay_video_file, OUT_DIR)
            elif use_viral_video == "1" and viral_video_filename:
                # Use pre-generated viral video
                overlay_path = str(Path(OUT_DIR) / viral_video_filename)
                if not os.path.exists(overlay_path):
                    yield "PROGRESS 20 Вирусное видео не найдено, генерируем новое...\n"
                    overlay_path = None
            
            # Auto-generate viral content if enabled and no overlay provided
            if auto_viral_content and not overlay_path:
                yield "PROGRESS 25 Ищем залипательный контент в интернете...\n"
                
                from app.video.editor import get_viral_content_category, generate_viral_content_video
                from moviepy.editor import VideoFileClip
                
                # Get viral content category (user selected or random)
                viral_query = get_viral_content_category(viral_category if viral_category else None)
                yield f"PROGRESS 27 Категория: {viral_query}...\n"
                
                # Download viral content video
                import random
                import string
                viral_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
                viral_video_path = str(Path(OUT_DIR) / f"viral_{viral_id}.mp4")
                
                main_video_temp = VideoFileClip(video_path)
                main_duration = main_video_temp.duration
                main_video_temp.close()
                
                # Use API keys obtained at the start
                generated_viral = generate_viral_content_video(
                    query=viral_query,
                    duration=main_duration,
                    output_path=viral_video_path
                )
                
                if generated_viral and os.path.exists(generated_viral):
                    viral_filename = os.path.basename(generated_viral)
                    yield f"PROGRESS 30 Залипательное видео готово!\n"
                    
                    # If user already confirmed this video, use it immediately
                    if use_viral_video == "1" and viral_video_filename == viral_filename:
                        overlay_path = str(Path(OUT_DIR) / viral_filename)
                        yield "PROGRESS 35 Используем выбранное вирусное видео...\n"
                    else:
                        # Show preview but continue automatically (for auto mode)
                        yield f"VIRAL_PREVIEW {viral_filename}\n"
                        # Use the generated viral video automatically
                        overlay_path = str(Path(OUT_DIR) / viral_filename)
                        yield "PROGRESS 35 Используем залипательное видео...\n"
                else:
                    yield "PROGRESS 30 Не удалось скачать залипательное видео, продолжаем без него...\n"
                    overlay_path = None
            
            yield "PROGRESS 30 Рендерим финальное видео...\n"
            
            # Render edited video
            from app.video.editor import render_edited_video
            
            random_id = ''.join(random.choices(string.ascii_lowercase + string.digits, k=8))
            base_name = f"edited_{random_id}"
            output_path = str(Path(OUT_DIR) / f"{base_name}.mp4")
            
            # Render final video
            with_subs, nosubs, srt = render_edited_video(
                video_path=video_path,
                subtitles=subtitles,
                overlay_video_path=overlay_path,
                overlay_position=overlay_position,
                output_path=output_path,
                burn_subtitles=burn_subtitles,
                auto_viral_content=auto_viral_content,
                viral_category=viral_category if viral_category else None
            )
            
            yield "PROGRESS 100 Готово!\n"
            
            nos = os.path.basename(nosubs)
            bur = os.path.basename(with_subs) if with_subs else ""
            srt_file = os.path.basename(srt) if srt else ""
            
            yield f"RESULT {nos}|{bur}|{srt_file}\n"
            
        except Exception as e:
            yield f"ERROR {e}\n"
            import traceback
            traceback.print_exc()
    
    from flask import Response
    return Response(runner(), mimetype="text/plain")


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8080"))
    # Disable debug mode to prevent model reloading on file changes
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)


