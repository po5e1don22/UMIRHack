import io
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from app.llm.gemini_client import generate_script_sync
from app.tts.tts import synthesize_tts
from app.utils.subtitles import allocate_timings
from app.video.renderer import render_vertical_video


load_dotenv()

OUTPUT_DIR = "assets/output"
ASSETS_DIR = "assets/backgrounds"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
Path(ASSETS_DIR).mkdir(parents=True, exist_ok=True)


def _save_uploaded_file(uploaded, dirpath: str) -> Optional[str]:
    if not uploaded:
        return None
    os.makedirs(dirpath, exist_ok=True)
    filepath = str(Path(dirpath) / uploaded.name)
    with open(filepath, "wb") as f:
        f.write(uploaded.getbuffer())
    return filepath


st.set_page_config(page_title="UMIRHack: TikTok Video Generator", page_icon="[VIDEO]", layout="centered")
st.title("[VIDEO] Генератор вертикальных видео")
st.caption("MVP: Gemini + gTTS + MoviePy. Подходит для клипов/шортсов/тиктока")

with st.sidebar:
    st.subheader("Модель LLM")
    provider = st.selectbox(
        "Провайдер",
        options=["Gemini", "OpenRouter", "Groq", "Ollama (локально)"],
        index=0,
    )
    default_base = {
        "Gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "OpenRouter": "https://openrouter.ai/api/v1",
        "Groq": "https://api.groq.com/openai/v1",
        "Ollama (локально)": "http://localhost:11434/v1",
    }[provider]
    default_model = {
        "Gemini": "gemini-2.5-flash",
        "OpenRouter": "meta-llama/llama-3.1-8b-instruct",
        "Groq": "llama-3.1-8b-instant",
        "Ollama (локально)": "llama3.1",
    }[provider]
    base_url = st.text_input("Base URL", value=default_base)
    model = st.text_input("Model", value=default_model)
    api_key = st.text_input(
        "API Key",
        value=os.getenv("GEMINI_API_KEY", "ollama" if "Ollama" in provider else ""),
        type="password",
        help="Для Ollama можно оставить 'ollama'. Для OpenRouter/Groq/Gemini укажи реальный ключ.",
    )

with st.expander("Параметры", expanded=True):
    topic = st.text_input("Тема/идея ролика", value="Как быстро учиться новому?")
    voice_lang = st.selectbox("Язык озвучки", options=["ru", "en"], index=0)
    col1, col2 = st.columns(2)
    with col1:
        bg_video = st.file_uploader("Фоновое видео (опционально)", type=["mp4", "mov", "mkv"])
    with col2:
        bg_image = st.file_uploader("Фоновая картинка (опционально)", type=["jpg", "jpeg", "png"])
    fps = st.slider("FPS", min_value=24, max_value=60, value=30, step=6)

if st.button("Сгенерировать видео", type="primary"):
    if not topic.strip():
        st.error("Введите тему.")
        st.stop()
    start_ts = time.time()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"clip_{timestamp}"

    with st.status("Генерируем сценарий в Gemini...", expanded=True) as status:
        try:
            lines = generate_script_sync(topic, model=model, base_url=base_url, api_key=api_key)
            if not lines:
                st.error("Пустой ответ модели. Попробуйте другую формулировку.")
                st.stop()
            st.write("Сценарий:")
            for ln in lines:
                st.write(f"- {ln}")
            status.update(label="Сценарий готов.", state="complete")
        except Exception as e:
            st.error(f"Ошибка LLM: {e}")
            st.stop()

    with st.status("Синтез озвучки (gTTS)...", expanded=True) as status:
        try:
            voice_mp3, voice_dur = synthesize_tts(lines, voice_lang=voice_lang, out_dir=OUTPUT_DIR)
            st.write(f"Длительность: ~{voice_dur:.1f} сек")
            status.update(label="Озвучка готова.", state="complete")
        except Exception as e:
            st.error(f"Ошибка TTS: {e}")
            st.stop()

    with st.status("Генерация субтитров...", expanded=True) as status:
        try:
            subs = allocate_timings(lines, total_duration=voice_dur)
            status.update(label="Субтитры готовы.", state="complete")
        except Exception as e:
            st.error(f"Ошибка сабов: {e}")
            st.stop()

    bg_video_path = _save_uploaded_file(bg_video, ASSETS_DIR) if bg_video else None
    bg_image_path = _save_uploaded_file(bg_image, ASSETS_DIR) if bg_image else None

    with st.status("Рендер видео...", expanded=True) as status:
        try:
            nosubs_path, burned_path, srt_path = render_vertical_video(
                background_video=bg_video_path,
                background_image=bg_image_path,
                voice_mp3=voice_mp3,
                subtitles=subs,
                output_dir=OUTPUT_DIR,
                base_name=base_name,
                fps=fps,
            )
            status.update(label="Рендер завершён.", state="complete")
        except Exception as e:
            st.error(f"Ошибка рендера: {e}")
            st.stop()

    st.success("Готово!")
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("Видеофайл (без прожжённых сабов):")
        with open(nosubs_path, "rb") as f:
            st.download_button("Скачать MP4 (no-subs)", data=f, file_name=Path(nosubs_path).name, mime="video/mp4")
    with col_b:
        if burned_path and Path(burned_path).exists():
            st.write("Видеофайл (с прожжёнными сабами):")
            with open(burned_path, "rb") as f:
                st.download_button("Скачать MP4 (with-subs)", data=f, file_name=Path(burned_path).name, mime="video/mp4")
        else:
            st.info("Не удалось прожечь сабы через ffmpeg. Используйте MP4 + SRT.")
    st.write("SRT субтитры:")
    with open(srt_path, "rb") as f:
        st.download_button("Скачать SRT", data=f, file_name=Path(srt_path).name, mime="text/plain")

    elapsed = time.time() - start_ts
    st.caption(f"Время: {elapsed:.1f} сек")


