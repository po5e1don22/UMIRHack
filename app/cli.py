import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from app.llm.gemini_client import generate_script_sync
from app.tts.tts import synthesize_tts
from app.utils.subtitles import allocate_timings
from app.video.renderer import render_vertical_video


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Generate a vertical short video via CLI.")
    parser.add_argument("--topic", required=True, help="Тема/идея ролика")
    parser.add_argument("--voice-lang", default=os.getenv("VOICE_LANG", "ru"), help="Язык озвучки (ru|en)")
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", "gemini-2.5-flash"))
    parser.add_argument("--api-key", default=os.getenv("GEMINI_API_KEY", ""))
    parser.add_argument("--bg-video", default=None, help="Путь к фоновому видео (опц.)")
    parser.add_argument("--bg-image", default=None, help="Путь к фоновой картинке (опц.)")
    parser.add_argument("--fps", type=int, default=int(os.getenv("FPS", "30")), help="FPS итога")
    parser.add_argument("--out-dir", default=os.getenv("OUTPUT_DIR", "assets/output"), help="Каталог вывода")
    parser.add_argument("--name", default="clip_cli", help="Базовое имя файла вывода")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    print("[1/4] Генерация сценария...")
    lines = generate_script_sync(
        args.topic,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    if not lines:
        raise SystemExit("LLM вернул пустой сценарий.")
    for ln in lines:
        print(" -", ln)

    print("[2/4] Озвучка (gTTS)...")
    voice_mp3, voice_dur = synthesize_tts(lines, voice_lang=args.voice_lang, out_dir=args.out_dir)
    print(f"Длительность: ~{voice_dur:.1f} сек")

    print("[3/4] Субтитры...")
    subs = allocate_timings(lines, total_duration=voice_dur)

    print("[4/4] Рендер...")
    nosubs_path, burned_path, srt_path = render_vertical_video(
        background_video=args.bg_video,
        background_image=args.bg_image,
        voice_mp3=voice_mp3,
        subtitles=subs,
        output_dir=args.out_dir,
        base_name=args.name,
        fps=args.fps,
    )

    print("\nГотово!")
    print("MP4 (no subs):", nosubs_path)
    if burned_path:
        print("MP4 (with subs):", burned_path)
    else:
        print("Не удалось прожечь сабы. Используйте MP4 + SRT.")
    print("SRT:", srt_path)


if __name__ == "__main__":
    main()


