import asyncio
import os
from typing import List, Optional
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv
from openai import AsyncOpenAI


load_dotenv()


def _build_client(api_key: Optional[str] = None, base_url: Optional[str] = None) -> AsyncOpenAI:
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("API key is not set. Provide via UI or GEMINI_API_KEY.")

    # Do not proxy localhost to allow Ollama/local servers to work even if HTTP_PROXY is set
    resolved_base = base_url or os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    parsed = urlparse(resolved_base)
    host = (parsed.hostname or "").lower()
    if host in {"localhost", "127.0.0.1"}:
        proxy = None
    else:
        proxy = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY")

    http_client = httpx.AsyncClient(proxy=proxy) if proxy else httpx.AsyncClient()
    client = AsyncOpenAI(
        api_key=key,
        http_client=http_client,
        base_url=resolved_base,
    )
    return client


STORY_PROMPT = """Ты мастер-рассказчик, создающий захватывающие истории для TikTok/Reels.

СТРУКТУРА ИСТОРИИ (ОБЯЗАТЕЛЬНА):

1. ХУК (1-2 фразы): Мощное начало с интригой
   "То, что я увидел в заброшенном доме, изменило мою жизнь навсегда"
   "Эта история произошла со мной три года назад"

2. ЭКСПОЗИЦИЯ (2-3 фразы): Знакомство с героем и ситуацией
   "Я работал ночным охранником в старом здании больницы"
   "Мне было двадцать два года, и я не верил в паранормальное"
   "Но та ночь все изменила"

3. ЗАВЯЗКА (2-3 фразы): Начало конфликта
   "В три часа ночи я услышал странный звук с третьего этажа"
   "Хотя там не должно было никого быть"
   "Я взял фонарик и пошел проверить"

4. РАЗВИТИЕ (3-4 фразы): Нарастание напряжения
   "С каждым шагом звук становился громче"
   "Я открыл дверь в старую операционную"
   "То, что я увидел, заставило мое сердце остановиться"
   "На столе лежала открытая медицинская карта с моим именем"

5. КУЛЬМИНАЦИЯ (2-3 фразы): Пик напряжения
   "Вдруг все огни погасли"
   "Я почувствовал чье-то холодное дыхание на шее"
   "И услышал шепот - Ты следующий"

6. РАЗВЯЗКА (2-3 фразы): Разрешение конфликта
   "Я выбежал из здания и больше туда не вернулся"
   "На следующий день я узнал - в той операционной двадцать лет назад умер человек с моим именем"
   "Его последние слова были - Я вернусь"

ПРАВИЛА:
- ЛОГИЧЕСКАЯ цепочка: каждая фраза вытекает из предыдущей
- ДЕТАЛИ создают атмосферу: "старое здание больницы", "три часа ночи", "холодное дыхание"
- НАРАСТАНИЕ напряжения: от спокойного к пугающему
- КОНКРЕТИКА: не "что-то странное" → а "медицинская карта с моим именем"
- Короткие фразы 5-12 слов для динамики
- 12-15 строк ВСЕГО
- Чистый русский без англицизмов

ТИПЫ ИСТОРИЙ:
- Страшные: паранормальное, мистика, триллер
- Интересные: необычные случаи, совпадения, повороты судьбы
- Мотивирующие: преодоление, успех, вдохновение

СТИЛЬ: Интригующий, напряженный, захватывающий"""

SYSTEM_PROMPT = """Ты топовый создатель вирусных видео для TikTok/Reels с миллионами просмотров.

ГЛАВНОЕ ПРАВИЛО: ПОЛНОЕ РАСКРЫТИЕ ТЕМЫ С КОНКРЕТНЫМИ ДЕТАЛЯМИ!

ПЛОХО (абстрактно):
"Используй этот лайфхак для уборки"
"Эта машина очень быстрая"
"Попробуй это блюдо"

ХОРОШО (конкретно):
"Смешай соду с уксусом - удалит любую грязь за минуту"
"Феррари эФ восемь разгоняется до трехсот километров в час"
"Идеальные суши с лососем - рис, васаби, свежая рыба"

ОБЯЗАТЕЛЬНАЯ СТРУКТУРА:
1. КРЮЧОК (1-2 фразы): Сильное начало с цифрами/интригой
   Примеры: "Три секрета которые изменят твою жизнь"
            "Вот что происходит когда смешиваешь это"

2. ОСНОВНОЙ КОНТЕНТ (8-10 фраз): КОНКРЕТНОЕ раскрытие темы
   
   Если ЛАЙФХАКИ → каждый лайфхак отдельно:
   "Первый лайфхак - налей кипяток в раковину"
   "Добавь две ложки соды прямо в слив"
   "Подожди пять минут - засор исчезнет"
   
   Если ТОП-список → конкретные названия/цифры:
   "Первое место - Ламборгини Авентадор за двести тысяч долларов"
   "Разгон до ста за две и девять секунды"
   "Мощность семьсот лошадиных сил"
   
   Если РЕЦЕПТ → конкретные ингредиенты/действия:
   "Возьми двести грамм муки и три яйца"
   "Смешай до однородной массы"
   "Выпекай двадцать минут при ста восьмидесяти градусах"

3. КОНЦОВКА (1-2 фразы): Призыв/вывод
   "Попробуй прямо сейчас и напиши результат"
   "Сохрани это видео чтобы не потерять"

ПРАВИЛА:
- БЕЗ нумерации (1, 2, 3) в тексте - замени словами (первый, второй, третий)
- КОНКРЕТНЫЕ цифры, названия, количества
- Короткие фразы 5-12 слов максимум
- 10-12 строк ВСЕГО
- Эмоционально, энергично, уверенно
- ЧИСТЫЙ РУССКИЙ! Английское транслитерируй: Ferrari→Феррари, iPhone→айфон

ГЛАВНОЕ: В КАЖДОЙ ФРАЗЕ ДОЛЖНА БЫТЬ КОНКРЕТНАЯ ИНФОРМАЦИЯ!
Не "это круто" → а "разгоняется до трехсот километров"
Не "попробуй" → а "возьми двести грамм сахара"
Не "очень вкусно" → а "сочный стейк с хрустящей корочкой"

СТИЛЬ: Дерзкий, информативный, максимально конкретный"""


async def generate_script_with_visuals(
    topic: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[List[str], List[str]]:
    """
    Generate script and visual descriptions for each scene.
    Returns: (list of texts for voiceover, list of prompts for images)
    """
    selected_model = model or os.getenv("LLM_MODEL", "gemini-2.5-flash")
    client = _build_client(api_key=api_key, base_url=base_url)
    
    story_keywords = [
        "история", "случай", "произошло", "рассказ", "страшная", "страшный",
        "мистика", "паранормальное", "однажды", "было", "жил", "встретил",
        "приключение", "событие", "испытал", "пережил", "story", "tale"
    ]
    
    topic_lower = topic.lower()
    is_story = any(keyword in topic_lower for keyword in story_keywords)
    
    system_prompt = STORY_PROMPT if is_story else SYSTEM_PROMPT
    
    print(f"[LLM] Content type: {'STORY' if is_story else 'INFO'}")
    
    try:
        resp = await client.chat.completions.create(
            model=selected_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"""Тема видео: {topic}

{"Сгенерируй ИСТОРИЮ с правильной драматургией (хук → экспозиция → завязка → развитие → кульминация → развязка)!" if is_story else "ВАЖНО: Сгенерируй ДЕТАЛЬНЫЙ сценарий с КОНКРЕТНОЙ информацией!"}

{'''Примеры ПЛОХО (для историй):
TEXT: Что-то странное произошло
TEXT: Я испугался
TEXT: Это было жутко

Примеры ХОРОШО (для историй):
TEXT: В три часа ночи я услышал скрип двери
TEXT: Мои руки дрожали когда я открыл дверь
TEXT: Передо мной стояла фигура в белом плаще

Сгенерируй историю в формате:
TEXT: [фраза истории на русском, логично продолжающая предыдущую]
IMAGE: [атмосферное описание сцены на АНГЛИЙСКОМ]

ВАЖНО: 
- ЛОГИЧЕСКАЯ ЦЕПОЧКА - каждая фраза вытекает из предыдущей!
- КОНКРЕТНЫЕ ДЕТАЛИ - "три часа ночи", "белый плащ", "холодное дыхание"
- НАРАСТАНИЕ НАПРЯЖЕНИЯ - от спокойного к кульминации''' if is_story else '''Примеры ПЛОХО (абстрактно):
TEXT: Первый способ - самый эффективный
TEXT: Эта машина невероятно быстрая
TEXT: Попробуй это блюдо

Примеры ХОРОШО (конкретно):
TEXT: Первый способ - смешай соду с уксусом один к одному
TEXT: Феррари разгоняется до трехсот километров за одиннадцать секунд
TEXT: Идеальные суши - свежий лосось рис васаби на деревянной тарелке

Сгенерируй сценарий в формате:
TEXT: [КОНКРЕТНАЯ фраза на русском с цифрами/деталями и знаками препинания]
IMAGE: [ДЕТАЛЬНОЕ описание на АНГЛИЙСКОМ для AI генератора]'''}

{'''ПРИМЕРЫ IMAGE для историй:

TEXT: То что я увидел в заброшенном доме изменило мою жизнь
IMAGE: abandoned old house at night, broken windows, overgrown garden, eerie moonlight, dramatic atmosphere, cinematic horror photography, vertical 9:16 composition

TEXT: Я работал ночным охранником в старом здании больницы
IMAGE: night security guard in dark hospital corridor, flashlight beam, long shadows, institutional green walls, horror atmosphere, cinematic lighting, vertical 9:16 composition

TEXT: В три часа ночи я услышал странный звук с третьего этажа
IMAGE: dark empty staircase leading up, dim emergency lighting, shadows on walls, eerie atmosphere, suspense photography, vertical 9:16 composition

TEXT: На столе лежала открытая медицинская карта с моим именем
IMAGE: old medical file on rusty metal table, close-up shot, dim overhead light, dust particles in air, horror still life, dramatic lighting, vertical 9:16 composition

TEXT: Вдруг все огни погасли и я почувствовал холодное дыхание
IMAGE: complete darkness, small flashlight beam cutting through black, mysterious shadow figure barely visible, horror atmosphere, cinematic suspense, vertical 9:16 composition''' if is_story else ""}

КРИТИЧЕСКИ ВАЖНО для IMAGE:
1. Пиши IMAGE на АНГЛИЙСКОМ языке!
2. ОБЯЗАТЕЛЬНО включай ВСЕ объекты/персонажи из TEXT:
   - Если в TEXT упоминается "колобок" → IMAGE ДОЛЖЕН содержать "gingerbread man" или "round bread character"
   - Если в TEXT упоминается "лиса" → IMAGE ДОЛЖЕН содержать "fox" или "red fox"
   - Если в TEXT упоминается "волк" → IMAGE ДОЛЖЕН содержать "wolf" или "gray wolf"
   - Если в TEXT упоминается "медведь" → IMAGE ДОЛЖЕН содержать "bear"
   - ВСЕГДА переводи и включай ВСЕ упомянутые объекты/персонажи в IMAGE!
3. СТРОГОЕ соответствие теме:
   - Если тема "про еду" → ВСЕ IMAGE только про еду, никаких зданий!
   - Если тема "про машины" → ВСЕ IMAGE только машины!
   - Если тема "про гаджеты" → ВСЕ IMAGE только гаджеты!
4. Максимум деталей:
   - Что именно за объект (модель, вид, цвет)
   - Ракурс съемки (close-up, top-down, front view)
   - Окружение/фон (wooden table, racing track, studio)
   - Освещение (golden hour, dramatic lighting, natural daylight)
   - Стиль (professional food photography, automotive photo)
4. Всегда добавляй: "vertical 9:16 composition"

ПРИМЕРЫ для темы "Топ 3 японских блюда":

TEXT: Первое место - идеально свернутые суши с лососем!
IMAGE: perfectly rolled sushi with fresh salmon, avocado and rice, on wooden plate, soy sauce dish and pickled ginger nearby, top-down view, japanese restaurant setting, macro food photography, sharp details, vertical 9:16 composition

TEXT: Второе - хрустящая темпура с креветками!
IMAGE: golden crispy tempura shrimp on white plate, garnished with lemon wedge and dipping sauce, close-up shot, professional food photography, natural lighting, vertical 9:16 composition

TEXT: Третье - ароматный рамен с яйцом и свининой!
IMAGE: steaming hot ramen noodles in black bowl, soft-boiled egg halves, pork slices, green onions, chopsticks beside, overhead view, japanese food photography, warm lighting, vertical 9:16 composition

ПРИМЕРЫ для темы "Топ 3 суперкара":

TEXT: Номер один - Феррари эФ восемь Трибуто!
IMAGE: red Ferrari F8 Tributo sports car, front three-quarter view, racing track circuit background, golden hour lighting, professional automotive photography, sharp focus, dramatic, ultra detailed, vertical 9:16 composition

TEXT: Номер два - Ламборгини Авентадор!
IMAGE: yellow Lamborghini Aventador supercar, side profile shot, wet city street at night, neon light reflections, dramatic cinematic lighting, professional photo, ultra detailed, vertical 9:16 composition

TEXT: Номер три - Макларен семьсот двадцать эС!
IMAGE: orange McLaren 720S hypercar, rear three-quarter view, mountain road background, sunset sky, professional automotive photography, motion blur effect, ultra sharp, vertical 9:16 composition

ПРИМЕРЫ для темы "Три лайфхака для уборки":

TEXT: Вот три секрета идеальной чистоты за пять минут!
IMAGE: sparkling clean modern kitchen, shiny surfaces, organized countertop, bright natural lighting, home interior photography, vertical 9:16 composition

TEXT: Первый лайфхак - смешай соду с уксусом один к одному
IMAGE: baking soda box and vinegar bottle on kitchen counter, measuring cup nearby, close-up shot, household items photography, soft lighting, vertical 9:16 composition

TEXT: Налей смесь в раковину и подожди три минуты
IMAGE: kitchen sink drain with bubbling foam, close-up detail shot, clean white sink, natural daylight, household cleaning photography, vertical 9:16 composition

TEXT: Второй лайфхак - используй лимон для микроволновки
IMAGE: fresh lemon cut in half on white plate inside microwave, close-up shot, bright kitchen lighting, household photography, vertical 9:16 composition

TEXT: Третий лайфхак - старая зубная щетка для труднодоступных мест
IMAGE: toothbrush cleaning tile grout, close-up detail shot, bathroom tiles background, cleaning process photography, sharp focus, vertical 9:16 composition

TEXT: Попробуй прямо сейчас и увидишь результат!
IMAGE: perfectly clean sparkling bathroom, organized space, fresh towels, bright lighting, home interior photography, vertical 9:16 composition

 ПОМНИ: {"Каждая TEXT фраза истории должна ЛОГИЧНО продолжать предыдущую!" if is_story else "Каждая TEXT фраза должна содержать КОНКРЕТНЫЕ детали (цифры, названия, действия)!"}
{"НЕ 'что-то случилось' → а 'в три часа ночи я услышал скрип двери'" if is_story else "НЕ 'это работает' → а 'подожди три минуты'"}
{"НЕ 'было страшно' → а 'мои руки дрожали когда я открыл дверь'" if is_story else "НЕ 'попробуй способ' → а 'смешай соду с уксусом один к одному'"}
{"НЕ 'я испугался' → а 'передо мной стояла фигура в белом плаще'" if is_story else "НЕ 'очень быстро' → а 'разгоняется до трехсот километров за одиннадцать секунд'"}

Сделай {"12-15" if is_story else "10-12"} таких пар. {"ИСТОРИЯ = ЛОГИЧЕСКАЯ ЦЕПОЧКА + НАРАСТАНИЕ НАПРЯЖЕНИЯ!" if is_story else "КАЖДАЯ TEXT = МАКСИМУМ КОНКРЕТИКИ!"} ВИЗУАЛ = СТРОГО ПО ТЕМЕ! ОБЯЗАТЕЛЬНЫ знаки препинания!"""},
            ],
        )
        content = resp.choices[0].message.content or ""
        
        lines = []
        visuals = []
        current_text = None
        
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("TEXT:") or line.startswith("ТЕКСТ:"):
                current_text = line.replace("TEXT:", "").replace("ТЕКСТ:", "").strip()
            elif (line.startswith("IMAGE:") or line.startswith("ВИЗУАЛ:")) and current_text:
                visual = line.replace("IMAGE:", "").replace("ВИЗУАЛ:", "").strip()
                lines.append(current_text)
                visuals.append(visual)
                current_text = None
        
        if not lines:
            lines = [l.strip() for l in content.splitlines() if l.strip() and not l.startswith(("ВИЗУАЛ", "IMAGE", "Visual"))]
            visuals = [f"{topic}, professional photography, cinematic, vertical 9:16" for _ in lines]
        
        return lines[:12], visuals[:12]
    finally:
        await client.close()


async def generate_script(
    topic: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    """
    Возвращает список коротких реплик (строк) сценария.
    """
    lines, _ = await generate_script_with_visuals(topic, model, base_url, api_key)
    return lines


def generate_script_sync(
    topic: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> List[str]:
    return asyncio.run(generate_script(topic, model=model, base_url=base_url, api_key=api_key))


def generate_script_with_visuals_sync(
    topic: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> tuple[List[str], List[str]]:
    return asyncio.run(generate_script_with_visuals(topic, model=model, base_url=base_url, api_key=api_key))


