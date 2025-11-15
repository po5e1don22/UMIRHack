import os
import gc
from pathlib import Path
from typing import Optional

try:
    import torch
    from diffusers import (
        StableDiffusionPipeline, 
        AutoPipelineForText2Image,
        DPMSolverMultistepScheduler
    )
    from PIL import Image
    
    if torch.cuda.is_available():
        try:
            test_tensor = torch.zeros(1).cuda()
            del test_tensor
            DEVICE = "cuda"
            DTYPE = torch.float16
            print(f"[GPU] CUDA available! GPU: {torch.cuda.get_device_name(0)}")
            print(f"[GPU] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        except Exception as e:
            print(f"[GPU] CUDA available but not working: {e}")
            print("[CPU] Switching to CPU...")
            DEVICE = "cpu"
            DTYPE = torch.float32
    else:
        DEVICE = "cpu"
        DTYPE = torch.float32
        print("[CPU] GPU not found, using CPU")
    
    torch.set_num_threads(os.cpu_count() or 4)
    torch.set_num_interop_threads(os.cpu_count() or 4)
    
    try:
        torch.backends.mkldnn.enabled = True
    except:
        pass
    
    TORCH_AVAILABLE = True
except ImportError as e:
    TORCH_AVAILABLE = False
    DEVICE = "cpu"
    DTYPE = None
    print(f"[WARN] PyTorch/diffusers not available: {e}")

# Model cache directory
MODELS_CACHE = Path(__file__).parent.parent.parent / "models_cache"
MODELS_CACHE.mkdir(exist_ok=True)

# Global pipe storage
_pipe = None
_current_model_id = None

# Model configurations
MODELS = {
    "sd15": {
        "name": "runwayml/stable-diffusion-v1-5",
        "display": "Stable Diffusion 1.5 (быстрая, ~4GB)",
        "steps": 20,
        "width": 512,
        "height": 896,
        "realistic": 3,
        "speed": 5
    },
    "sdxl_turbo": {
        "name": "stabilityai/sdxl-turbo",
        "display": "SDXL Turbo (баланс скорости и качества, ~6GB)",
        "steps": 4,
        "width": 512,
        "height": 896,
        "realistic": 4,
        "speed": 4
    },
    "sdxl_lightning": {
        "name": "ByteDance/SDXL-Lightning",
        "display": "SDXL Lightning (очень быстро, ~6GB)",
        "steps": 4,
        "width": 512,
        "height": 896,
        "realistic": 5,
        "speed": 5
    },
    "kandinsky22": {
        "name": "kandinsky-community/kandinsky-2-2-decoder",
        "display": "Kandinsky 2.2 (русская модель, ~6GB)",
        "steps": 12,
        "width": 384,
        "height": 672,
        "realistic": 4,
        "speed": 3
    }
}


def _init_sd(model_id: str = "sd15"):
    """
    Initialize Stable Diffusion model with disk caching
    """
    global _pipe, _current_model_id
    
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch/diffusers not installed. Install: pip install diffusers transformers torch")
    
    if model_id not in MODELS:
        raise ValueError(f"Unknown model: {model_id}. Available: {list(MODELS.keys())}")
    
    if _pipe is not None and _current_model_id == model_id:
        print(f"[CACHE] Model {model_id} already loaded, reusing...")
        return _pipe
    
    if _pipe is not None and _current_model_id != model_id:
        print(f"[INFO] Switching from {_current_model_id} to {model_id}...")
        del _pipe
        _pipe = None
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
    
    model_config = MODELS[model_id]
    model_name = model_config["name"]
    model_display = model_config["display"]
    
    cache_model_path = MODELS_CACHE / model_id
    cache_model_path.mkdir(parents=True, exist_ok=True)
    
    # Clear GPU memory before loading new model
    if DEVICE == "cuda":
        gc.collect()
        torch.cuda.empty_cache()
        print("[GPU] Cleared VRAM")
    
    print(f"[LOAD] Loading model: {model_display}...")
    print(f"[LOAD] Model name: {model_name}")
    print(f"[LOAD] Device: {DEVICE.upper()}")
    
    try:
        if model_id == "kandinsky22":
            from diffusers import KandinskyV22Pipeline, KandinskyV22PriorPipeline
            from transformers import CLIPVisionModelWithProjection
            
            prior_model_id = "kandinsky-community/kandinsky-2-2-prior"
            decoder_model_id = "kandinsky-community/kandinsky-2-2-decoder"
            
            prior_cache = MODELS_CACHE / "kandinsky22" / "prior"
            decoder_cache = MODELS_CACHE / "kandinsky22" / "decoder"
            
            prior_cache.mkdir(parents=True, exist_ok=True)
            decoder_cache.mkdir(parents=True, exist_ok=True)
            
            print("[KANDINSKY] Loading prior model...")
            prior = KandinskyV22PriorPipeline.from_pretrained(
                prior_model_id,
                cache_dir=str(MODELS_CACHE),
                torch_dtype=DTYPE,
                local_files_only=False
            )
            prior = prior.to(DEVICE)
            
            print("[KANDINSKY] Loading decoder model...")
            _pipe = KandinskyV22Pipeline.from_pretrained(
                decoder_model_id,
                prior=prior,
                cache_dir=str(MODELS_CACHE),
                torch_dtype=DTYPE,
                local_files_only=False
            )
        elif "sdxl" in model_id:
            print(f"[SDXL] Loading {model_id}...")
            _pipe = AutoPipelineForText2Image.from_pretrained(
                model_name,
                cache_dir=str(MODELS_CACHE),
                torch_dtype=DTYPE,
                variant="fp16" if DEVICE == "cuda" else None,
                local_files_only=False
            )
        else:
            print(f"[SD] Loading {model_id}...")
            _pipe = StableDiffusionPipeline.from_pretrained(
                model_name,
                cache_dir=str(MODELS_CACHE),
                torch_dtype=DTYPE,
                variant="fp16" if DEVICE == "cuda" else None,
                local_files_only=False
            )
        
        # Save to cache if not already cached (skip for kandinsky22 as it has separate prior/decoder)
        if model_id != "kandinsky22" and not (cache_model_path / "model_index.json").exists():
            print("[CACHE] Saving for future use...")
            _pipe.save_pretrained(cache_model_path)
            print(f"[OK] Model cached!")
        
        # Use faster scheduler if not SDXL Turbo or Kandinsky (they have own schedulers)
        if model_id not in ["sdxl_turbo", "kandinsky22"]:
            _pipe.scheduler = DPMSolverMultistepScheduler.from_config(_pipe.scheduler.config)
        
        # Move model to selected device (GPU or CPU)
        print(f"[DEVICE] Moving model to {DEVICE.upper()}...")
        _pipe = _pipe.to(DEVICE)
        
        # GPU-specific optimizations
        if DEVICE == "cuda":
            # Try to enable memory efficient attention (requires xformers - optional)
            if hasattr(_pipe, 'enable_xformers_memory_efficient_attention'):
                try:
                    _pipe.enable_xformers_memory_efficient_attention()
                    print("[GPU] ✅ xformers memory efficient attention enabled!")
                except Exception as e:
                    print(f"[GPU] xformers not available (optional, skipping): {e}")
            
            # Enable TF32 for faster computation on Ampere+ GPUs
            if torch.cuda.get_device_capability()[0] >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                print("[GPU] TF32 acceleration enabled (Ampere+)")
            
            print(f"[OK] {model_display} loaded on GPU!")
        else:
            print(f"[OK] {model_display} loaded on CPU!")
        
        _current_model_id = model_id
        
        return _pipe
    
    except Exception as e:
        print(f"[ERROR] Failed to load model {model_id}: {e}")
        import traceback
        traceback.print_exc()
        raise


def _translate_and_enhance_prompt(prompt: str) -> str:
    """
    Translate Russian prompt to English and enhance for better image generation.
    Simple translation dictionary for common words.
    """
    translations = {
        "красивый": "beautiful",
        "детальный": "detailed",
        "реалистичный": "realistic",
        "профессиональный": "professional",
        "качественный": "high quality",
        "яркий": "vibrant",
        "насыщенный": "saturated",
        "контрастный": "high contrast",
        "четкий": "sharp",
        "резкий": "crisp",
        "кинематографический": "cinematic",
        "атмосферный": "atmospheric",
        "драматический": "dramatic",
        "эпический": "epic",
        "величественный": "majestic",
        "загадочный": "mysterious",
        "романтический": "romantic",
        "энергичный": "energetic",
        "динамичный": "dynamic",
        "статичный": "static",
        "спокойный": "calm",
        "мирный": "peaceful",
        "грустный": "sad",
        "радостный": "joyful",
        "темный": "dark",
        "светлый": "light",
        "яркий": "bright",
        "тусклый": "dim",
        "цветной": "colorful",
        "черно-белый": "black and white",
        "монохромный": "monochrome",
        "вертикальный": "vertical",
        "горизонтальный": "horizontal",
        "квадратный": "square",
        "панорамный": "panoramic",
        "крупный план": "close-up",
        "средний план": "medium shot",
        "общий план": "wide shot",
        "длинный план": "long shot",
        "верхний ракурс": "top view",
        "нижний ракурс": "low angle",
        "боковой ракурс": "side view",
        "фронтальный ракурс": "front view",
        "трехчетвертной ракурс": "three-quarter view",
        "освещение": "lighting",
        "естественное освещение": "natural lighting",
        "искусственное освещение": "artificial lighting",
        "боковое освещение": "side lighting",
        "заднее освещение": "backlighting",
        "контровое освещение": "rim lighting",
        "мягкое освещение": "soft lighting",
        "жесткое освещение": "hard lighting",
        "драматическое освещение": "dramatic lighting",
        "золотой час": "golden hour",
        "голубой час": "blue hour",
        "дневное освещение": "daylight",
        "ночное освещение": "night lighting",
        "сумеречное освещение": "twilight lighting",
        "фотография": "photography",
        "профессиональная фотография": "professional photography",
        "любительская фотография": "amateur photography",
        "студийная фотография": "studio photography",
        "портретная фотография": "portrait photography",
        "пейзажная фотография": "landscape photography",
        "архитектурная фотография": "architectural photography",
        "уличная фотография": "street photography",
        "макро фотография": "macro photography",
        "спортивная фотография": "sports photography",
        "репортажная фотография": "photojournalism",
        "модная фотография": "fashion photography",
        "фуд фотография": "food photography",
        "туристическая фотография": "travel photography",
        "ночная фотография": "night photography",
        "черно-белая фотография": "black and white photography",
        "цветная фотография": "color photography",
        "высокое качество": "high quality",
        "сверхвысокое качество": "ultra high quality",
        "8k": "8k",
        "4k": "4k",
        "hd": "hd",
        "full hd": "full hd",
        "ультра детальный": "ultra detailed",
        "детальный": "detailed",
        "четкий": "sharp",
        "резкий": "crisp",
        "четкость": "sharpness",
        "резкость": "crispness",
        "фокус": "focus",
        "глубина резкости": "depth of field",
        "малая глубина резкости": "shallow depth of field",
        "большая глубина резкости": "deep depth of field",
        "боке": "bokeh",
        "размытие": "blur",
        "движение": "motion",
        "динамика": "dynamics",
        "статичность": "static",
        "композиция": "composition",
        "правило третей": "rule of thirds",
        "золотое сечение": "golden ratio",
        "симметрия": "symmetry",
        "асимметрия": "asymmetry",
        "баланс": "balance",
        "контраст": "contrast",
        "яркость": "brightness",
        "насыщенность": "saturation",
        "тональность": "tonality",
        "цветовая схема": "color scheme",
        "палитра": "palette",
        "оттенок": "hue",
        "тон": "tone",
        "светлота": "lightness",
        "темнота": "darkness",
        "прозрачность": "transparency",
        "непрозрачность": "opacity",
        "текстура": "texture",
        "поверхность": "surface",
        "материал": "material",
        "фактура": "fabric",
        "структура": "structure",
        "форма": "form",
        "формат": "format",
        "размер": "size",
        "разрешение": "resolution",
        "пропорции": "aspect ratio",
        "ориентация": "orientation",
        "вертикальная ориентация": "vertical orientation",
        "горизонтальная ориентация": "horizontal orientation",
        "портретная ориентация": "portrait orientation",
        "альбомная ориентация": "landscape orientation",
        "квадратный формат": "square format",
        "панорамный формат": "panoramic format",
        "широкоэкранный формат": "widescreen format",
        "кинематографический формат": "cinematic format",
        "вертикальный формат": "vertical format",
        "формат 9:16": "9:16 aspect ratio",
        "формат 16:9": "16:9 aspect ratio",
        "формат 1:1": "1:1 aspect ratio",
        "формат 4:3": "4:3 aspect ratio",
        "формат 3:4": "3:4 aspect ratio",
        "формат 21:9": "21:9 aspect ratio",
        "формат 2:1": "2:1 aspect ratio",
    }
    
    # Split prompt into words
    words = prompt.lower().split()
    
    # Translate words
    translated_words = []
    for word in words:
        # Remove punctuation for translation
        clean_word = word.strip('.,!?;:()[]{}"\'').lower()
        if clean_word in translations:
            translated_words.append(translations[clean_word])
        else:
            # Keep original word if not in dictionary
            translated_words.append(word)
    
    # Join words back
    translated = ' '.join(translated_words)
    
    # Enhance with quality keywords
    enhanced = f"{translated}, high quality, detailed, professional photography, cinematic lighting, 8k, ultra detailed, sharp focus"
    
    return enhanced


def generate_image_kandinsky(
    prompt: str,
    out_path: str,
    width: int = 1080,
    height: int = 1920,
    model_id: str = "sd15"
) -> bool:
    """
    Generate image using local Stable Diffusion model.
    
    Args:
        prompt: Text prompt for image generation
        out_path: Output file path
        width: Image width (default: 1080)
        height: Image height (default: 1920)
        model_id: Model ID (sd15, sdxl_turbo, sdxl_lightning, kandinsky22)
    
    Returns:
        True if successful, False otherwise
    """
    if not TORCH_AVAILABLE:
        print("[ERROR] PyTorch/diffusers not available")
        return False
    
    try:
        # Initialize model
        pipe = _init_sd(model_id)
        
        # Get model config
        model_config = MODELS[model_id]
        steps = model_config["steps"]
        model_width = model_config["width"]
        model_height = model_config["height"]
        
        # Adjust dimensions for vertical video (9:16 aspect ratio)
        # Target: 1080x1920 (0.5625 aspect ratio)
        target_aspect = width / height
        model_aspect = model_width / model_height
        
        # Use model's default dimensions, then resize
        gen_width = model_width
        gen_height = model_height
        
        print(f"[GEN] Generating image: {prompt[:80]}...")
        print(f"[GEN] Model: {model_id}")
        print(f"[GEN] Dimensions: {gen_width}x{gen_height}")
        print(f"[GEN] Steps: {steps}")
        print(f"[GEN] Device: {DEVICE.upper()}")
        
        if DEVICE == "cuda":
            vram_used = torch.cuda.memory_allocated(0) / 1024**3
            vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"[INFO] VRAM: {vram_used:.1f}/{vram_total:.1f} GB")
        print(f"[INFO] Шаги: 0/{steps} (0%)")
        
        # Enhance prompt for better results
        # Kandinsky understands Russian directly - don't translate!
        if model_id == "kandinsky22":
            words = prompt.split()
            if len(words) > 50:
                prompt = ' '.join(words[:50])
            enhanced_prompt = f"{prompt}, качество 8k, детально"
            print(f"[PROMPT RU] {enhanced_prompt[:100]}...")
            negative = "низкое качество, размыто, искажено"
            guidance = 7.0
        elif "sdxl" in model_id:
            enhanced_prompt = _translate_and_enhance_prompt(prompt)
            print(f"[PROMPT EN] {enhanced_prompt[:100]}...")
            negative = (
                "ugly, blurry, low quality, distorted, deformed, "
                "bad anatomy, bad proportions, extra limbs, "
                "cloned face, disfigured, gross proportions, "
                "malformed limbs, missing arms, missing legs, "
                "extra arms, extra legs, fused fingers, too many fingers, "
                "long neck, watermark, signature, text, words, letters"
            )
            guidance = 5.0
        else:
            enhanced_prompt = _translate_and_enhance_prompt(prompt)
            print(f"[PROMPT EN] {enhanced_prompt[:100]}...")
            negative = (
                "ugly, blurry, low quality, distorted, deformed, "
                "bad anatomy, bad proportions, extra limbs, "
                "cloned face, disfigured, gross proportions, "
                "malformed limbs, missing arms, missing legs, "
                "extra arms, extra legs, fused fingers, too many fingers, "
                "long neck, watermark, signature, text, words, letters"
            )
            guidance = 7.5
        
        # Generate image
        print(f"[GEN] Starting generation...")
        with torch.no_grad():
            if model_id == "kandinsky22":
                image_embeds, negative_image_embeds = pipe.prior(
                    prompt=enhanced_prompt,
                    negative_prompt=negative,
                    num_inference_steps=steps,
                    guidance_scale=guidance
                )
                image = pipe(
                    image_embeds=image_embeds,
                    negative_image_embeds=negative_image_embeds,
                    height=gen_height,
                    width=gen_width,
                    num_inference_steps=steps,
                    guidance_scale=guidance
                ).images[0]
            else:
                image = pipe(
                    prompt=enhanced_prompt,
                    negative_prompt=negative,
                    height=gen_height,
                    width=gen_width,
                    num_inference_steps=steps,
                    guidance_scale=guidance
                ).images[0]
        
        # Resize to target dimensions
        if gen_width != width or gen_height != height:
            print(f"[RESIZE] Resizing from {gen_width}x{gen_height} to {width}x{height}")
            image = image.resize((width, height), Image.LANCZOS)
        
        # Save image
        image.save(out_path, quality=95, optimize=True)
        print(f"[OK] Image saved: {out_path}")
        
        # Clear GPU memory
        if DEVICE == "cuda":
            del image
            gc.collect()
            torch.cuda.empty_cache()
        
        return True
        
    except Exception as e:
        print(f"[ERROR] Image generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

