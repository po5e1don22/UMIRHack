import hashlib
import os
from pathlib import Path
from typing import Optional

try:
    from app.utils.local_image_gen import generate_image_kandinsky
    LOCAL_SD_AVAILABLE = True
except:
    LOCAL_SD_AVAILABLE = False


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def generate_image(
    prompt: str,
    out_dir: str,
    width: int = 1080,
    height: int = 1920,
    use_api: bool = True,
    model_id: str = "sd15"
) -> Optional[str]:
    """
    Generate image using LOCAL Stable Diffusion for ACCURATE results.
    API generates random shit, local model generates what you ask for!
    """
    os.makedirs(out_dir, exist_ok=True)
    key = _hash_prompt(prompt)
    out_path = str(Path(out_dir) / f"gen_{key}.jpg")
    
    if os.path.exists(out_path):
        print(f"[CACHE] Using cached image")
        return out_path
    
    # ONLY LOCAL SD - it actually follows the prompt!
    if LOCAL_SD_AVAILABLE:
        print(f"[{model_id.upper()}] Generating: {prompt[:80]}...")
        if generate_image_kandinsky(prompt, out_path, width, height, model_id):
            return out_path
        else:
            print(f"[ERROR] {model_id.upper()} generation failed")
            return None
    else:
        print("[ERROR] Stable Diffusion not available")
        print("[ERROR] Install: pip install diffusers transformers torch")
        return None
