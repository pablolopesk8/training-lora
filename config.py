from dataclasses import dataclass
from datetime import datetime
from dotenv import load_dotenv
import os
from typing import Tuple, Optional

load_dotenv()

@dataclass(frozen=True)
class GenerationConfig:
    model_id: str = "RunDiffusion/Juggernaut-XL-v9"

    prompts: Tuple[str, ...] = (
        (
            "close up portrait of a 25-year-old Brazilian woman, natural smile, soft skin texture, subtle freckles, "
            "light white linen top, sunny Rio de Janeiro apartment balcony background, blurry tropical foliage, "
            "soft morning daylight, shot on iPhone 15 Pro, 85mm lens, f1.8, shallow depth of field, 8k resolution"
        ),
        (
            "editorial portrait of a Brazilian woman in her twenties, confident expression, natural makeup, "
            "white linen shirt, modern Rio de Janeiro apartment, warm afternoon sunlight, tropical plants, "
            "cinematic photography, 85mm lens, shallow depth of field, highly detailed"
        ),
        (
            "candid portrait of a young Brazilian woman laughing on a balcony, soft freckles, realistic skin, "
            "flowing white linen clothing, Rio de Janeiro skyline, lush tropical foliage, golden morning light, "
            "professional photography, natural colors, shallow depth of field"
        ),
    )

    negative_prompt: str = (
        "3d render, cgi, plastic skin, bad anatomy, deformed, smooth skin distortion, cartoon, doll, oversaturated, low quality"
    )

    dimensions: Tuple[int, int] = (1024, 1024)

    steps: int = 30
    guidance_scale: float = 6.0
    seed: int = 42
    output_path: str = f"{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    hf_token: Optional[str] = os.getenv("HF_TOKEN")
