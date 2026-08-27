from dataclasses import dataclass
from dotenv import load_dotenv
import os
from typing import Tuple, Optional

load_dotenv()

@dataclass(frozen=True)
class PromptConfig:
    text: str
    description: str


prompts_list: Tuple[PromptConfig, ...] = (
    PromptConfig(
        text=(
            "medium shot of 26yo Latin woman on a tropical beach, natural tanned skin, "
            "wearing an elegant dark blue bikini, soft sunset light, calm ocean waves, "
            "35mm lens, natural skin texture"
        ),
        description=(
            "standing on a tropical beach, blue swimsuit, natural tanned skin, "
            "soft sunset light, ocean background"
        ),
    ),
    PromptConfig(
        text=(
            "full body photo of 26yo Latin woman walking on a tropical beach, "
            "natural tanned skin, wearing an elegant white linen dress, warm sunset light, "
            "calm ocean waves, 35mm lens, natural skin texture"
        ),
        description=(
            "walking on a tropical beach, white linen dress, warm sunset light, "
            "ocean background"
        ),
    ),
)


@dataclass(frozen=True)
class GenerationConfig:
    model_id: str = "RunDiffusion/Juggernaut-XL-v9"
    name: str = "marcy"

    prompts: Tuple[PromptConfig, ...] = (prompts_list[0], prompts_list[1])

    negative_prompt: str = (
        "3d render, illustration, CGI, digital painting, smooth skin, plastic skin, airbrushed, blurry, ugly, deformed, extra fingers, extra limbs, bad anatomy, bad hands, low resolution, watermark, text"
    )

    dimensions: Tuple[int, int] = (896, 1152)

    steps: int = 30
    guidance_scale: float = 6.0
    seed: int = 22052000
    output_path: str = name
    hf_token: Optional[str] = os.getenv("HF_TOKEN")
