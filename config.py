from dataclasses import dataclass
from dotenv import load_dotenv
import os
from typing import Tuple, Optional

load_dotenv()

@dataclass(frozen=True)
class PromptConfig:
    text: str
    description: str


@dataclass(frozen=True)
class GenerationConfig:
    model_id: str = "RunDiffusion/Juggernaut-XL-v9"
    name: str = "marcy"

    prompts: Tuple[PromptConfig, ...] = (
        PromptConfig(
            text=(
                "photo of 26yo Latin woman standing on Buzios beach, sun-kissed tanned skin, "
                "wearing an elegant blue swimsuit, golden hour lighting, lens flare, ocean background, "
                "shallow depth of field, captured on iPhone, 35mm lens"
            ),
            description="Mulher latina na praia de Buzios durante o golden hour",
        ),
        PromptConfig(
            text=(
                "action shot of 26yo Latin woman riding a bicycle on Rio de Janeiro promenade, "
                "athletic fit body, ponytail hair, wearing chic casual outfit, bright daylight, "
                "palm trees background, candid portrait"
            ),
            description="Mulher latina andando de bicicleta no calçadão do Rio de Janeiro",
        ),
    )

    negative_prompt: str = (
        "3d render, illustration, CGI, digital painting, smooth skin, plastic skin, airbrushed, blurry, ugly, deformed, extra fingers, extra limbs, bad anatomy, bad hands, low resolution, watermark, text"
    )

    dimensions: Tuple[int, int] = (896, 1152)

    steps: int = 30
    guidance_scale: float = 6.0
    seed: int = 22052000
    output_path: str = name
    hf_token: Optional[str] = os.getenv("HF_TOKEN")
