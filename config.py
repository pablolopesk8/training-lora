import csv
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Tuple, Optional

from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class PromptConfig:
    text: str
    description: str


def load_prompts(csv_path: Path) -> Tuple[PromptConfig, ...]:
    with csv_path.open(encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        return tuple(
            PromptConfig(
                text=row["prompt"],
                description=row.get("caption_txt", ""),
            )
            for row in reader
        )


prompts_list = load_prompts(Path(__file__).parent / "marcy" / "prompts.csv")


@dataclass(frozen=True)
class GenerationConfig:
    model_id: str = "RunDiffusion/Juggernaut-XL-v9"
    name: str = "marcy"

    prompt_configs: Tuple[PromptConfig, ...] = (
        prompts_list[0],
        prompts_list[1],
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
