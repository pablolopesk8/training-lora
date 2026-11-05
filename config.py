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

    prompt_configs: Tuple[PromptConfig, ...] = ()

    negative_prompt: str = (
        "3d render, illustration, CGI, digital painting, smooth skin, plastic skin, airbrushed, blurry, ugly, deformed, extra fingers, extra limbs, bad anatomy, bad hands, low resolution, watermark, text, loose hair, extra hair, double ponytail"
    )

    dimensions: Tuple[int, int] = (1024, 1024)

    steps: int = 30
    guidance_scale: float = 6.0
    seed: int = 22052000
    output_path: str = name
    hf_token: Optional[str] = os.getenv("HF_TOKEN")

    lora_dir = Path("./lora/sk_marcy")
    output_benchmark_dir = Path("./output/benchmark")
    benchmark_seed = 100
    benchmark_prompts = (
        "close-up portrait photo of sk_marcy, neutral facial expression, looking at camera, soft natural window light, subtle makeup, highly detailed skin texture, 8k, photorealistic",
        "medium shot photo of sk_marcy, sitting at an outdoor cafe table in Berlin, wearing a stylish turtleneck sweater, holding a coffee cup, shallow depth of field, blurred street background, daytime, realistic lighting",
        "three-quarter length photo of sk_marcy, smiling slightly, standing in a brightly lit modern fitness studio, wearing athletic gym crop top and leggings, dramatic side lighting, photorealistic, cinematic",
    )

    benchmark_scales = (0.85,)
    benchmark_epochs = {
        "epoch_8": lora_dir / "Marcia_Alvarez_sdxl_3349535_epoch_8.safetensors",
        "epoch_9": lora_dir / "Marcia_Alvarez_sdxl_3349535_epoch_9.safetensors",
        "epoch_10": lora_dir / "Marcia_Alvarez_sdxl_3349535_epoch_10.safetensors",
}
